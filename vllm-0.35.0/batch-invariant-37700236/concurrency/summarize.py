"""Summarize the H200 concurrency matrix from individual requests and round timings."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics


LENGTHS = (4096, 8192, 16384)
MODES = ('off', 'local', 'mooncake', 'two_level')
REQUESTS_PER_ROUND = {1: 12, 16: 96, 32: 96}
ROUNDS = (1, 2, 3)
SOURCE_KEYS = ('local_cache_hit', 'external_kv_transfer', 'local_compute')
CLOCKS = ('ttft_ms', 'e2e_ms', 'audio_ttfp_ms')
TRACE = tuple(doc for number in range(1, 7) for doc in ('H', f'D{number}'))


def nonnegative(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def percentile(values, fraction):
    point = fraction * (len(values) - 1)
    lower = math.floor(point)
    return values[lower] + (point - lower) * (values[math.ceil(point)] - values[lower])


def latency_stats(values):
    if not values:
        return {'n': 0, 'mean': None, 'p50': None, 'p95': None, 'p99': None, 'max': None}
    values = sorted(values)
    return {'n': len(values), 'mean': statistics.fmean(values), 'p50': statistics.median(values),
            'p95': percentile(values, .95), 'p99': percentile(values, .99), 'max': values[-1]}


def request_stats(rows):
    successes = [row for row in rows if row.get('success') is True]
    result = {'observed': len(rows), 'successful': len(successes)}
    for key in CLOCKS:
        result[key] = latency_stats([row[key] for row in successes if nonnegative(row.get(key))])
    return result


def summarize_cell(key, round_files):
    prefix, mode, concurrency = key
    per_round = REQUESTS_PER_ROUND[concurrency]
    problems, source_problems, measurements = [], [], []
    sources, stage_counters = Counter(), Counter()
    rounds, source_rounds = [], []
    for number in ROUNDS:
        matches = round_files.get(number, [])
        if len(matches) != 1:
            problems.append(f'round {number}: found {len(matches)} files (expected one)')
            continue
        path, data = matches[0]
        requests = data['requests']
        elapsed = data['elapsed_seconds']
        indices = [row['index'] for row in requests]
        count = len(requests)
        successful = sum(row.get('success') is True for row in requests)
        if data['requested'] != per_round or count != per_round:
            problems.append(f'round {number}: planned {data["requested"]}, observed {count}, expected {per_round}')
        if sorted(indices) != list(range(count)) or any(row['doc_id'] != TRACE[row['index'] % 12] for row in requests):
            problems.append(f'round {number}: request identities differ from the mixed trace')
        if successful != count:
            problems.append(f'round {number}: {count - successful} failed requests')
        if not nonnegative(elapsed) or elapsed == 0:
            raise ValueError(f'{path}: invalid wall-clock duration')
        peak = data['peak_in_flight']
        average = data['mean_in_flight']
        if peak != concurrency or not nonnegative(average) or average > peak + 1e-6:
            problems.append(f'round {number}: concurrency target {concurrency}, observed peak {peak}, mean {average}')
        stats = request_stats(requests)
        if any(stats[field]['n'] != successful for field in CLOCKS):
            problems.append(f'round {number}: successful requests with missing or invalid latency')
        source = data.get('source_tokens') or {}
        if data.get('source_tokens_valid') and all(nonnegative(source.get(k)) for k in SOURCE_KEYS):
            source_rounds.append(number)
            sources.update({k: source[k] for k in SOURCE_KEYS})
        else:
            source_problems.append(f'round {number}: source token accounting is unverified')
        stage_counters.update({name: value for name, value in data.get('raw_stage0_deltas', {}).items()
                               if nonnegative(value)})
        rounds.append({'round': number, 'file': str(path), 'requested': data['requested'],
                       'observed': count, 'successful': successful, 'elapsed_seconds': elapsed,
                       'peak_in_flight': peak, 'mean_in_flight': average,
                       'requests_per_second': successful / elapsed,
                       'source_tokens_valid': number in source_rounds})
        measurements.extend(requests)

    duration = sum(r['elapsed_seconds'] for r in rounds)
    overall = request_stats(measurements)
    planned = per_round * len(ROUNDS)
    groups = {name: request_stats([row for row in measurements if (row['doc_id'] == 'H') == hot])
              for name, hot in [('H', True), ('D1–D6', False)]}
    native = {}
    for operation in ('load_get', 'hs_get', 'joint_load'):
        count_key = f'{operation}.ok.time_seconds_count'
        sum_key = f'{operation}.ok.time_seconds_sum'
        if count_key in stage_counters and sum_key in stage_counters:
            calls = stage_counters[count_key]
            native[operation] = {'calls': calls, 'mean_ms': (1000 * stage_counters[sum_key] / calls if calls else None)}
    success = overall['successful']
    return {
        'prefix_tokens': prefix, 'mode': mode, 'max_concurrency': concurrency,
        'status': ('missing' if not round_files else 'incomplete_or_invalid' if problems
                   else 'source_unverified' if source_problems else 'ok'),
        'timing_complete': not problems and len(rounds) == len(ROUNDS),
        'source_accounting_complete': len(source_rounds) == len(ROUNDS),
        'planned': planned, 'observed': len(measurements), 'successful': success,
        'success_rate_of_observed': success / len(measurements) if measurements else None,
        'elapsed_seconds': duration or None, 'requests_per_second': success / duration if duration else None,
        'peak_in_flight': max((r['peak_in_flight'] for r in rounds), default=None),
        'mean_in_flight': (sum(r['mean_in_flight'] * r['elapsed_seconds'] for r in rounds) / duration
                           if duration else None),
        'latencies': {k: overall[k] for k in CLOCKS}, 'by_document_class': groups,
        'source_valid_rounds': source_rounds, 'source_tokens_for_valid_rounds': dict(sources) or None,
        'stage0_native_restore_operations': native, 'stage0_preemptions': stage_counters.get('num_preemptions_total'),
        'errors': dict(Counter(str(r.get('error') or 'request failed') for r in measurements if not r.get('success'))),
        'rounds': rounds, 'issues': problems + source_problems,
    }


def summarize(root):
    cases = defaultdict(lambda: defaultdict(list))
    issues = []
    for path in sorted(root.glob('**/c*/round-*.json')):
        try:
            data = json.loads(path.read_text())
            key = (data['prefix_tokens'], data['mode'], data['max_concurrency'])
            number = data['round']
            if (key[0] not in LENGTHS or key[1] not in MODES or key[2] not in REQUESTS_PER_ROUND
                    or number not in ROUNDS or path.parent.name != f'c{key[2]}'):
                raise ValueError(f'unexpected measurement identity {key} round {number}')
            cases[key][number].append((path.relative_to(root), data))
        except (ValueError, KeyError, TypeError) as error:
            issues.append(f'{path}: {error}')
    result = []
    for prefix in LENGTHS:
        for mode in MODES:
            for concurrency in REQUESTS_PER_ROUND:
                key = (prefix, mode, concurrency)
                try:
                    row = summarize_cell(key, cases[key])
                except (ValueError, KeyError, TypeError) as error:
                    row = summarize_cell(key, {})
                    row.update(status='invalid', issues=[f'invalid round file: {error}'])
                result.append(row)
    return {'complete': not issues and all(row['status'] == 'ok' for row in result),
            'timing_complete': not issues and all(row['timing_complete'] for row in result),
            'source_accounting_complete': not issues and all(row['source_accounting_complete'] for row in result),
            'cells': result,
            'file_issues': issues,
            'method': 'Throughput uses completed successful requests divided by total timed round wall time. '
                      'P50, P95 and P99 use linear interpolation over successful individual requests pooled '
                      'across rounds. E2E is the full streamed text and audio response time. '
                      'H and D labels identify documents; cache-source token counts are stage-wide.'}


def display(value):
    return '—' if value is None else f'{value:.2f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--json', type=Path)
    parser.add_argument('--strict', action='store_true', help='return an error unless every cell passed')
    args = parser.parse_args()
    report = summarize(args.root)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    quantiles = ('mean', 'p50', 'p95', 'p99')
    print('prefix  mode  c  successful/planned  req/s  E2E mean/p50/p95/p99 ms  TTFT mean/p50/p95/p99 ms  '
          'audio TTFP p50/p95 ms  observed peak  status')
    for row in report['cells']:
        latency = row['latencies']
        print(row['prefix_tokens'], row['mode'], row['max_concurrency'], f'{row["successful"]}/{row["planned"]}',
              display(row['requests_per_second']),
              '/'.join(display(latency['e2e_ms'][k]) for k in quantiles),
              '/'.join(display(latency['ttft_ms'][k]) for k in quantiles),
              '/'.join(display(latency['audio_ttfp_ms'][k]) for k in ('p50', 'p95')),
              row['peak_in_flight'], row['status'])
    if args.strict and not report['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
