"""Score concurrent document-QA answers: text accuracy, agreement with off, and spoken answers.

Each deployment answered the same distinct questions after its timed rounds. The
uncached deployment transcribes every saved answer, so spoken numbers can be
checked against the expected value and against the same request's text.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics


MODES = ('off', 'local', 'mooncake', 'two_level')
UNITS = {word: value for value, word in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '
    'seventeen eighteen nineteen'.split())}
UNITS['oh'] = 0
TENS = {word: 10 * value for value, word in enumerate('_ _ twenty thirty forty fifty sixty seventy eighty ninety'.split())
        if word != '_'}
SCALES = {'hundred': 100, 'thousand': 1000}


def text_number(text, entry):
    """First number that is not the question's entry id; commas inside numbers are removed."""
    if not text:
        return None
    numbers = re.findall(r'\d+', re.sub(r'(?<=\d),(?=\d{3}\b)', '', text))
    candidates = [number for number in numbers if number != entry] or numbers
    return int(candidates[0]) if candidates else None


def words_number(text):
    """Parse the first run of English number words, including digit-by-digit and paired readings."""
    words = re.findall(r'[a-z]+', text.lower().replace('-', ' '))
    run, started = [], False
    for word in words:
        if word in UNITS or word in TENS or word in SCALES or (started and word == 'and'):
            run.append(word)
            started = True
        elif started:
            break
    run = [word for word in run if word != 'and']
    if not run:
        return None
    if any(word in SCALES for word in run):
        total = current = 0
        for word in run:
            if word in UNITS:
                current += UNITS[word]
            elif word in TENS:
                current += TENS[word]
            elif word == 'hundred':
                current = (current or 1) * 100
            else:
                total += (current or 1) * 1000
                current = 0
        return total + current
    digits, index = '', 0
    while index < len(run):
        word = run[index]
        if word in TENS:
            value = TENS[word]
            if index + 1 < len(run) and run[index + 1] in UNITS and 0 < UNITS[run[index + 1]] < 10:
                value += UNITS[run[index + 1]]
                index += 1
            digits += str(value)
        else:
            digits += str(UNITS[word])
        index += 1
    return int(digits)


def spoken_number(transcript, entry):
    if transcript is None:
        return None
    number = text_number(transcript, entry)
    return number if number is not None else words_number(transcript)


def rate(hits, total):
    return {'hits': hits, 'n': total, 'rate': hits / total if total else None}


def stats(values):
    values = sorted(value for value in values if isinstance(value, (int, float)) and math.isfinite(value))
    if not values:
        return None
    point = .95 * (len(values) - 1)
    lower = math.floor(point)
    return {'n': len(values), 'mean': statistics.fmean(values), 'p50': statistics.median(values),
            'p95': values[lower] + (point - lower) * (values[math.ceil(point)] - values[lower]), 'max': values[-1]}


def load(root, transcripts_path):
    cells = {}
    for path in sorted(root.glob('*/accuracy-c*/results.json')):
        data = json.loads(path.read_text())
        cells[(data['prefix_tokens'], data['mode'], data['max_concurrency'])] = (path, data)
    transcripts = {}
    if transcripts_path and transcripts_path.is_file():
        data = json.loads(transcripts_path.read_text())
        for row in data['requests']:
            transcripts[data['files'][row['doc_id']]] = row.get('transcript') if row.get('success') else None
    return cells, transcripts


def score(root, transcripts_path):
    cells, transcripts = load(root, transcripts_path)
    parsed = {}
    for key, (path, data) in cells.items():
        case = path.parent.parent.name
        rows = {}
        for row in data['requests']:
            wav = f"{case}/{path.parent.name}/{row['wav']}" if row.get('wav') else None
            transcript = transcripts.get(wav) if wav else None
            rows[row['slot']] = dict(
                row, text_number=text_number(row.get('text'), row['entry']) if row.get('success') else None,
                transcript=transcript, spoken_number=spoken_number(transcript, row['entry']),
                transcribed=wav in transcripts if wav else False)
        parsed[key] = (path, data, rows)
    report = []
    for (prefix, mode, cap), (path, data, rows) in sorted(parsed.items(), key=lambda item: (
            item[0][0], MODES.index(item[0][1]) if item[0][1] in MODES else 9, item[0][2])):
        off = parsed.get((prefix, 'off', cap), (None, None, {}))[2]
        groups = {}
        for label, keep in (('all', lambda row: True), ('H', lambda row: row['document'] == 'H'),
                            ('D1-D6', lambda row: row['document'] != 'H')):
            chosen = [row for row in rows.values() if keep(row)]
            answered = [row for row in chosen if row.get('success')]
            spoken = [row for row in answered if row['transcribed']]
            versus = [(row, off[row['slot']]) for row in answered
                      if row['slot'] in off and off[row['slot']].get('success')]
            spoken_versus = [(row, other) for row, other in versus if row['transcribed'] and other['transcribed']]
            groups[label] = {
                'answered': rate(len(answered), len(chosen)),
                'text_correct': rate(sum(row['text_number'] == int(row['answer']) for row in answered), len(chosen)),
                'text_identical_to_off': rate(sum(row['text'] == other['text'] for row, other in versus), len(versus)),
                'text_number_agrees_with_off': rate(
                    sum(row['text_number'] == other['text_number'] for row, other in versus), len(versus)),
                'spoken_correct': rate(sum(row['spoken_number'] == int(row['answer']) for row in spoken), len(spoken)),
                'spoken_matches_text': rate(
                    sum(row['spoken_number'] is not None and row['spoken_number'] == row['text_number']
                        for row in spoken), len(spoken)),
                'spoken_agrees_with_off': rate(
                    sum(row['spoken_number'] == other['spoken_number'] for row, other in spoken_versus),
                    len(spoken_versus)),
            }
        answered = [row for row in rows.values() if row.get('success')]
        differences = [
            {'slot': row['slot'], 'document': row['document'], 'answer': row['answer'], 'text': row['text'],
             'off_text': off[row['slot']]['text'], 'transcript': row['transcript']}
            for row in answered if mode != 'off' and row['slot'] in off and off[row['slot']].get('success')
            and row['text'] != off[row['slot']]['text']]
        wrong = [{'slot': row['slot'], 'document': row['document'], 'answer': row['answer'], 'text': row['text'],
                  'transcript': row['transcript']}
                 for row in answered if row['text_number'] != int(row['answer'])]
        report.append({
            'prefix_tokens': prefix, 'mode': mode, 'max_concurrency': cap, 'file': str(path.relative_to(root)),
            'peak_in_flight': data.get('peak_in_flight'), 'elapsed_seconds': data.get('elapsed_seconds'),
            'audio_tokens': data.get('audio_tokens'),
            'source_tokens': data.get('source_tokens') if data.get('source_tokens_valid') else None,
            'groups': groups, 'e2e_ms': stats(row.get('e2e_ms') for row in answered),
            'audio_duration_ms': stats(row.get('audio_duration_ms') for row in answered),
            'errors': dict(Counter(row.get('error') or 'failed' for row in rows.values() if not row.get('success'))),
            'text_differences_from_off': differences, 'wrong_text_answers': wrong,
        })
    totals = defaultdict(lambda: Counter())
    for cell in report:
        group = cell['groups']['all']
        for name, value in group.items():
            totals[cell['mode']][f'{name}.hits'] += value['hits']
            totals[cell['mode']][f'{name}.n'] += value['n']
    return {'cells': report, 'by_mode': {mode: dict(counter) for mode, counter in totals.items()},
            'transcripts': len(transcripts),
            'method': 'Answers are the first number other than the entry id. Spoken answers come from the off '
                      'deployment transcribing each saved WAV; digits are preferred, then English number words.'}


def show(value):
    return '—' if value['rate'] is None else f"{100 * value['rate']:.1f}% ({value['hits']}/{value['n']})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--transcripts', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    report = score(args.root, args.transcripts)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('prefix mode c | answered | text correct | text = off | number = off | spoken correct | spoken = text '
          '| spoken = off | sources (local/external/compute)')
    for cell in report['cells']:
        group = cell['groups']['all']
        source = cell['source_tokens']
        sources = '—' if not source else '/'.join(
            str(int(source[k])) for k in ('local_cache_hit', 'external_kv_transfer', 'local_compute'))
        print(cell['prefix_tokens'], cell['mode'], cell['max_concurrency'], '|',
              ' | '.join(show(group[name]) for name in (
                  'answered', 'text_correct', 'text_identical_to_off', 'text_number_agrees_with_off',
                  'spoken_correct', 'spoken_matches_text', 'spoken_agrees_with_off')), '|', sources)
    print('by mode:')
    for mode, counter in report['by_mode'].items():
        print(' ', mode, ', '.join(
            f"{name} {counter[f'{name}.hits']}/{counter[f'{name}.n']}" for name in (
                'text_correct', 'text_number_agrees_with_off', 'spoken_correct', 'spoken_matches_text')))


if __name__ == '__main__':
    main()
