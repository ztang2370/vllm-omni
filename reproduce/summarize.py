"""Validate complete production cells and summarize their matched populations."""
import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

METRICS = (
    "hot_ttft_ms", "overflow_ttft_ms", "mean_ttft_ms",
    "mean_audio_ttfp_ms", "mean_e2e_ms",
)


def counters(path):
    result = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r'(vllm:(?:prefix_cache_hits_total|external_prefix_cache_hits_total))\{([^}]+)\}\s+([-+.\dEe]+)', line)
        if match and 'stage="0"' in match[2]:
            key = "external" if "external_" in match[1] else "local"
            result[key] = result.get(key, 0.0) + float(match[3])
    return {key: result.get(key, 0.0) for key in ("local", "external")}


def native_counters(path):
    result = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r'vllm:mooncake_store_operation_(keys_total|failed_keys_total|time_seconds_count)\{([^}]+)\}\s+([-+.\dEe]+)', line)
        if not match:
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', match[2]))
        if labels.get('stage') == '0':
            key = (match[1], labels['operation'], labels['status'])
            result[key] = result.get(key, 0.0) + float(match[3])
    return result


def summarize_cell(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    mode, length = manifest["mode"], manifest["prefix_tokens"]
    assert not manifest["diff"]
    assert manifest["revision"].strip() == "fbe864bfb1406fa2a1dfb614c981b5460f2bded9"
    layout_lines = [line for line in (directory / 'server.log').read_text(errors='replace').splitlines()
                    if 'stage0_' in line and re.search(r'Using (\w+) KV cache layout\.', line)]
    layouts = {re.search(r'Using (\w+) KV cache layout\.', line)[1] for line in layout_lines}
    assert layouts == {'BLNHC'}, (directory, layouts)
    records, rounds, hashes = [], [], set()
    expected = {"local": (6, 0), "mooncake": (0, 12), "two_level": (6, 6)}[mode]
    expected = dict(zip(("local", "external"), (n * (length + 16) for n in expected)))
    for number in (1, 2, 3):
        name = f"mixed-c1-r{number}"
        record = json.loads((directory / f"{name}.json").read_text())
        assert record["completed"] == 12 and record["failed"] == 0 and not any(record["errors"])
        assert record["output_lens"] == [32] * 12
        assert len(record["ttfts"]) == 12
        before = counters(directory / f"{name}-metrics-before.txt")
        after = counters(directory / f"{name}-metrics.txt")
        observed = {key: after[key] - before[key] for key in before}
        assert observed == expected, (directory, number, observed, expected)
        native_delta = {}
        if mode != 'local':
            native_before = native_counters(directory / f"{name}-metrics-before.txt")
            native_after = native_counters(directory / f"{name}-metrics.txt")
            native_delta = {key: value - native_before.get(key, 0.0) for key, value in native_after.items()}
            assert native_delta.get(('keys_total', 'prefix_tokens', 'local'), 0) == expected['local']
            assert native_delta.get(('keys_total', 'prefix_tokens', 'external'), 0) == expected['external']
            assert native_delta.get(('keys_total', 'joint_load', 'ok'), 0) * 16 == expected['external']
            for (kind, operation, status), value in native_delta.items():
                if operation in ('joint_load', 'hs_get') and status != 'ok':
                    assert value == 0, (directory, number, kind, operation, status, value)
        hashes.add(hashlib.sha256((directory / f"{name}.jsonl").read_bytes()).hexdigest())
        records.append(record)
        rounds.append({
            "round": number, "completed": 12, "failed": 0,
            "lookup_hit_tokens": observed,
            "native_counter_deltas": {':'.join(key): value for key, value in native_delta.items()},
            "hot_ttft_ms": statistics.mean(record["ttfts"][::2]) * 1000,
            "overflow_ttft_ms": statistics.mean(record["ttfts"][1::2]) * 1000,
            "mean_ttft_ms": record["mean_ttft_ms"],
            "ttft_p50_ms": record["p50_ttft_ms"],
            "ttft_p100_ms": record["p100_ttft_ms"],
            "mean_e2e_ms": record["mean_e2el_ms"],
            "e2e_p50_ms": record["p50_e2el_ms"],
            "e2e_p100_ms": record["p100_e2el_ms"],
            "mean_audio_ttfp_ms": record["mean_audio_ttfp_ms"],
            "audio_ttfp_p50_ms": record["p50_audio_ttfp_ms"],
            "audio_ttfp_p100_ms": record["p100_audio_ttfp_ms"],
        })
    assert len(hashes) == 1
    timings = [time * 1000 for record in records for time in record["ttfts"]]
    durations = [[m["audio_duration_s"] for m in record["request_audio_metrics"]] for record in records]
    assert all(len(values) == 12 and all(x > 0 for x in values) for values in durations)
    return dict(
        length=length, mode=mode, completed=36, failed=0,
        resolved_thinker_layouts=sorted(layouts),
        measured_head=manifest["revision"].strip(),
        workload_sha256=next(iter(hashes)), input_lens=records[0]["input_lens"],
        hot_ttft_ms=statistics.mean(timings[::2]),
        overflow_ttft_ms=statistics.mean(timings[1::2]),
        mean_ttft_ms=statistics.mean(timings),
        mean_audio_ttfp_ms=statistics.mean(row["mean_audio_ttfp_ms"] for row in records),
        mean_e2e_ms=statistics.mean(row["mean_e2el_ms"] for row in records),
        global_ttft_p50_ms=statistics.median(timings), global_ttft_p100_ms=max(timings),
        global_e2e_p100_ms=max(row["p100_e2el_ms"] for row in records),
        global_audio_ttfp_p100_ms=max(row["p100_audio_ttfp_ms"] for row in records),
        per_round_mean_ttft_min_ms=min(row["mean_ttft_ms"] for row in rounds),
        per_round_mean_ttft_max_ms=max(row["mean_ttft_ms"] for row in rounds),
        per_request_audio_duration_s=durations,
        per_round_text_equal=all(row["generated_texts"] == records[0]["generated_texts"] for row in records),
        per_round_audio_duration_equal=all(values == durations[0] for values in durations),
        rounds=rounds,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    state = json.loads((args.root / "status.json").read_text())
    if args.require_complete:
        assert state["phase"] == "complete" and len(state["results"]) == 9
    result = dict(measured_head=state["head"], phase=state["phase"], gpu_ids=state["gpu_ids"],
                  completed=0, failed=0, by_length={}, scope="One deployment per cell, three serial rounds of12; outputs32 text/48 audio cap. Warmup and output samples excluded.",
                  percentile_scope="TTFT P50/P100 across36 requests. E2E/audio P50 only available per12-request round; P100 is maximum across all36.",
                  stage_attribution="Per-stage durations unavailable in this SSE path; native KV/HS/joint operation timings are available separately.")
    rows = []
    for cell in state["results"]:
        directory = args.root / cell["name"]
        report = summarize_cell(directory)
        for key in METRICS:
            assert abs(report[key] - cell["measurement"][key]) < 1e-7
        report["native_operations"] = cell["measurement"]["native_operations"]
        result["by_length"].setdefault(str(report["length"]), {})[report["mode"]] = report
        result["completed"] += report["completed"]
        rows.append(report)
    for length, cells in result["by_length"].items():
        if len(cells) < 3:
            continue
        local = cells["local"]
        for cell in cells.values():
            assert cell["workload_sha256"] == local["workload_sha256"]
            assert cell["input_lens"] == local["input_lens"]
            assert cell["per_request_audio_duration_s"] == local["per_request_audio_duration_s"], (length, cell["mode"], "audio duration differs")
            cell["reductions_vs_local_percent"] = {key: 100 * (1 - cell[key] / local[key]) for key in METRICS}
            if cell["mode"] == "two_level":
                cell["all_five_combined_gates_pass"] = all(value > 0 for value in cell["reductions_vs_local_percent"].values())
            elif cell["mode"] == "mooncake":
                cell["overflow_gate_pass"] = cell["overflow_ttft_ms"] < local["overflow_ttft_ms"]
    (args.root / "production-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Committed H200 production matrix", "", f"Runtime: `{state['head']}`; physical GPUs `{state['gpu_ids']}` (host alias L20X, confirmed H200).", "", result["scope"], "", "All means are request-weighted, milliseconds. Each row has18 hot and18 overflow requests.", "", "| Prefix | Mode | Requests | Hot TTFT | Overflow TTFT | Mean TTFT | Audio TTFP | E2E |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cell in sorted(rows, key=lambda row: (row["length"], ("local", "mooncake", "two_level").index(row["mode"]))):
        values = " | ".join(f"{cell[key]:.2f}" for key in METRICS)
        lines.append(f"| {cell['length']//1024}K | {cell['mode']} | {cell['completed']} | {values} |")
    lines.extend(["", result["percentile_scope"], "", result["stage_attribution"], "", "## Round variability and tails", "", "| Prefix | Mode | Round | TTFT mean | TTFT P50 | TTFT P100 | E2E mean | E2E P50 | E2E P100 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for cell in sorted(rows, key=lambda row: (row["length"], row["mode"])):
        for rnd in cell["rounds"]:
            values = " | ".join(f"{rnd[key]:.2f}" for key in ("mean_ttft_ms", "ttft_p50_ms", "ttft_p100_ms", "mean_e2e_ms", "e2e_p50_ms", "e2e_p100_ms"))
            lines.append(f"| {cell['length']//1024}K | {cell['mode']} | {rnd['round']} | {values} |")
    (args.root / "production-report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:7 + len(rows) + 4]))
    print("completed", result["completed"], "failed", result["failed"], "phase", result["phase"])


if __name__ == "__main__":
    main()
