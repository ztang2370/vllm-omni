"""Per-stage timing for each concurrency cell, from the records the matrix run kept.

Usage: python3 -I stage_timing.py MATRIX_DIR OUT_JSON OUT_TXT

For every deployment (<prefix>-<mode>) and concurrency level, each timed round
contributes three sources:

- client, per request (round-N.json): E2E, TTFT and first-audio time;
- server, per request: the [OmniTiming] line vLLM-Omni logs when a request
  completes (server.log), with the pipeline total and, per stage, the time from
  the stage's submit to its finished output. Stages overlap: the Talker and
  Code2Wav receive the request while the Thinker still runs. A line belongs to
  the round whose window, from the round-N-before.txt.gz snapshot to the
  round-N-after.txt.gz snapshot, contains its completion second;
- server, per round: deltas of the per-stage Prometheus histograms between those
  two snapshots: WAITING, PREFILL and DECODE time per stage, inter-stage
  transfer times, first audio, audio underrun and continuity. WAITING ends
  when vLLM schedules the request, which for an asynchronous KV load is after
  the load, so the Thinker's WAITING includes any restore wait. The underrun
  is vLLM-Omni's per-request worst deficit of a player that plays the stream
  in real time from its first audio chunk; a request is continuous when that
  stays within 100 ms.

Each round's assigned lines are checked against its snapshot deltas: the count
and sum of vllm_omni:e2e_request_latency_s must match. The deltas include the
round's text-only drain probe (Thinker only), which the client sends last.
Some lines omit Code2Wav's entry, which can arrive after the line is logged, so
the per-request rows use the total and the Thinker's time, and the Talker and
Code2Wav rows use histogram means. P50 is the median and P100 the maximum over
the cell's timed requests; the histogram rows are means (sum / count). Sums
use math.fsum, so the output does not depend on the Python version.

The published copies keep only the [OmniTiming] lines (omni-timing.log, read
instead of server.log) and the metric families read here; each snapshot copy
starts with '# snapshot_mtime <epoch>', the original file's mtime, which this
script uses as the snapshot time.
"""

import calendar
import collections
import gzip
import json
import math
import os
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMING = re.compile(
    r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) .*\[OmniTiming\] req=(\S+) total=([0-9.]+)s"
    r"(?: preprocess=[0-9.]+s)?(?: engine=[0-9.]+s)?(?: stages=\[([^\]]*)\])?(?: transfers=\[([^\]]*)\])?"
)
METRIC = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)\s*$")
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
YEAR = 2026
# The servers logged local time, UTC-7 in December.
LOG_UTC_OFFSET_HOURS = -7
STAGES = ("0", "1", "2")
PHASES = ("queue", "prefill", "decode")
HOPS = (("0", "1"), ("1", "2"))


def median(values):
    values = sorted(values)
    n = len(values)
    return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2


def summary(values):
    if not values:
        return None
    return {"n": len(values), "mean": math.fsum(values) / len(values), "p50": median(values), "p100": max(values)}


def snapshot_time(path):
    """When the snapshot was taken: its recorded mtime if the copy has one, else the file's."""
    with gzip.open(path, "rt") as f:
        first = f.readline()
    if first.startswith("# snapshot_mtime "):
        return float(first.split()[2])
    return os.path.getmtime(path)


def load_metrics(path):
    out = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            m = METRIC.match(line)
            if not m:
                continue
            name, labels, value = m.groups()
            fields = tuple(sorted((k, v) for k, v in LABEL.findall(labels or "") if k != "model_name"))
            out[(name, fields)] = float(value)
    return out


def delta(before, after, name, **want):
    total = 0.0
    for (metric, fields), value in after.items():
        if metric != name:
            continue
        labels = dict(fields)
        if all(labels.get(k) == v for k, v in want.items()):
            total += value - before.get((metric, fields), 0.0)
    return total


def round_deltas(before, after):
    d = {}
    names = {"queue": "request_queue_time_seconds", "prefill": "request_prefill_time_seconds",
             "decode": "request_decode_time_seconds"}
    for stage in STAGES:
        for phase in PHASES:
            for part in ("sum", "count"):
                d["stage%s.%s.%s" % (stage, phase, part)] = delta(
                    before, after, "vllm:%s_%s" % (names[phase], part), stage=stage)
    for src, dst in HOPS:
        for kind in ("tx", "in_flight", "rx"):
            for part in ("sum", "count"):
                d["hop%s%s.%s.%s" % (src, dst, kind, part)] = delta(
                    before, after, "vllm_omni:transfer_%s_s_%s" % (kind, part), from_stage=src, to_stage=dst)
    for name in ("audio_ttfp_s", "audio_underrun_s", "audio_rtf", "e2e_request_latency_s"):
        for part in ("sum", "count"):
            d["%s.%s" % (name, part)] = delta(before, after, "vllm_omni:%s_%s" % (name, part))
    d["audio_continuity_ok"] = delta(before, after, "vllm_omni:audio_continuity_ok_total", threshold_ms="100")
    return d


def parse_timing(path):
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            if "[OmniTiming]" not in line:
                continue
            m = TIMING.search(ANSI.sub("", line))
            if not m:
                sys.exit("unparsed timing line in %s: %s" % (path, line[:200]))
            mon, day, hh, mm, ss, rid, total, stages, transfers = m.groups()
            second = calendar.timegm((YEAR, int(mon), int(day), int(hh), int(mm), int(ss))) - 3600 * LOG_UTC_OFFSET_HOURS
            stage_times = dict(p.split(":") for p in stages.split(",")) if stages else {}
            hops = dict(p.split("=") for p in transfers.split(",")) if transfers else {}
            rows.append({
                "second": second, "req": rid, "total": float(total),
                "stages": {k: float(v.rstrip("s")) for k, v in stage_times.items()},
                "transfers_ms": {k: float(v.rstrip("ms")) for k, v in hops.items()},
            })
    return rows


def is_probe(row):
    return set(row["stages"]) == {"0"}


def assign(rows, rounds):
    """Split the timing lines, in log (completion) order, into rounds.

    The client sends a text-only drain probe after every request of a round has
    finished, so a round's lines end with its last probe line. A round that
    directly follows another starts after that round's last probe; the first
    round after a pause starts with the lines whose request fits between the
    round's start and the end of the line's completion second (the logged
    total is rounded to 10 ms), leaving out the previous phase's probe. Returns
    the lines per round and the number of rounds without a probe line.
    """
    assigned = {}
    missing = 0
    previous_end, previous_probe = None, None
    for i in sorted(range(len(rounds)), key=lambda k: rounds[k]["start"]):
        r = rounds[i]
        window = [k for k, row in enumerate(rows) if row["second"] + 1 > r["start"] and row["second"] <= r["end"]]
        probes = [k for k in window if is_probe(rows[k]) and rows[k]["second"] >= r["end"] - 2]
        last = max(probes) if probes else max(window)
        missing += not probes
        if previous_end is not None and r["start"] - previous_end < 1.0:
            picked = [k for k in window if previous_probe < k <= last]
        else:
            picked = [k for k in window if k <= last
                      and rows[k]["second"] + 1 - r["start"] > rows[k]["total"] - 0.005
                      and (k in probes or not is_probe(rows[k]))]
        assigned[i] = [rows[k] for k in picked]
        previous_end, previous_probe = r["end"], last
    return assigned, missing


def cell_report(rounds, assigned):
    client = collections.defaultdict(list)
    server = collections.defaultdict(list)
    sums = collections.Counter()
    checks = []
    for i, r in enumerate(rounds):
        lines = assigned.get(i, [])
        audio = [x for x in lines if "1" in x["stages"]]
        probes = [x for x in lines if set(x["stages"]) == {"0"}]
        d = r["deltas"]
        checks.append({
            "round": r["round"], "audio_lines": len(audio), "probe_lines": len(probes),
            "requested": r["requested"], "metric_count": d["e2e_request_latency_s.count"],
            "line_total_sum": math.fsum(x["total"] for x in lines), "metric_sum": d["e2e_request_latency_s.sum"],
        })
        for row in r["requests"]:
            client["e2e_ms"].append(row["e2e_ms"])
            client["ttft_ms"].append(row["ttft_ms"])
            client["audio_ttfp_ms"].append(row["audio_ttfp_ms"])
            client["output_tokens"].append(row["output_tokens"])
            client["audio_duration_ms"].append(row["audio_duration_ms"])
        for x in audio:
            server["total_s"].append(x["total"])
            for s in STAGES:
                if s in x["stages"]:
                    server["stage%s_s" % s].append(x["stages"][s])
            server["after_thinker_s"].append(x["total"] - x["stages"]["0"])
            for hop, ms in x["transfers_ms"].items():
                server["transfer_%s_ms" % hop].append(ms)
        for k, v in d.items():
            sums[k] += v
    means = {}
    for s in STAGES:
        for phase in PHASES:
            c = sums["stage%s.%s.count" % (s, phase)]
            means["stage%s_%s_s" % (s, phase)] = sums["stage%s.%s.sum" % (s, phase)] / c if c else None
    for src, dst in HOPS:
        for kind in ("tx", "in_flight", "rx"):
            c = sums["hop%s%s.%s.count" % (src, dst, kind)]
            means["hop%s%s_%s_ms" % (src, dst, kind)] = 1000 * sums["hop%s%s.%s.sum" % (src, dst, kind)] / c if c else None
    for name in ("audio_ttfp_s", "audio_underrun_s", "audio_rtf"):
        c = sums[name + ".count"]
        means[name] = sums[name + ".sum"] / c if c else None
    c = sums["audio_underrun_s.count"]
    means["audio_continuity_ok_rate"] = sums["audio_continuity_ok"] / c if c else None
    return {
        "client": {k: summary(v) for k, v in client.items()},
        "server": {k: summary(v) for k, v in server.items()},
        "histogram_means": means,
        "checks": checks,
    }


def deployment(path):
    rounds = []
    for level in sorted(os.listdir(path)):
        if not re.fullmatch(r"c\d+", level):
            continue
        for name in sorted(os.listdir(os.path.join(path, level))):
            m = re.fullmatch(r"round-(\d+)\.json", name)
            if not m:
                continue
            base = os.path.join(path, level, "round-%s" % m.group(1))
            with open(base + ".json") as f:
                record = json.load(f)
            before = load_metrics(base + "-before.txt.gz")
            after = load_metrics(base + "-after.txt.gz")
            deltas = round_deltas(before, after)
            rounds.append({
                "level": int(level[1:]), "round": int(m.group(1)),
                "start": snapshot_time(base + "-before.txt.gz"), "end": snapshot_time(base + "-after.txt.gz"),
                "requested": record["requested"], "requests": record["requests"], "deltas": deltas,
                "expected_lines": int(round(deltas["e2e_request_latency_s.count"])),
            })
    rounds.sort(key=lambda r: r["start"])
    for a, b in zip(rounds, rounds[1:]):
        if a["end"] > b["start"]:
            sys.exit("overlapping round windows in %s" % path)
    log = os.path.join(path, "omni-timing.log")
    if not os.path.exists(log):
        log = os.path.join(path, "server.log")
    assigned, ambiguous = assign(parse_timing(log), rounds)
    cells = {}
    for level in sorted({r["level"] for r in rounds}):
        index = [i for i, r in enumerate(rounds) if r["level"] == level]
        cells[level] = cell_report([rounds[i] for i in index], {k: assigned.get(i, []) for k, i in enumerate(index)})
    return cells, ambiguous


def fmt(value, scale=1.0, digits=0):
    if value is None:
        return "-"
    return ("{:,.%df}" % digits).format(value * scale)


def pair(stats, scale=1.0, digits=0):
    if not stats:
        return "-"
    return "%s / %s" % (fmt(stats["p50"], scale, digits), fmt(stats["p100"], scale, digits))


def main():
    matrix, out_json, out_txt = sys.argv[1:4]
    modes = ("off", "local", "mooncake", "two_level")
    titles = {"off": "No cache", "local": "Local-only", "mooncake": "Mooncake-only", "two_level": "Combined"}
    report, problems = {}, []
    for prefix in ("4K", "8K", "16K"):
        for mode in modes:
            name = "%s-%s" % (prefix, mode)
            cells, ambiguous = deployment(os.path.join(matrix, name))
            report[name] = {"rounds_without_probe": ambiguous, "cells": cells}
            for level, cell in cells.items():
                for c in cell["checks"]:
                    if (c["audio_lines"] != c["requested"]
                            or abs(c["audio_lines"] + c["probe_lines"] - c["metric_count"]) > 0.5
                            or abs(c["line_total_sum"] - c["metric_sum"]) > 0.005 * c["metric_count"] + 0.01):
                        problems.append((name, level, c))
    with open(out_json, "w") as f:
        json.dump({"report": report, "problems": problems}, f, indent=1, sort_keys=True)
    rows = [
        ("Client E2E, P50 / P100 (ms)", lambda c: pair(c["client"]["e2e_ms"])),
        ("Client TTFT, P50 / P100 (ms)", lambda c: pair(c["client"]["ttft_ms"])),
        ("Client first audio, P50 / P100 (ms)", lambda c: pair(c["client"]["audio_ttfp_ms"])),
        ("Server total, P50 / P100 (ms)", lambda c: pair(c["server"]["total_s"], 1000)),
        ("Thinker (stage 0), P50 / P100 (ms)", lambda c: pair(c["server"]["stage0_s"], 1000)),
        ("  WAITING / PREFILL / DECODE, mean (ms)", lambda c: " / ".join(
            fmt(c["histogram_means"]["stage0_%s_s" % p], 1000) for p in PHASES)),
        ("After the Thinker until audio completes, P50 / P100 (ms)", lambda c: pair(c["server"]["after_thinker_s"], 1000)),
        ("Talker (stage 1) WAITING / PREFILL / DECODE, mean (ms)", lambda c: " / ".join(
            fmt(c["histogram_means"]["stage1_%s_s" % p], 1000) for p in PHASES)),
        ("Code2Wav (stage 2) WAITING / PREFILL / DECODE, mean (ms)", lambda c: " / ".join(
            fmt(c["histogram_means"]["stage2_%s_s" % p], 1000) for p in PHASES)),
        ("Thinker to Talker: send / in flight / receive, mean (ms)", lambda c: " / ".join(
            fmt(c["histogram_means"]["hop01_%s_ms" % k], 1, 2) for k in ("tx", "in_flight", "rx"))),
        ("Talker to Code2Wav: send / in flight / receive, mean (ms)", lambda c: " / ".join(
            fmt(c["histogram_means"]["hop12_%s_ms" % k], 1, 2) for k in ("tx", "in_flight", "rx"))),
        ("Worst audio underrun per request, mean (ms)", lambda c: fmt(c["histogram_means"]["audio_underrun_s"], 1000)),
        ("Audio continuity OK (worst underrun <= 100 ms)", lambda c: fmt(c["histogram_means"]["audio_continuity_ok_rate"], 100, 1) + "%"),
        ("Audio real-time factor, mean", lambda c: fmt(c["histogram_means"]["audio_rtf"], 1, 2)),
        ("Output tokens / audio duration (ms), mean", lambda c: "%s / %s" % (
            fmt(c["client"]["output_tokens"]["mean"], 1, 1), fmt(c["client"]["audio_duration_ms"]["mean"]))),
    ]
    out = []
    for prefix in ("4K", "8K", "16K"):
        levels = sorted(report["%s-off" % prefix]["cells"])
        for level in levels:
            cells = [report["%s-%s" % (prefix, m)]["cells"][level] for m in modes]
            n = cells[0]["client"]["e2e_ms"]["n"]
            out.append("### %s prefix, concurrency %d (%d timed requests per mode)\n" % (prefix, level, n))
            out.append("| | " + " | ".join(titles[m] for m in modes) + " |")
            out.append("| --- |" + " ---: |" * len(modes))
            for title, get in rows:
                out.append("| %s | %s |" % (title, " | ".join(get(c) for c in cells)))
            out.append("")
    out.append("Checks: %d round(s) failed; rounds without a probe line: %s" % (
        len(problems), {k: v["rounds_without_probe"] for k, v in report.items() if v["rounds_without_probe"]}))
    with open(out_txt, "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out[-1:]))
    if problems:
        for p in problems[:10]:
            print(p)
        sys.exit(1)


if __name__ == "__main__":
    main()
