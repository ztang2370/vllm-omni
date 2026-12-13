"""Which audio chunks reached the client within WINDOW_MS of another request's chunk.

Code2Wav decodes the chunks that are ready in the same step together. The client
records when each answer's first audio arrived (start_s + audio_ttfp_ms) and when the
answer ended (end_s, the last chunk for two-chunk answers). For each deployment this
counts answers whose first or last chunk arrived within WINDOW_MS of another
answer's, and checks each differing WAV (audio_diff.py output) against the chunk
where its difference starts.

Usage: python3 -I chunk_timing.py MATRIX_DIR AUDIO_DIFF_JSONL CHUNK1_SAMPLES WINDOW_MS
"""

import json
import sys
from pathlib import Path


def near_another(times, window):
    order = sorted(times.items(), key=lambda item: item[1])
    near = set()
    for i, (key, t) in enumerate(order):
        if (i and t - order[i - 1][1] < window) or (i + 1 < len(order) and order[i + 1][1] - t < window):
            near.add(key)
    return near


def main():
    matrix, diff_path = Path(sys.argv[1]), Path(sys.argv[2])
    cut, window = int(sys.argv[3]), float(sys.argv[4]) / 1000
    diffs = [json.loads(line) for line in diff_path.read_text().splitlines()]
    for mode in ("off", "off-repeat", "mooncake", "local", "two_level"):
        for level in ("accuracy-c16", "accuracy-c32"):
            requests = json.loads((matrix / f"16K-{mode}" / level / "results.json").read_text())["requests"]
            by_key = {(r["document"], r["question"], r["entry"]): r for r in requests}
            first = near_another({k: r["start_s"] + r["audio_ttfp_ms"] / 1000 for k, r in by_key.items()}, window)
            last = near_another({k: r["end_s"] for k, r in by_key.items()}, window)
            mine = [d for d in diffs if d["mode"] == mode and d["level"] == level]
            in_first = [d for d in mine if d["first_diff_sample"] < cut]
            in_second = [d for d in mine if d["first_diff_sample"] >= cut]
            keys = lambda rows: [(d["document"], d["question"], d["entry"]) for d in rows]
            two_chunk = [k for k in keys(in_second) if by_key[k]["audio_chunks"] == 2]
            print(
                f"{mode} {level}: first chunk near another {len(first)}/{len(by_key)}, "
                f"last chunk near another {len(last)}/{len(by_key)}; "
                f"WAVs differing from chunk 1: {len(in_first)}, first chunk near another: "
                f"{sum(k in first for k in keys(in_first))}; "
                f"from chunk 2: {len(in_second)} ({len(two_chunk)} two-chunk answers), last chunk near another: "
                f"{sum(k in last for k in two_chunk)}"
            )


if __name__ == "__main__":
    main()
