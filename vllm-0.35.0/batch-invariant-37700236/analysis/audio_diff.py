"""Locate where each cached-mode WAV departs from the no-cache WAV.

For every accuracy answer whose audio sha256 differs from the no-cache answer,
report both lengths, the first and last differing samples and the largest int16
difference before and after CHUNK1_SAMPLES, the samples Code2Wav emits for the
first 4-frame chunk.

Usage: python3 -I audio_diff.py MATRIX_DIR CHUNK1_SAMPLES OUT_JSONL [MODE ...]
"""

import array
import json
import sys
import wave
from collections import Counter
from pathlib import Path


def samples(path):
    with wave.open(str(path), "rb") as handle:
        assert handle.getsampwidth() == 2 and handle.getnchannels() == 1
        return handle.getframerate(), array.array("h", handle.readframes(handle.getnframes()))


def answers(level_dir):
    results = json.loads((level_dir / "results.json").read_text())
    return {(r["document"], r["question"], r["entry"]): r for r in results["requests"]}


def main():
    matrix, cut, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    modes = sys.argv[4:] or ["off-repeat", "local", "mooncake", "two_level"]
    rows = []
    for mode in modes:
        for level in ("accuracy-c16", "accuracy-c32"):
            base, run = answers(matrix / "16K-off" / level), answers(matrix / f"16K-{mode}" / level)
            for key, ref in sorted(base.items()):
                got = run[key]
                if ref["audio_sha256"] == got["audio_sha256"]:
                    continue
                rate, x = samples(matrix / "16K-off" / level / ref["wav"])
                _, y = samples(matrix / f"16K-{mode}" / level / got["wav"])
                n = min(len(x), len(y))
                diff = [abs(x[i] - y[i]) for i in range(n)]
                changed = [i for i in range(n) if diff[i]]
                rows.append({
                    "mode": mode, "level": level, "document": key[0], "question": key[1], "entry": key[2],
                    "text_off": ref["text"], "text_mode": got["text"],
                    "samples_off": len(x), "samples_mode": len(y), "rate": rate,
                    "first_diff_sample": changed[0], "last_diff_sample": changed[-1],
                    "max_diff_before_chunk2": max(diff[:cut], default=0),
                    "max_diff_from_chunk2": max(diff[cut:], default=0),
                })
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for mode in modes:
        mine = [r for r in rows if r["mode"] == mode]
        starts = Counter("chunk 1" if r["first_diff_sample"] < cut else "chunk 2" for r in mine)
        same = sum(r["samples_off"] == r["samples_mode"] for r in mine)
        worst = max((max(r["max_diff_before_chunk2"], r["max_diff_from_chunk2"]) for r in mine), default=0)
        print(f"{mode}: {len(mine)} WAVs differ; {same} same length; first difference in "
              f"chunk 1: {starts['chunk 1']}, at or after the chunk 2 boundary: {starts['chunk 2']}; "
              f"largest int16 difference {worst}")


if __name__ == "__main__":
    main()
