"""Compare each deployment's outputs with the first uncached deployment's, request by request.

Usage: compare_exact.py MATRIX [--prefix 16K] [--require-batch-invariant] [--json OUT]

MATRIX holds one directory per deployment, named <prefix>-<name>; <prefix>-off is
the reference. Timed rounds (c*/round-*.json) are compared by request index on
text_sha256; accuracy phases (accuracy-c*/results.json) are compared by question
on text and audio_sha256. Exit status 1 when any compared output differs, a
request failed or is unmatched, or the deployments differ in prompts, revision
or (with --require-batch-invariant) kernel mode.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ORDER = ("off-repeat", "local", "mooncake", "two_level")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timed(cell: Path) -> dict:
    out = {}
    for path in sorted(cell.glob("c*/round-*.json")):
        for r in json.loads(path.read_text())["requests"]:
            out[(path.parent.name, path.stem, r["index"])] = r
    return out


def accuracy(cell: Path) -> dict:
    out = {}
    for path in sorted(cell.glob("accuracy-c*/results.json")):
        for r in json.loads(path.read_text())["requests"]:
            out[(path.parent.name, r["document"], r["question"], r["entry"])] = r
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--prefix", default="16K")
    parser.add_argument("--require-batch-invariant", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    cells = {p.name[len(args.prefix) + 1:]: p for p in sorted(args.matrix.glob(f"{args.prefix}-*")) if p.is_dir()}
    if "off" not in cells or len(cells) < 2:
        print(f"need {args.prefix}-off and at least one other deployment under {args.matrix}")
        return 1
    ok = True
    report = {"prefix": args.prefix, "deployments": {}, "timed": {}, "accuracy": {}}

    for name, cell in cells.items():
        manifest = json.loads((cell / "manifest.json").read_text()) if (cell / "manifest.json").is_file() else {}
        prompts = sha256(cell / "prompts.jsonl") if (cell / "prompts.jsonl").is_file() else None
        report["deployments"][name] = {
            "mode": manifest.get("mode"),
            "batch_invariant": manifest.get("batch_invariant"),
            "source_revision": manifest.get("source_revision"),
            "prompts_sha256": prompts,
        }
    seen = report["deployments"].values()
    same_prompts = all(d["prompts_sha256"] for d in seen) and len({d["prompts_sha256"] for d in seen}) == 1
    revisions = {d["source_revision"] for d in seen}
    kernels = {d["batch_invariant"] for d in seen}
    print(f"deployments: {', '.join(cells)}")
    print(f"identical prompts.jsonl: {same_prompts}; source revisions: {sorted(map(str, revisions))}; "
          f"batch_invariant: {sorted(map(str, kernels))}")
    ok &= same_prompts and len(revisions) == 1 and None not in revisions
    if args.require_batch_invariant:
        ok &= kernels == {True}

    base_t, base_a = timed(cells["off"]), accuracy(cells["off"])
    failed_off = sum(not r["success"] for r in [*base_t.values(), *base_a.values()])
    print(f"off: {len(base_t)} timed and {len(base_a)} accuracy requests, {failed_off} failed")
    ok &= failed_off == 0 and bool(base_t) and bool(base_a)

    names = [n for n in ORDER if n in cells] + sorted(set(cells) - set(ORDER) - {"off"})
    for name in names:
        t, a = timed(cells[name]), accuracy(cells[name])
        keys_t, keys_a = sorted(set(t) & set(base_t)), sorted(set(a) & set(base_a))
        unmatched = len(set(base_t) ^ set(t)) + len(set(base_a) ^ set(a))
        failed = sum(not r["success"] for r in [*t.values(), *a.values()])
        both_t = [k for k in keys_t if t[k]["success"] and base_t[k]["success"]]
        both_a = [k for k in keys_a if a[k]["success"] and base_a[k]["success"]]
        t_diff = [k for k in both_t if t[k]["text_sha256"] != base_t[k]["text_sha256"]]
        a_text = [k for k in both_a if a[k]["text"] != base_a[k]["text"]]
        a_audio = [k for k in both_a if a[k]["audio_sha256"] != base_a[k]["audio_sha256"]]
        report["timed"][name] = {"compared": len(both_t), "text_differs": [list(k) for k in t_diff]}
        report["accuracy"][name] = {
            "compared": len(both_a),
            "text_differs": [list(k) for k in a_text],
            "audio_differs": [list(k) for k in a_audio],
        }
        report["deployments"][name].update(failed=failed, unmatched=unmatched)
        print(f"{name} vs off: timed text {len(both_t) - len(t_diff)}/{len(both_t)} identical; accuracy text "
              f"{len(both_a) - len(a_text)}/{len(both_a)}, audio {len(both_a) - len(a_audio)}/{len(both_a)} "
              f"identical; {failed} failed, {unmatched} unmatched")
        for k in t_diff[:10]:
            print(f"  timed text differs: {k}")
        for k in a_text[:10]:
            print(f"  accuracy text differs: {k}: off={base_a[k]['text']!r} {name}={a[k]['text']!r}")
        for k in a_audio[:10]:
            print(f"  accuracy audio differs: {k}")
        ok &= not (t_diff or a_text or a_audio or failed or unmatched)

    report["identical"] = ok
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")
    print(f"all compared outputs identical: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
