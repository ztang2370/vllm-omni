"""Run the published H200 deployment with a concurrency-capable HTTP trace."""
import argparse
import hashlib
import sys
from pathlib import Path


HARNESS_SHA256 = "6100ccbc0fcbda76c095136149bf8d7e1201f0af07252e0da1d74f2947208714"


def adapt_harness(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != HARNESS_SHA256:
        raise ValueError("Expected psv666's reproduce/benchmark.py from evidence commit b2146298")
    program = source.decode()
    start = program.index("    workloads = {")
    end = program.index("    master = server = None", start)
    # Keep the original model setup, server, Store, tokenizer and document generator.
    program = program[:start] + program[end:]
    start = program.index("        def bench(")
    end = program.index("        memory = subprocess.check_output(", start)
    routine = '''        from client import run_client
        run_client(args, out, tokenizer, documents, write_prompts, port, metrics_port, env)
'''
    program = program[:start] + routine + program[end:]
    return program.replace(
        '    args = parser.parse_args()',
        '''    parser.add_argument("--requests-per-round", type=int, default=96)
    parser.add_argument("--accuracy-concurrency", type=int, nargs="*", default=[16, 32],
                        help="after timing, answer distinct document questions at these caps")
    parser.add_argument("--accuracy-text-tokens", type=int, default=24)
    parser.add_argument("--transcribe-root", type=Path,
                        help="skip measurement; transcribe accuracy audio under this matrix")
    parser.set_defaults(workloads=["mixed"], hot_documents=1, overflow_documents=6,
                        concurrency=[1, 16, 32], rounds=3)
    args = parser.parse_args()
    if (len(set(args.concurrency)) != len(args.concurrency) or min(args.concurrency) < 1
            or args.requests_per_round % 12 or args.requests_per_round < max(args.concurrency)
            or args.rounds < 1):
        parser.error("require positive distinct concurrency caps, balanced full traces and enough requests")
    if (len(set(args.accuracy_concurrency)) != len(args.accuracy_concurrency)
            or any(cap < 1 for cap in args.accuracy_concurrency) or args.accuracy_text_tokens < 1):
        parser.error("require positive distinct accuracy caps and a positive text budget")
    if args.transcribe_root and args.mode != "off":
        parser.error("transcribe with the uncached deployment")
    if args.workloads != ["mixed"] or (args.hot_documents, args.overflow_documents) != (1, 6):
        parser.error("the published mixed trace uses one hot document and six overflow documents")''',
    ).replace(
        '        "stage_id": 0,',
        '        "stage_id": 0,\n        "env": {"VLLM_KV_CACHE_LAYOUT": "BLNHC"},',
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--harness", type=Path, required=True)
    opts, remaining = parser.parse_known_args()
    program = adapt_harness(opts.harness)
    sys.argv = [str(opts.harness), *remaining]
    exec(compile(program, str(opts.harness), "exec"), {"__name__": "__main__", "__file__": str(opts.harness)})
