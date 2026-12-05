# PR10491 H200 cache-restoration evidence

This archive accompanies the local/Mooncake cooperation implementation in
vllm-project/vllm-omni#10491. It contains committed-runtime measurements, actual
generated text/audio, correctness records, and separate diagnostic A/B results.

Measured runtime: `fbe864bfb1406fa2a1dfb614c981b5460f2bded9`.
Any subsequent comment cleanup has a whole-tree Python AST equality proof.
See [production-report.md](production-report.md) for the matched three-mode
results, round variability and tails, and
[production-summary.json](production-summary.json) for all values and gate checks.
Two additional matched16K combined runs compare unmodified`3c6b9bd6` and
unmodified`fbe864bf`, contributing72 timed requests and four output samples:
[committed base/head comparison](base-head-report.md), [base raw data](ab/base16K),
[head raw data](ab/head16K). They use one separately reserved GPU pair named in
that report. Their absolute values are not mixed into the production configuration
matrix on GPUs0/1. This pair supports existing-path restoration attribution.

## Experiment

- Two exclusively reserved physical GPUs0/1 on a shared host. `nvidia-smi`
  reports L20X; the host owner identifies these as H200. Each reports143771MiB.
  The GPUs have NV18 connectivity and NUMA affinity0; CPU scheduling was not pinned.
  Host CPU: two Intel Xeon Platinum8480C sockets,224 logical CPUs.
  The vLLM wheel has no tuned MoE configuration under the L20X alias, so all
  three modes use its default MoE configuration. Full server logs retain that warning.
- Python3.12.13, vLLM0.34.0 (`62d4bc3c7`), PyTorch2.14.0+cu130,
  transformers5.22.2, Mooncake CUDA13 package0.3.14, driver570.133.20.
- Qwen/Qwen3-Omni-30B-A3B-Instruct, revision
  `26291f793822fb6be9555850f06dfe95f2d7e695`, unquantized Thinker TP1, CUDA MRv2
  turn serving. Thinker on GPU0, Talker and Code2Wav on GPU1.
- Thinker-only BLNHC, same-node TCP Store, OMP1, normal performance kernels,
  prefill budget2048,16-token blocks,32 output text tokens and48-token greedy
  audio cap. GPU blocks/Store/transfer buffer/HS staging scale with prefix length:
  4K=1024/8GB/1GB/256MiB;8K=2048/16GB/2GB/512MiB;
  16K=4096/32GB/4GB/1024MiB. `GB` strings are the exact Store config inputs.
- Identical synthetic documents, questions, input token lengths and per-request
  audio durations across the three modes. Serial HTTP streaming with exactly
  one request in flight, ordered H,D1,H,D2,...,H,D6. H remains locally resident;
  D1..D6 exceed GPU capacity. The cache is populated before timing.
- One server deployment per mode and length, three rounds of12 timed requests.
  All valid rounds are retained. Warmup, initial population, telemetry drains,
  hit-source probes and sample-output collection are outside timing.
- Execution order:8K local/combined/Mooncake;16K Mooncake/combined/local;
  4K combined/local/Mooncake. Absolute values from earlier GPU pairs and
  Blackwell experiments must be interpreted separately.

The benchmark JSON field `max_concurrent_requests` counts requests touching a
one-second bucket and can exceed1 for this serial trace. The actual sender's
semaphore is configured with `--max-concurrency1`.

## Actual outputs and correctness

Open [samples/index.html](samples/index.html) from a local checkout for a playable
comparison. Each mode and length includes hot and overflow samples: exact request,
text, received SSE, transport arrival times, original received WAV chunks, final
concatenated WAV, source counters and continuity statistics. GitHub's file view
also exposes each WAV as a downloadable file. These are model-generated outputs,
not ground-truth references. The capped utterances can end mid-sentence.

Output samples were recorded after the timed trace. Normal kernels can produce
different text/audio because cached and uncached prefill use different shapes;
the performance runs do not assert bitwise output equality.

Separate strict production-path tests at the measured runtime compared embeddings,
selected hidden states, packed Talker inputs, generated token IDs and generated
audio exactly against independent cache-off repeats, using batch-invariant kernels.
Both full GPU tests passed, with maximum audio difference0. They cover local,
external and mixed hits, promotion followed by a local hit, failed reads and
changed image/audio content. [Validation records](validation) also include
440 CPU passes/3 skips and8 native Store passes. Suite counts overlap.
The skips were one CUDA-only leftover-copy test with devices hidden and two
unavailable Ray TP variants outside the supported TP1 Mooncake scope.

## Reproduce

Use the measured runtime above and a local copy of the pinned checkpoint with the
listed package versions. `mooncake_master` must be on the environment's PATH.
From this evidence checkout, set `SOURCE`, `MODEL_DIR` and a new `RESULT_ROOT`.
On this shared host, invoke the script through its GPU scheduler:

```bash
export SOURCE=/path/to/measured/vllm-omni
export MODEL_DIR=/path/to/Qwen3-Omni-30B-A3B-Instruct
export RESULT_ROOT=/tmp/pr10491-reproduced
gpu run --gpus 2 --wait 1h --timeout 75m --note 'PR10491 reproduction' -- \
  bash reproduce/reproduce.sh
```

The three-mode script is a portable rendering of the measured command matrix.
`reproduce/benchmark_measured.py` preserves the exact timed harness. The portable
`benchmark.py` changes only the post-timing sample collector path to an adjacent
file lookup; the timing path is unchanged. [Harness provenance](harness-provenance.json)
records the underlying measurement harness and its two changes: saved P100 and
post-timing actual-output collection. No diagnostic hooks, global Torch patches,
GC changes, skipped integrity checks or special performance kernels were used.

Recheck archived populations and source counts without initializing CUDA:

```bash
CUDA_VISIBLE_DEVICES='' VLLM_TARGET_DEVICE=cpu \
  uv run --no-sync --project "$SOURCE" python reproduce/summarize.py \
  --root results --require-complete
```

Cache-hit and Mooncake-operation metric lines are retained verbatim. Other
metrics are omitted from this public archive; complete raw files remain in the
original local run directory. Per-cell manifests include package inventories,
checkpoint metadata hashes, input/length/configuration details and source HEAD.

## Isolated diagnostics

The main production table measures the full committed implementation. Earlier
same-server A/B phases under [diagnostics](diagnostics) isolate HS assembly,
promotion staging and one-batch prefetch on frozen base`3c6b9bd6`, using scoped
temporary hooks. Those files do not represent separate production commits and
must not replace the committed-runtime table. The older8K Mooncake deployment
that overlapped an accidental GPU-initializing CPU probe is excluded in full;
the isolation event is recorded. The production matrix reruns that cell cleanly.

The restoration improvements bound KV receiver calls to whole objects with a
96MiB byte target, assemble validated HS into preallocated output rows with two
decode workers, read at most one16MiB HS batch ahead, and overlap the next
promotion staging chunk with the previous pool write. Per-read pools drain before
staging release; whole-prefix validation, writer-slot ownership and the final
promotion barrier remain mandatory. Ordinary local-only save/read code paths
are unchanged by these optimizations.

## Limits

This archive supports the measured serial mixed trace on this GPU pair. It does
not establish universal nonregression, inter-node/RDMA performance, TP/DP scaling,
long-audio quality, duplex performance, or request concurrency above1. There is
one deployment per final cell, so the three rounds do not measure independent
deployment variability. Per-stage durations are unavailable in this SSE path;
native KV/HS/joint timings are reported instead. E2E/audio P50 is retained per
12-request round; the raw output does not contain per-request E2E arrays, so no
global E2E median is fabricated. P100 is the maximum across all36 requests.
