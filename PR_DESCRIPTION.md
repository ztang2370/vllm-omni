Enable local GPU prefix caching alongside Mooncake for Qwen3-Omni turn serving. Implements #10335 after #10107 and #10321. Resident prefixes use the local path; evicted prefixes restore KV and matching hidden states from Mooncake. This update also reduces same-node restoration overhead so the tested H200 mixed trace benefits at 4K, 8K and 16K.

## Contributor intent (required human answers)

Public intent source: #10335. Support local GPU prefix caching with Mooncake KV/HS caching for Qwen3-Omni.

### 1. What outcome do you want to achieve?

Reuse local prefixes first and retain useful reuse after GPU eviction, with experiments checking local-cache performance and identifying a workload that benefits from both tiers.

### 2. What is the highest-leverage variable for that outcome?

Cacheable prompt tokens reused with both KV and matching hidden states instead of recomputation, while preserving resident-hit latency.

### 3. How will this work move that variable?

Look up the remaining suffix, restore its KV and hidden states, and promote captures into the local pool for subsequent hits.

### 4. Whose customer or user needs does this address, and what are those needs?

Qwen3-Omni turn-serving users with bounded GPU cache capacity who need repeated prefixes to remain reusable after eviction.

## Purpose

Previously, Mooncake disabled local Thinker caching. Explicit `enable_prefix_caching: true` now enables cooperation. Unset/false retains Mooncake-only; without Mooncake, local-only behavior is unchanged.

- Full local hits bypass external lookup. Partial hits query only the remaining complete blocks; validated external captures are installed before receive completion.
- The existing local pool assembles local, promoted, and fresh rows once. GPU KV ownership remains paired with the local **CPU** capture pool, including delayed readers and preemption/failure recovery.
- Fresh complete prompt blocks are saved asynchronously, best effort; reused blocks are not saved again. This is proactive population, not eviction-triggered offload.
- Local/external/recomputed token accounting and retained connector statistics make the hit sources observable.

Updated contracts/guidance: `docs/configuration/kv_offload.md`, `docs/design/feature/mooncake_kv_hs_cache.md`, `docs/design/feature/prefix_caching.md`, and `docs/design/module/ar_runtime.md`.


### Bounded restore work

On the tested same-node path, KV and HS copies share Mooncake 0.3.14's [single-worker memcpy pool](https://github.com/kvcache-ai/Mooncake/blob/e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c/mooncake-store/src/transfer_task.cpp#L679). A large KV call delays HS; the previous HS path also materialized and concatenated separate block tensors. The update:

- Targets 96 MiB per native KV receiver call at whole-object boundaries, preserving oversized objects and per-key status order. Lookup, HS and writer Store handles retain their original behavior.
- Validates each HS digest/header and copies disjoint block rows directly into preallocated CPU outputs with two decode workers.
- Reads at most one 16 MiB HS batch ahead while decoding the current batch. Per-read I/O/decode pools drain before the read returns, including failed submissions that already queued work.
- Stages the next external-promotion chunk while the previous pool write runs. Writer-held staging pages, delayed-reader preservation and the final commit barrier remain in force.

Thinker-only BLNHC is an explicit configuration recommendation; deployment defaults are unchanged. The four restore optimizations add no public knobs and do not change ordinary local-only save/read paths. `promote_blocks` is called only by the Mooncake capture bridge. Per Thinker worker, at most six additional CPU workers exist across the existing two active HS reads; one-batch lookahead fits the existing three-times-row staging reservation. There is no persistent executor state, changed wire format, skipped integrity check, global Torch patch or GC change.

## Test Plan

Measured runtime: `fbe864bfb1406fa2a1dfb614c981b5460f2bded9`. The final comment-only cleanup has a [whole-tree AST comparison](https://github.com/ztang2370/vllm-omni/blob/b214629818c1e67491383c09e191d6b3c6708c35/validation/runtime-equivalence.json).

Two exclusively reserved physical H200 GPUs 0/1 on a shared host (`nvidia-smi` alias L20X, 143771 MiB each), Xeon Platinum 8480C, Python 3.12.13, vLLM 0.34.0 (`62d4bc3c7`), PyTorch 2.14.0+cu130, transformers 5.22.2, Mooncake CUDA 13 package 0.3.14 and driver 570.133.20. Checkpoint: Qwen3-Omni-30B-A3B-Instruct revision `26291f793822fb6be9555850f06dfe95f2d7e695`, unquantized BF16 Thinker TP=1, CUDA MRv2 turn serving, Thinker-only BLNHC, same-node TCP, OMP=1 and normal performance kernels.

Every cell runs one serial HTTP streaming trace, H,D1,H,D2,...,H,D6, three rounds of 12 timed requests, with 32 text tokens and a 48-token greedy audio cap. H remains resident; the six D prefixes exceed GPU capacity. GPU block capacity, Store size, transfer buffer and HS staging scale with prefix length. Warmup, population, telemetry drains, source probes and output collection are excluded from timing. All valid rounds are retained. Execution order varies by length. See the [exact commands, package/config manifests and raw results](https://github.com/ztang2370/vllm-omni/tree/b214629818c1e67491383c09e191d6b3c6708c35) and [round variability/P50/P100](https://github.com/ztang2370/vllm-omni/blob/b214629818c1e67491383c09e191d6b3c6708c35/production-report.md).

## Test Result

### Committed-runtime H200 matrix

**324/324 timed requests succeeded.** Means below are request-weighted milliseconds; each row has 18 hot and 18 overflow requests. Input lengths and per-request audio durations match across modes. Hit counters and successful native joint restores verify the actual reuse source.

| Prefix | Cache mode | Requests | Hot TTFT | Overflow TTFT | Overall TTFT | Audio TTFP | E2E |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | Local-only | 36 | 35.80 | 127.29 | 81.54 | 180.45 | 442.28 |
| 4K | Mooncake-only | 36 | 103.63 | 102.98 | 103.31 | 197.83 | 459.32 |
| 4K | Combined | 36 | 33.36 | 115.06 | 74.21 | 165.79 | 426.35 |
| 8K | Local-only | 36 | 75.61 | 245.88 | 160.74 | 322.22 | 592.68 |
| 8K | Mooncake-only | 36 | 191.13 | 192.28 | 191.71 | 348.08 | 615.06 |
| 8K | Combined | 36 | 63.60 | 215.27 | 139.43 | 290.35 | 561.43 |
| 16K | Local-only | 36 | 143.64 | 535.28 | 339.46 | 650.72 | 921.00 |
| 16K | Mooncake-only | 36 | 389.90 | 391.01 | 390.45 | 735.89 | 1005.03 |
| 16K | Combined | 36 | 121.91 | 401.88 | 261.89 | 603.59 | 872.02 |

For this trace, combined caching improves all five mean metrics versus local at every tested length. Reductions:

| Prefix | Hot TTFT | Overflow TTFT | Overall TTFT | Audio TTFP | E2E |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 6.8% | 9.6% | 9.0% | 8.1% | 3.6% |
| 8K | 15.9% | 12.5% | 13.3% | 9.9% | 5.3% |
| 16K | 15.1% | 24.9% | 22.9% | 7.2% | 5.3% |

Mooncake-only also beats local recomputation for overflow requests at all three lengths; its frequent-request path still pays for external restoration. The combined path retains the faster local hot path. These results cover this GPU pair and workload, not universal nonregression.

Native per-restore means in milliseconds, from the saved production counters:

| Prefix | Cache mode | KV read | HS read and assembly | Joint restore, including promotion |
| --- | --- | ---: | ---: | ---: |
| 4K | Mooncake-only | 57.71 | 60.29 | 61.41 |
| 4K | Combined | 56.53 | 59.72 | 73.16 |
| 8K | Mooncake-only | 115.71 | 110.69 | 118.65 |
| 8K | Combined | 118.79 | 110.35 | 142.71 |
| 16K | Mooncake-only | 227.10 | 198.21 | 230.98 |
| 16K | Combined | 222.12 | 193.15 | 263.85 |

Combined restoration also writes the validated HS rows into the local pool before receive completion; Mooncake-only returns those rows directly. This promotion is included in combined `joint_load`, and full local hits bypass the Store. KV and HS overlap, so their times must not be added. Per-stage durations are unavailable in this SSE path. E2E/audio medians are retained per 12-request round, and P100 is the maximum across all 36 requests; no global E2E median is inferred from round medians.

### Correctness and actual outputs

- Targeted CPU tests: **440 passed, 3 skipped**. Skips: one CUDA-only leftover-copy test with devices hidden; two unavailable Ray TP variants outside the supported TP1 Mooncake scope.
- Real native Mooncake Store: **8 passed**.
- Both full GPU turn acceptance tests passed against independent cache-off repeats. Embeddings, selected hidden states, packed Talker inputs, token IDs and generated audio match exactly with batch-invariant kernels; audio maximum difference **0**. Coverage includes local/external/mixed hits, promotion followed by local reuse, failed reads and changed image/audio content.
- All applicable local pre-commit hooks passed, including Ruff, mypy for Python 3.10, markdownlint, SPDX, forbidden imports and torch.cuda checks. [Validation records](https://github.com/ztang2370/vllm-omni/tree/b214629818c1e67491383c09e191d6b3c6708c35/validation). Suite counts overlap.

Actual model-generated text/audio was recorded after timing for hot and overflow inputs in all nine cells. [All 18 samples, exact requests, received SSE/chunks, final WAVs and continuity records](https://github.com/ztang2370/vllm-omni/tree/b214629818c1e67491383c09e191d6b3c6708c35/samples); download the evidence and open `samples/index.html` for the playable comparison. Representative outputs:

| 8K mode | Hot output | Overflow output |
| --- | --- | --- |
| local | [WAV](https://github.com/ztang2370/vllm-omni/raw/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-local/hot/output.wav), [text](https://github.com/ztang2370/vllm-omni/blob/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-local/hot/output.txt) | [WAV](https://github.com/ztang2370/vllm-omni/raw/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-local/overflow/output.wav), [text](https://github.com/ztang2370/vllm-omni/blob/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-local/overflow/output.txt) |
| mooncake | [WAV](https://github.com/ztang2370/vllm-omni/raw/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-mooncake/hot/output.wav), [text](https://github.com/ztang2370/vllm-omni/blob/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-mooncake/hot/output.txt) | [WAV](https://github.com/ztang2370/vllm-omni/raw/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-mooncake/overflow/output.wav), [text](https://github.com/ztang2370/vllm-omni/blob/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-mooncake/overflow/output.txt) |
| two_level | [WAV](https://github.com/ztang2370/vllm-omni/raw/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-two_level/hot/output.wav), [text](https://github.com/ztang2370/vllm-omni/blob/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-two_level/hot/output.txt) | [WAV](https://github.com/ztang2370/vllm-omni/raw/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-two_level/overflow/output.wav), [text](https://github.com/ztang2370/vllm-omni/blob/b214629818c1e67491383c09e191d6b3c6708c35/samples/8K-two_level/overflow/output.txt) |

These capped outputs are generated samples, not ground truth, and can end mid-sentence. Normal-kernel text/audio can differ across prefill shapes; timing samples do not establish bitwise equivalence. The separate batch-invariant acceptance tests provide that equivalence guard.

### Committed base/head restoration comparison

Two additional combined 16K deployments compare unmodified base `3c6b9bd6` and unmodified head `fbe864bf` on the same physical GPUs `4,6`, with matched environment, model/configuration, workload, warmup, three rounds of 12, and output budgets. **72/72 additional timed requests succeeded**, with source/native counters and actual text/audio retained. These two rows use a separate GPU pair; their absolute values are not mixed with the production configuration table on GPUs 0/1. All values below are milliseconds.

| 16K combined runtime | Requests | Hot TTFT | Overflow TTFT | Overall TTFT | Audio TTFP | E2E | Joint restore |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `3c6b9bd6` | 36 | 116.87 | 648.83 | 382.85 | 669.02 | 942.89 | 515.28 |
| Head `fbe864bf` | 36 | 112.93 | 400.49 | 256.71 | 536.13 | 806.50 | 272.36 |

On this representative workload, the committed restoration stack reduces overflow TTFT by **38.3%** and joint-restore time by **47.1%**. [Exact matching checks, all raw rounds, native timings and output samples](https://github.com/ztang2370/vllm-omni/blob/b214629818c1e67491383c09e191d6b3c6708c35/base-head-report.md). This comparison attributes the stack's existing-path improvement; individual component percentages remain diagnostic-only.

### Isolated restoration experiments

[Diagnostic A/B records](https://github.com/ztang2370/vllm-omni/tree/b214629818c1e67491383c09e191d6b3c6708c35/diagnostics) separately isolate KV chunking, HS assembly, promotion staging and HS lookahead on frozen base `3c6b9bd6` with scoped hooks and the unchanged request sender. They are not production commits and their absolute times are not mixed into the table above. One older 8K Mooncake deployment overlapped an accidental GPU-initializing CPU probe and is excluded in full; the production matrix reran it cleanly.

Limits: one deployment per final cell, so three rounds do not establish independent-deployment variability. Inter-node/RDMA performance, request concurrency above 1, TP/DP scaling, duplex performance, long-audio quality and peak memory were not measured. Receiver batching applies to Mooncake transport calls; performance evidence here is limited to same-node TCP.

## Independent pre-review

Score: **90/100**. Reviewed target `3b40ae1a289d82d4564a3173daa7a132b4f66f80`, comparison merge base `e037700200ae2d9e45a13b06f07bd7b0313e2440`, outgoing head `ef6ecf28ee2cfd0a9c22376fc02fa1c82c2bb1d9`. Static source/ownership review, contributor test evidence and the linked performance/output artifacts are included. Human maintainer review and current CI remain required.

<details>
<summary>Historical Blackwell validation and measurements, at their original revisions</summary>

The following measurements were made before the H200 restoration update, on a different GPU architecture and pair. Their original software and implementation pins are retained.



### vLLM 0.34.0 Blackwell end-to-end retest

We tested PR commit `3c6b9bd6fc9c75cbea236d9f1543c2169a56dc72` with vLLM 0.34.0 (`62d4bc3c7`), PyTorch 2.14.0+cu130, Mooncake 0.3.14, Python 3.12.16, and driver 590.48.01. The deployment used two RTX PRO 6000 Blackwell Server Edition GPUs, Qwen3-Omni-30B-A3B-Instruct at `26291f793822fb6be9555850f06dfe95f2d7e695`, MRv2 turn serving, and an unquantized Thinker with TP=1.

The serial HTTP streaming trace alternated one hot document with six overflow documents (`H, D1, H, D2, …, H, D6`). Each document had a 4,096-token prefix. The Thinker had 1,024 GPU KV blocks of 16 tokens and a 2,048-token prefill budget. Mooncake-enabled modes used an 8 GiB same-node TCP Store. All modes used normal kernels, one OpenMP thread, 32 output text tokens, and a 48-token greedy audio cap.

Each server launch completed three rounds of 12 timed requests. Warmup, cache population, metric drains, and source probes were outside timing. We launched each mode twice with the default Thinker layout, first in local/Mooncake/combined order and then in reverse. For the layout comparison, we launched each mode once more in reverse order with `VLLM_KV_CACHE_LAYOUT=BLNHC` set on the Thinker only.

## Test Result

### Blackwell end-to-end latency at `3c6b9bd6`

All **324/324** timed requests completed with 32 text tokens and streamed audio. The table reports request-weighted means in milliseconds. TTFT is client-observed time to the first text token. Each row contains equal numbers of hot and overflow requests.

| Thinker KV layout | Cache mode | Requests | Hot TTFT | Overflow TTFT | Overall TTFT | Mean E2E |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Default (`LBNHC`) | Local-only | 72 | 28.50 | 197.39 | 112.95 | 475.37 |
| Default (`LBNHC`) | Mooncake-only | 72 | 156.52 | 156.44 | 156.48 | 515.73 |
| Default (`LBNHC`) | Combined | 72 | 28.55 | 164.01 | 96.28 | 459.39 |
| Block-first (`BLNHC`) | Local-only | 36 | 28.64 | 196.71 | 112.68 | 477.43 |
| Block-first (`BLNHC`) | Mooncake-only | 36 | 68.33 | 67.64 | 67.99 | 432.28 |
| Block-first (`BLNHC`) | Combined | 36 | 28.55 | 75.79 | 52.17 | 415.56 |

With the default layout, combined caching retained local-hit latency. An evicted prefix took **164.01 ms** to first text token with combined caching versus **197.39 ms** with local recomputation. In both layouts, combined-mode source probes showed **4,112 tokens reused locally** for H and **4,112 reused externally** for D1. Each timed round recorded 24,672 reused tokens from each tier.

The layout comparison kept the model, GPU cache capacity, and restored KV volume fixed. Each external restore read 257 blocks totaling 385.5 MiB of KV. A startup diagnostic at connector registration recorded 48 destination segments of 32 KiB per block with the default layout and one segment of 1.5 MiB with block-first. In the serving runs, combined-mode mean KV read time (`load_get`) fell from **103.91 to 16.74 ms** per external restore. Mean time for the overlapping KV and hidden-state restore (`joint_load`) fell from **130.09 to 41.33 ms**. Overflow TTFT fell by **88.22 ms**, while hot TTFT stayed at **28.55 ms**. These results cover this GPU pair, same-node Store, and serial workload.

<details>
<summary>Reproduce the vLLM 0.34.0 Blackwell mixed trace</summary>

Use two GPUs and a local copy of the checkpoint at the revision above. Run from the measured PR checkout with the pinned runtime and `mooncake_master` on `PATH`. Extract the [archived benchmark](https://github.com/ztang2370/vllm-omni/blob/61baa3008340472efb899ef53933c98f3ff55a87/benchmarks/prefix_cache/benchmark_multilayer.py) and verify its SHA-256 before launching the three modes.

```bash
work=$(mktemp -d)
git show 61baa3008340472efb899ef53933c98f3ff55a87:benchmarks/prefix_cache/benchmark_multilayer.py > "$work/benchmark_multilayer.py"
echo "88afffc96f5ff809b081918008a89ed2770085697d0ef76a4e47564c778f15f0  $work/benchmark_multilayer.py" | sha256sum -c - || exit 1
export OMP_NUM_THREADS=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_TARGET_DEVICE=cuda
export VLLM_WORKER_MULTIPROC_METHOD=spawn
unset VLLM_BATCH_INVARIANT VLLM_KV_CACHE_LAYOUT MC_STORE_MEMCPY
deploy="$PWD/vllm_omni/deploy/qwen3_omni_moe_mrv2.yaml"
cat > "$work/thinker-block-first.yaml" <<YAML
base_config: $deploy
stages:
  - stage_id: 0
    env:
      VLLM_KV_CACHE_LAYOUT: BLNHC
YAML
for run in default1 default2 block_first; do
  modes=(local mooncake two_level)
  if [[ $run != default1 ]]; then modes=(two_level mooncake local); fi
  if [[ $run == block_first ]]; then deploy="$work/thinker-block-first.yaml"; fi
  for mode in "${modes[@]}"; do
    rpc=$(mktemp -d)
    VLLM_RPC_BASE_PATH="$rpc" python "$work/benchmark_multilayer.py" \
      --source "$PWD" --model /path/to/Qwen3-Omni-30B-A3B-Instruct \
      --model-revision 26291f793822fb6be9555850f06dfe95f2d7e695 \
      --deploy-config "$deploy" --mode "$mode" --output-dir "$work/$run-$mode" \
      --num-gpu-blocks 1024 --block-size 16 --prefix-tokens 4096 \
      --hot-documents 1 --overflow-documents 6 --rounds 3 --concurrency 1 \
      --output-tokens 32 --audio-output-tokens 48 --store-size 8GB \
      --max-hs-bytes 268435456 --workloads mixed
  done
done
```

</details>

<details>
<summary>Historical Blackwell results on vLLM 0.33.0 at 61baa300</summary>

**vLLM Version:** 0.33.0, `4ba787ec9959e566d3b587a796dff07673324da5`.

**vLLM-Omni Commit:** baseline `7fa9bbf24892d55e87a453408ecbbfd7a9a949d9` plus this implementation. All 2,448 tracked runtime Python/YAML/JSON files match the measured candidate. Historical measurement commit: `61baa3008340472efb899ef53933c98f3ff55a87` (three signed-off commits).

Environment: Python 3.12.16, PyTorch 2.14.0, Mooncake CUDA 13 package 0.3.12.post1, driver 590.48.01; two RTX PRO 6000 Blackwell Server Edition GPUs, 97,887 MiB each. Model: `Qwen/Qwen3-Omni-30B-A3B-Instruct`, revision `26291f793822fb6be9555850f06dfe95f2d7e695`. Combined GPU validation covers turn serving, MRv2, unquantized Thinker TP=1.

### Historical test results

- Targeted cache/connector/configuration tests: **431 passed, 3 skipped**.
- Scheduler directory: **568 passed**.
- Native Store tests: **8 passed**.
- Full GPU turn acceptance: **2 passed** in 468.67 s. Independent cache-off repeats, local-only, and combined modes match embeddings, selected hidden states, packed Talker inputs, generated tokens, and generated audio with batch-invariant kernels. Covers local/external/mixed hits, promotion, failed reads, and changed image/audio content.
- All applicable pre-commit hooks passed. Final typed-fixture cleanup check: **132 passed, 1 skipped**; all applicable hooks passed again afterward.

Suite counts overlap. Combined duplex, inter-node/RDMA performance, and peak memory were not measured.

Validation commands (native Store/GPU tests require `MOONCAKE_CONFIG_PATH` for a running Store):

```bash
python -m pytest tests/distributed/test_mooncake_connector.py tests/distributed/test_mooncake_thinker_captures.py tests/worker_v2/test_mooncake_capture.py tests/core/test_prefix_cache.py tests/core/test_prefix_cache_mrv2.py tests/core/test_prefix_cache_adapter.py tests/core/test_prefix_cache_runner_mixin.py tests/worker_v2/test_prefix_cache.py tests/engine/test_map_offload_config.py tests/core/sched/test_connector_stats_retention.py -q --run-level core_model
python -m pytest tests/core/sched -q --run-level core_model
python -m pytest tests/distributed/test_mooncake_hs_store.py -q --run-level core_model
VLLM_BATCH_INVARIANT=1 python -m pytest tests/engine/test_mooncake_turn_consistency_qwen3.py -v --run-level advanced_model
pre-commit run --from-ref 7fa9bbf24 --to-ref HEAD
```

### Historical performance

Normal kernels, HTTP streaming, OMP=1, prefill budget 2,048, 32 text tokens, and a 48-token greedy audio cap. Thinker GPU KV was deliberately capped at **1.5 GiB** (about 16K token slots). Mooncake-enabled modes used an **8 GiB same-node TCP Store**.

**Mixed workload: frequent reuse alongside GPU eviction.** We used seven distinct documents, each with a 4,096-token document prefix and a fixed question. Call the frequently requested document **H**, and the other documents **D1–D6**. Every mode first ran warmup requests, submitted all seven prompts, and requested H once more. This populated Mooncake in the external-cache modes and made H recently used in the local-cache modes.

Each timed round sent these **12 requests sequentially**, waiting for one request to finish before sending the next:

```text
H, D1, H, D2, H, D3, H, D4, H, D5, H, D6
```

We repeated this sequence three times: **36 timed requests per mode, comprising 18 H requests and 18 D requests**. H is accessed every other request and stays in GPU cache where local caching is enabled. Each D document is revisited only after the other five D documents; their combined prefixes exceed GPU capacity, so their prefixes have been evicted by the time they are requested again. Mooncake has enough capacity to retain all seven.

We started a separate server for each mode and kept it running for all three rounds. Thus these are three rounds within **one deployment per mode**, not three independent server deployments. Warmup, initial population, the extra H request, and metrics/source probes are excluded from the reported timing.

The local CPU capture pool is 192 MiB in local-only and 128 MiB in combined mode; the connector HS staging limit is 256 MiB and the native transfer buffer is 1 GiB. These are separate allocations/limits, not peak-memory measurements.

| Mode | Mean TTFT (ms) | Mean E2E (ms) | Requests/s |
| --- | ---: | ---: | ---: |
| Local-only, new code | 113.093 | 641.472 | 1.5583 |
| Mooncake-only | 157.658 | 678.671 | 1.4729 |
| Combined | **97.219** | **620.109** | **1.6119** |

The table above averages **all 36 requests** in each mode. Separating the two request classes explains the result:

| Mode (this PR's code) | H requests: reuse source and mean TTFT | D1–D6 requests: reuse source and mean TTFT |
| --- | --- | --- |
| Local-only | GPU prefix hits: **29.689 ms** | GPU prefix misses; recompute: **196.498 ms** |
| Mooncake-only | Mooncake prefix hits: **157.785 ms** | Mooncake prefix hits: **157.531 ms** |
| Combined | GPU prefix hits: **29.761 ms** | GPU prefix misses; restore from Mooncake: **164.677 ms** |

Because half the requests are H and half are D, the combined overall mean is `(29.761 + 164.677) / 2 = 97.219 ms`.

- **Compared with local-only:** combined reduces overall mean TTFT from **113.093 to 97.219 ms (14.04%)**. It preserves the fast GPU-hit path for H while retrieving the evicted D prefixes instead of recomputing them.
- **Compared with Mooncake-only:** combined reduces overall mean TTFT from **157.658 to 97.219 ms (38.34%)**. H requests use GPU-resident prefixes and bypass Mooncake. D requests are actually slower in combined mode (**164.677 vs 157.531 ms**); the frequent local hits make the overall average lower.

The **29.689 vs 29.761 ms** comparison concerns only H requests: local-only versus combined, both using GPU-resident prefixes. It is approximately **0.07 ms (+0.24%)** higher in combined mode. These are request-to-first-text-token times, including the remaining computation, rather than cache-lookup times.

Cache counters confirm the intended paths. **Each combined round has six H requests served locally and six D requests restored from Mooncake. Every hit reuses 4,112 tokens**, totaling 24,672 local and 24,672 external tokens per round. The 4,096-token document plus the question and request formatting produces 4,117–4,118 input tokens; with 16-token cache blocks, 4,112 tokens are reusable and the remaining 5–6 tokens still run through the model.

**No new blocks were saved to Mooncake during these timed requests:** the prompts/questions were identical to those submitted before timing, so their reusable complete blocks were already stored. Initial population did perform writes. This experiment measures reuse of an already populated cache; changed-question requests can require new block saves and have the partial-hit overhead reported below.

**Local-only performance before and after this PR.** We compared the code before this PR (`7fa9bbf24`) with this PR's code, using local GPU prefix caching and no Mooncake in both versions. The model, GPU KV capacity, prompts, and generation budgets were matched.

| Workload | Timed requests per version | Before PR: mean TTFT | After PR: mean TTFT | Change |
| --- | --- | ---: | ---: | ---: |
| Serial mixed trace | 36: 18 GPU cache hits + 18 misses | 113.024 ms | 113.093 ms | +0.061% |
| Two requests in flight, GPU cache misses after eviction | 30: five rounds of six requests, all misses | 306.996 ms | 306.919 ms | -0.025% |

The serial mean includes both hits and misses; it is not full-hit latency. Considering only its 18 resident-hit requests, mean TTFT was **29.671 → 29.689 ms (+0.062%)**. The concurrency-two test checks the recomputation path when local caching cannot reuse a prefix.

An initial concurrency-two comparison showed the new code **1.80% slower in mean TTFT** and **6.35% slower in median TTFT**. We repeated that workload with five rounds and reversed the code-version execution order: new code first, old code second. The repeat above showed **-0.025% in the mean** and **+0.164% in the median**, so the initial slowdown did not repeat. The follow-up measurements show no repeatable material slowdown in local-only mode on these workloads. Coverage is limited to this node and the tested workloads.

**Additional check: all GPU misses with a changing question suffix.** This experiment tested reuse of a document prefix after changing its prompt suffix. It cycled through six documents in the order `D1, D2, D3, D4, D5, D6`, with no H requests between them. Each document had a 4,096-token prefix, and the working set exceeded the approximately 16K-token GPU KV capacity. Every timed request missed GPU prefix cache. Local-only recomputed the prompt; combined mode restored the document prefix from Mooncake.

The harness changed the round number in the question suffix from the initial population request to each timed round (`Question 0` → `Question 1`, `2`, `3`); the rest of the question text stayed the same. This differs from the mixed workload above:

| Property of a combined-mode request that misses GPU cache | Mixed workload: D requests | This all-miss workload |
| --- | --- | --- |
| Question suffix | Identical to the populated prompt | Round number changes |
| Tokens restored from Mooncake | 4,112 | 4,096 |
| Prompt tokens still computed | 5–6 | 21–22 |
| Newly computed complete blocks saved | None | One per request |
| Request sequence | Alternates with a resident H request | Consecutive GPU misses |

The mixed workload tests the benefit of using both tiers in one trace; this additional check tests external document-prefix reuse after a suffix change. It compares **before-PR local-only** with **after-PR combined caching**. Each deployment pair measured 18 serial requests per mode (three rounds of six). We ran the modes in both orders to check whether the result depended on which ran first:

| Pair and execution order | Local-only: median TTFT | Combined: median TTFT | Reduction |
| --- | ---: | ---: | ---: |
| A: local-only first, combined second | 196.314 ms | 181.356 ms | 7.62% |
| B: combined first, local-only second | 196.529 ms | 181.690 ms | 7.55% |

The **7.55–7.62%** range describes these two observed reductions; it is not a confidence interval.

The combined latency here is higher than the mixed workload's D-request latency. This is not just a mean/median distinction: comparing **medians**, mixed D requests take **164.503 ms**, versus **181.356 ms** in pair A and **181.690 ms** in pair B. The changed suffix requires additional prefill and a new-block save; the access pattern and server deployments also differ. These experiments do not isolate how much each factor contributes to the approximately 17 ms gap. Their absolute times should be interpreted within their respective workloads.

Limits: partial local hits add **about 9 ms (21.5–22.4%)**, with the critical-path cause not isolated. Exploratory 1K overflow requests were slower (+13% serial median TTFT, different OMP/audio settings). Combined mixed p95 is **3.27% higher** than Mooncake-only. All **576 controlled requests** succeeded with equal output lengths; normal-kernel text can differ, so timing runs do not establish exact output equivalence or universal nonregression.

</details>


</details>

AI assistance: Codex assisted with implementation, tests, documentation, experiment execution/analysis, and this PR description.
