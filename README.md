# PR10491 vLLM 0.35.0 validation evidence

Raw records behind the vLLM 0.35.0 results in
[vllm-project/vllm-omni#10491](https://github.com/vllm-project/vllm-omni/pull/10491).
The vLLM 0.35.0 benchmark runs measured vLLM-Omni
`d9dfb7a0bc3bf33585b951181d4e40845726c588`. The later PR commits change
comments, test names and docs, fix a mypy error in one test, remove a test-only
connector method and reject duplex sessions with local prefix caching at
startup. The CPU tests, pre-commit hooks and GPU acceptance tests were rerun at
`75ac33e062138e5e66431b0afa7228e32ad0b878`, where the batch-invariant exactness
run and the Code2Wav batch-size check also ran.

Environment: vLLM 0.35.0 (`4cc0dd4cb`), PyTorch 2.14.0+cu132, cuDNN 9.25.1,
Mooncake 0.3.14; Qwen/Qwen3-Omni-30B-A3B-Instruct at
`26291f793822fb6be9555850f06dfe95f2d7e695`; 2× H200 NVL (driver 620.70.06), and
2× A100 80GB PCIe for the A100 acceptance runs. Each run's `environment.log`
records its GPUs, packages and commit; each deployment's `deploy.yaml`,
`store.json` and `manifest.json` record its configuration.

Directory names use `off` = No cache, `local` = Local-only,
`mooncake` = Mooncake-only and `two_level` = Combined.

| PR result | Files |
| --- | --- |
| Throughput, E2E latency and TTFT tables | [`concurrency/summary.txt`](vllm-0.35.0/concurrency-37444605/concurrency/summary.txt), computed by `summarize.py` from the per-request records in `<prefix>-<mode>/c{1,16,32}/round-N.json` |
| Accuracy table | [`concurrency/accuracy.txt`](vllm-0.35.0/concurrency-37444605/concurrency/accuracy.txt). Every answer's text, expected number and `audio_sha256` is in `<prefix>-<mode>/accuracy-c{16,32}/results.json`, next to the returned audio (`NNN.wav`, 2,304 files); the questions are in `accuracy.jsonl` and the transcripts in `asr/transcripts.json`. |
| Restore declines | `raw_stage0_deltas["joint_load.rejected.time_seconds_count"]` in `c*/round-N.json` (timed rounds) and `accuracy-c*/results.json` (accuracy phase) |
| Per-stage and handoff timing | [`analysis/stage-timing.txt`](vllm-0.35.0/concurrency-37444605/analysis/stage-timing.txt), computed by [`stage_timing.py`](vllm-0.35.0/concurrency-37444605/analysis/stage_timing.py) from each deployment's `omni-timing.log` (the server log's `[OmniTiming]` lines: each request's pipeline total and per-stage times) and the per-stage Prometheus histograms in `c*/round-N-{before,after}.txt.gz` (queue, prefill and decode time per stage, inter-stage transfer time, audio underrun and continuity). Each round's lines match its snapshots' request count and latency sum. |
| Exactness under concurrency | [`vllm-0.35.0/batch-invariant-37700236`](vllm-0.35.0/batch-invariant-37700236), at `75ac33e06` with `VLLM_BATCH_INVARIANT=1`: the 16K workload on five deployments (`16K-off`, `16K-two_level`, `16K-local`, `16K-mooncake`, then `16K-off-repeat`). [`concurrency/exactness.txt`](vllm-0.35.0/batch-invariant-37700236/concurrency/exactness.txt) compares every request with `16K-off` (`compare_exact.py`); each request's text and `audio_sha256` are in `c*/round-N.json` and `accuracy-c*/results.json`. WAVs: every `16K-off` answer and the 83 cached answers whose audio differs from it; every other cached answer has the same `audio_sha256` as its `16K-off` answer. [`analysis/`](vllm-0.35.0/batch-invariant-37700236/analysis) locates each difference (`audio-diff.txt`), compares when chunks reached the client (`chunk-timing.txt`) and quotes each server log's last Code2Wav decoder counts (`code2wav-paths.txt`: no windowed fallback) |
| Code2Wav batch-size check | [`vllm-0.35.0/code2wav-batch-37716374`](vllm-0.35.0/code2wav-batch-37716374): on one H200 with `VLLM_BATCH_INVARIANT=1`, `codec_batch_check.py` decodes the same codes for 8 requests through Code2Wav's incremental graphs with 1 to 8 requests per call; [`codec-batch.log`](vllm-0.35.0/code2wav-batch-37716374/codec-batch.log) summarizes `codec-batch.json` |
| First vLLM 0.35.0 run | [`vllm-0.35.0/concurrency-37412591`](vllm-0.35.0/concurrency-37412591): its summary and accuracy tables, and the 16K Local-only answers in `concurrency/16K-local/accuracy-c{16,32}/results.json` with their audio (154 WAVs; the 38 requests that failed in the client have none) |
| Transfer-polling A/B | [`vllm-0.35.0/polling-ab-37508279`](vllm-0.35.0/polling-ab-37508279): `poll/` and `nopoll/` arms with each cell's accuracy answers and audio (1,152 WAVs), the experiment-only [`omni-polling-ab.patch`](vllm-0.35.0/polling-ab-37508279/omni-polling-ab.patch) applied on `d9dfb7a0b`, and each cell's `server.log` with its `PR10491-ADMIT` admission lines |
| vLLM 0.34.0 comparison | [`vllm-0.34.0/concurrency-37234831`](vllm-0.34.0/concurrency-37234831), at `2b24e7c2545f663d7b07b80b10b4ff4d30443ba6` with the same harness and workload, including its accuracy answers and audio (2,303 WAVs: one 16K Combined request at concurrency 16 failed in the client with "Server disconnected" and has none) |
| CPU tests and ruff | [`tests/cpu-37602216.log`](tests/cpu-37602216.log) at `75ac33e06`; [`tests/cpu-37410783.log`](tests/cpu-37410783.log) at `d9dfb7a0b` |
| Pre-commit hooks | [`tests/pre-commit-75ac33e06.log`](tests/pre-commit-75ac33e06.log): every applicable hook, including the manual-stage mypy 3.11 to 3.13 |
| GPU acceptance tests | [`tests/acceptance-h200-37602217`](tests/acceptance-h200-37602217) at `75ac33e06`; [`tests/acceptance-h200-37412590`](tests/acceptance-h200-37412590) and [`tests/acceptance-a100-37412592`](tests/acceptance-a100-37412592) at `d9dfb7a0b`: `pytest.log`, `junit.xml` and `exit-code.txt` for each suite |
| Failures before the bundled fixes | [`tests/before-fixes`](tests/before-fixes), all with `VLLM_BATCH_INVARIANT=1`; at each failing commit, the code the fix changes was still main's. Code2Wav cuDNN (`556fb2653`): at `2b24e7c25` on vLLM 0.34.0, both turn tests failed when Code2Wav started ([`acceptance-h200-37234831`](tests/before-fixes/acceptance-h200-37234831)) and passed at the same commit with only `codec_cudnn_benchmark: false` ([`bisect-h200-37250534/turn-head-cudnn-off`](tests/before-fixes/bisect-h200-37250534/turn-head-cudnn-off)). Duplex block size (`4f41a9763`): the duplex test failed at `2b24e7c25` and at the main merge before it (`bisect-h200-37250534/duplex-head`, `duplex-merge`) and passed with only the Thinker's `block_size: 16` added ([`duplex-b16-h200-37252817`](tests/before-fixes/duplex-b16-h200-37252817)). Thinker-only config (`d9dfb7a0b`): at `9de9e1ad5` on vLLM 0.35.0 (A100), the turn and duplex tests failed at startup ([`acceptance-a100-37396383`](tests/before-fixes/acceptance-a100-37396383)); they pass at `d9dfb7a0b` and `75ac33e06`. `duplex-main` (main at the time, on vLLM 0.34.0) stopped at Thinker startup with an unrelated `AttributeError`, and `duplex-pushed` ran an older PR head. |

Each job served a `git archive` export of its commit. An export is not a
repository, so the `diff` field in `manifest.json` holds a failed `git diff`,
not a clean-tree record. Instead, each matrix run's `environment.log` lists the
blob hashes of `manager.py`, `connector.py` and `qwen3_omni_moe.yaml`, which
match those files at the run's commit. The A/B log lists the patched
connector's blob, which equals `d9dfb7a0b`'s connector with the patch applied.

Only these files were published. The tensors the acceptance tests compare, the
matrix runs' Store logs, and their full server logs and metric snapshots stay
on the cluster. For the vLLM 0.35.0 matrix run, `omni-timing.log` keeps each
server log's `[OmniTiming]` lines and the `round-N-{before,after}.txt.gz` copies
keep the metric families `stage_timing.py` reads; `code2wav-paths.txt` quotes
one line from each exactness-run server log. Account-specific
strings were replaced: the username in paths (`user`), the allocation
(`account`), the cluster name, node names (`gpu-node-N`), private addresses
(`10.0.0.N`) and GPU UUIDs. The WAVs are unchanged. Each record's
`audio_sha256` is the SHA-256 of its WAV's PCM data chunk, not of the whole
file. [`SHA256SUMS`](SHA256SUMS) covers every file.
