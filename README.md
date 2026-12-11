# PR10491 vLLM 0.35.0 validation evidence

Raw records behind the vLLM 0.35.0 results in
[vllm-project/vllm-omni#10491](https://github.com/vllm-project/vllm-omni/pull/10491).
The vLLM 0.35.0 runs measured vLLM-Omni `d9dfb7a0bc3bf33585b951181d4e40845726c588`;
the later PR commits change one code comment and fix a mypy error in a test.

Environment: vLLM 0.35.0 (`4cc0dd4cb`), PyTorch 2.14.0+cu132, cuDNN 9.25.1,
Mooncake 0.3.14; Qwen/Qwen3-Omni-30B-A3B-Instruct at
`26291f793822fb6be9555850f06dfe95f2d7e695`; 2× H200 NVL (driver 620.70.06), and
2× A100 80GB PCIe for the A100 acceptance run. Each run's `environment.log`
records its GPUs, packages and commit; each deployment's `deploy.yaml`,
`store.json` and `manifest.json` record its configuration.

Directory names use `off` = No cache, `local` = Local-only,
`mooncake` = Mooncake-only and `two_level` = Combined.

| PR result | Files |
| --- | --- |
| Throughput, E2E latency and TTFT tables | [`concurrency/summary.txt`](vllm-0.35.0/concurrency-37444605/concurrency/summary.txt), computed by `summarize.py` from the per-request records in `<prefix>-<mode>/c{1,16,32}/round-N.json` |
| Accuracy table | [`concurrency/accuracy.txt`](vllm-0.35.0/concurrency-37444605/concurrency/accuracy.txt). Every answer's text, expected number and audio SHA-256 is in `<prefix>-<mode>/accuracy-c{16,32}/results.json`, next to the returned audio (`NNN.wav`, 2,304 files); the questions are in `accuracy.jsonl` and the transcripts in `asr/transcripts.json`. |
| Restore declines | `raw_stage0_deltas["joint_load.rejected.time_seconds_count"]` in `c*/round-N.json` (timed rounds) and `accuracy-c*/results.json` (accuracy phase) |
| First vLLM 0.35.0 run | [`vllm-0.35.0/concurrency-37412591`](vllm-0.35.0/concurrency-37412591): its summary and accuracy tables |
| Transfer-polling A/B | [`vllm-0.35.0/polling-ab-37508279`](vllm-0.35.0/polling-ab-37508279): `poll/` and `nopoll/` arms, the experiment-only [`omni-polling-ab.patch`](vllm-0.35.0/polling-ab-37508279/omni-polling-ab.patch) applied on `d9dfb7a0b`, and each cell's `server.log` with its `PR10491-ADMIT` admission lines |
| vLLM 0.34.0 comparison | [`vllm-0.34.0/concurrency-37234831`](vllm-0.34.0/concurrency-37234831), at `2b24e7c2545f663d7b07b80b10b4ff4d30443ba6` with the same harness and workload |
| CPU tests and ruff | [`tests/cpu-37410783.log`](tests/cpu-37410783.log) |
| GPU acceptance tests | [`tests/acceptance-h200-37412590`](tests/acceptance-h200-37412590) and [`tests/acceptance-a100-37412592`](tests/acceptance-a100-37412592): `pytest.log`, `junit.xml` and `exit-code.txt` for each suite |

Only these files were published. The matrix runs' server and Store logs, metric
snapshots and the tensors the acceptance tests compare stay on the cluster. Account-specific
strings were replaced: the username in paths (`user`), the allocation
(`account`), the cluster name, node names (`gpu-node-N`), private addresses
(`10.0.0.N`) and GPU UUIDs. The WAVs are unchanged, so the SHA-256 values in
`results.json` match them. [`SHA256SUMS`](SHA256SUMS) covers every file.
