#!/usr/bin/env bash
set -euo pipefail
: "${SOURCE:?Set SOURCE to the measured vLLM-Omni checkout}"
: "${MODEL_DIR:?Set MODEL_DIR to the pinned Qwen3-Omni checkpoint}"
: "${RESULT_ROOT:?Set RESULT_ROOT to a new output directory}"
evidence_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir=$(cd -- "$SOURCE" && pwd)
mkdir -p -- "$RESULT_ROOT"
result_dir=$(cd -- "$RESULT_ROOT" && pwd)
export OMP_NUM_THREADS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_TARGET_DEVICE=cuda PYTHONNOUSERSITE=1
unset VLLM_BATCH_INVARIANT VLLM_KV_CACHE_LAYOUT MC_STORE_MEMCPY
unset COVERAGE_PROCESS_START COVERAGE_PROCESS_CONFIG MOONCAKE_ACCEPTANCE_REUSE_ROOT
unset VLLM_OMNI_MOONCAKE_TEST_AUDIT_DIR PR10491_SHUTDOWN_HOOK_PATH
export PYTHONPATH="$source_dir"
cat > "$result_dir/BLNHC.yaml" <<YAML
base_config: $source_dir/vllm_omni/deploy/qwen3_omni_moe_mrv2.yaml
stages:
  - stage_id: 0
    env:
      VLLM_KV_CACHE_LAYOUT: BLNHC
YAML
for prefix in 8192 16384 4096; do
  scale=$((prefix / 4096))
  modes=(local two_level mooncake)
  if [[ $prefix == 16384 ]]; then modes=(mooncake two_level local); fi
  if [[ $prefix == 4096 ]]; then modes=(two_level local mooncake); fi
  for mode in "${modes[@]}"; do
    export VLLM_RPC_BASE_PATH
    VLLM_RPC_BASE_PATH=$(mktemp -d /tmp/pr10491-reproduce-rpc-XXXXXX)
    uv run --no-sync --project "$source_dir" python "$evidence_dir/benchmark.py" \
      --source "$source_dir" --model "$MODEL_DIR" \
      --model-revision 26291f793822fb6be9555850f06dfe95f2d7e695 \
      --deploy-config "$result_dir/BLNHC.yaml" --mode "$mode" \
      --output-dir "$result_dir/$((prefix / 1024))K-$mode" \
      --num-gpu-blocks "$((1024 * scale))" --block-size 16 --prefix-tokens "$prefix" \
      --hot-documents 1 --overflow-documents 6 --rounds 3 --concurrency 1 \
      --output-tokens 32 --audio-output-tokens 48 --store-size "$((8 * scale))GB" \
      --transfer-buffer-size "${scale}GB" --max-hs-bytes "$((268435456 * scale))" \
      --workloads mixed --startup-timeout 1200
  done
done
