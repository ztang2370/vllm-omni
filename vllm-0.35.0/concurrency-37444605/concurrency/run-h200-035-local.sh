#!/usr/bin/env bash
#SBATCH --job-name=pr10491-conc035L
#SBATCH --partition=ah200
#SBATCH --account=account
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:h200:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=02:45:00
#SBATCH --output=/scratch/user/pr10491-retest-20261203/v035-20261209/conc-slurm-%j.log
# Concurrent E2E latency and accuracy for PR 10491 at d9dfb7a0b (main's vLLM 0.35.0
# rebase merged) on the 0.35 runtime. Harness, matrix and client settings are the
# 0.34 run's (concurrency-20261209). Every phase keeps its raw output.
#
# Rerun of job 37412591 with the matrix on node-local disk. That job wrote the
# matrix to /scratch (NFS, hard mount). During NFS stalls each synchronous
# accuracy WAV write blocked the client's event loop for about 11 s (once for
# about 8 min), so finished responses were read late, idle keep-alive connections
# expired, and requests sent on them failed with ServerDisconnectedError. Each
# deployment's output is copied to scratch after it stops, outside any measurement.
set -euo pipefail
umask 077
base=/scratch/user/pr10491-retest-20261203
run="$base/v035-20261209"
harness_dir="$base/concurrency-20261209/harness"
out="$run/conc-jobs/$SLURM_JOB_ID"
mkdir -p "$out"
local_dir=$(mktemp -d "/tmp/pr10491-conc035-$SLURM_JOB_ID.XXXXXX")
# The acceptance job may share this node: signal only this job's processes.
job_pids() {
    local pid
    for pid in $(pgrep -u "$USER" -f "$1" 2>/dev/null); do
        if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "SLURM_JOB_ID=$SLURM_JOB_ID"; then
            echo "$pid"
        fi
    done
}
cleanup_servers() {
    # The harness stops its own process groups; this only clears leftovers
    # (including a private MPS daemon) before the next deployment.
    local pid
    for pid in $(job_pids "vllm_omni.entrypoints.cli.main serve"); do
        kill -INT "$pid" 2>/dev/null || true
    done
    sleep 5
    for pid in $(job_pids "vllm_omni.entrypoints.cli.main serve") $(job_pids mooncake_master) \
            $(job_pids nvidia-cuda-mps-control) $(job_pids nvidia-cuda-mps-server); do
        kill -KILL "$pid" 2>/dev/null || true
    done
    # Only this job's GPUs are visible inside the allocation.
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        kill -KILL "$pid" 2>/dev/null || true
    done
}
matrix="$local_dir/concurrency"
published="$out/concurrency"
publish() {
    # Copy finished output from local disk to scratch; never during a measurement.
    mkdir -p "$published"
    if [[ -d "$matrix" ]]; then
        cp -a "$matrix/." "$published/" || echo "$(date -Is) Copy to $published failed" >&2
    fi
}
trap 'cleanup_servers; publish; rm -rf -- "$local_dir"' EXIT
export SLURM_TMPDIR="$local_dir"
export PR10491_VENV="$local_dir/venv"
source "$base/env.sh"
unset MC_STORE_MEMCPY VLLM_KV_CACHE_LAYOUT VLLM_BATCH_INVARIANT PR10491_SHUTDOWN_HOOK_PATH
export PYTHONNOUSERSITE=1
# The cluster refuses `nvidia-cuda-mps-control -d` (job 37234125), and the profile's
# private-daemon failure is fatal. An unreachable operator pipe takes
# vllm-omni's CudaMPSUnavailableError fallback instead: stages run without MPS.
export CUDA_MPS_PIPE_DIRECTORY="$local_dir/unreachable-operator-mps"
model_revision=26291f793822fb6be9555850f06dfe95f2d7e695
revision=d9dfb7a0bc3bf33585b951181d4e40845726c588
{
    date -Is
    hostname
    echo "job=$SLURM_JOB_ID account=$SLURM_JOB_ACCOUNT gpu=$CUDA_VISIBLE_DEVICES revision=$revision"
    echo "CUDA_MPS_PIPE_DIRECTORY=$CUDA_MPS_PIPE_DIRECTORY (unreachable on purpose: cuda_mps falls back to no MPS)"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pci.bus_id --format=csv
    df -h "$local_dir"
    /usr/bin/python3 "$base/cuda-driver-check.py" 2
} > "$out/environment.log" 2>&1
tar -xf "$base/runtime-035.tar" -C "$local_dir"
# Main's CUDA images load cuDNN 9.25.1 from a private directory (Dockerfile.ci).
cudnn_lib="$PR10491_VENV/cudnn-private/nvidia/cudnn/lib"
export LD_PRELOAD="$cudnn_lib/libcudnn.so.9${LD_PRELOAD:+ $LD_PRELOAD}"
export LD_LIBRARY_PATH="$cudnn_lib:$LD_LIBRARY_PATH"
python -c 'import torch; from importlib.metadata import version; import vllm; print(torch.__version__, vllm.__version__, version("mooncake-transfer-engine-cuda13"), "cudnn", torch.backends.cudnn.version()); assert vllm.__version__ == "0.35.0"; assert torch.backends.cudnn.version() == 92501; assert torch.cuda.device_count()==2; assert all(torch.ones(4,device=f"cuda:{i}").sum().item()==4 for i in range(2))' >> "$out/environment.log"

# Serve exactly the reviewed commit, with a generated version naming it.
runtime_source="$local_dir/omni-${revision:0:9}"
mkdir "$runtime_source"
git -C "$base/review-src" archive "$revision" | tar -xf - -C "$runtime_source"
cat > "$runtime_source/vllm_omni/_version.py" <<PY
# Generated for an archived source tree without .git.
__version__ = version = '0.35.0.dev0+g${revision:0:9}'
__version_tuple__ = version_tuple = (0, 35, 0, 'dev0', 'g${revision:0:9}')
__commit_id__ = commit_id = 'g${revision:0:9}'
PY
cd "$runtime_source"
export PYTHONPATH="$runtime_source"
{
    echo "vllm_omni_commit=$revision"
    python - "$runtime_source" "$revision" <<'PY'
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path
import sys

package = Path(find_spec("vllm_omni").origin).resolve().parent
assert package == Path(sys.argv[1]).resolve() / "vllm_omni", package
version = run_path(str(package / "_version.py"))["__version__"]
assert sys.argv[2][:8] in version, version
print(f"vllm_omni_source={package} version={version}")
PY
    for module in vllm_omni/core/prefix_cache/manager.py vllm_omni/distributed/kv_transfer/mooncake/connector.py \
            vllm_omni/deploy/qwen3_omni_moe.yaml; do
        blob=$(git hash-object "$module")
        test "$blob" = "$(git -C "$base/review-src" rev-parse "$revision:$module")"
        echo "$module $blob"
    done
} >> "$out/environment.log"

mkdir -p "$matrix"
cp "$harness_dir"/{benchmark.py,client.py,launch.py,summarize.py,accuracy.py} "$matrix/"
cp "$run/run-h200-035-local.sh" "$matrix/run-h200-035-local.sh"
sha256sum "$matrix"/*.py "$matrix/run-h200-035-local.sh" > "$matrix/driver-sha256.txt"
cp "$out/environment.log" "$matrix/environment.log"
publish

harness() {
    local name=$1
    shift
    export VLLM_RPC_BASE_PATH="$local_dir/rpc-$name"
    mkdir -p "$VLLM_RPC_BASE_PATH"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$matrix/$name.gpu-before.csv"
    local status=0
    timeout -s INT -k 3m 45m python -u "$matrix/launch.py" --harness "$matrix/benchmark.py" \
        --source "$runtime_source" --source-revision "$revision" \
        --model "$MOONCAKE_TEST_MODEL" --model-revision "$model_revision" \
        --deploy-config "$runtime_source/vllm_omni/deploy/qwen3_omni_moe.yaml" \
        --workloads mixed --output-dir "$matrix/$name" --block-size 16 --startup-timeout 1200 \
        "$@" > "$matrix/$name.log" 2>&1 || status=$?
    cleanup_servers
    publish
    return "$status"
}

run_case() {
    local length=$1 mode=$2 scale=$(( $1 / 4096 ))
    local name="$((length / 1024))K-$mode"
    local levels=(1 16 32)
    if (( length == 8192 )); then levels=(1 32 16); fi
    echo "$(date -Is) Starting $name, timing concurrency ${levels[*]}, accuracy 16 32"
    harness "$name" --mode "$mode" --prefix-tokens "$length" --num-gpu-blocks "$((1024 * scale))" \
        --hot-documents 1 --overflow-documents 6 --rounds 3 --concurrency "${levels[@]}" \
        --requests-per-round 96 --output-tokens 32 --audio-output-tokens 48 \
        --store-size "$((8 * scale))GB" --transfer-buffer-size "${scale}GB" \
        --max-hs-bytes "$((268435456 * scale))" --accuracy-concurrency 16 32 --accuracy-text-tokens 24
}

case_failed=0
for prefix in 4096 8192 16384; do
    case "$prefix" in
        4096) modes=(off two_level local mooncake) ;;
        8192) modes=(local off two_level mooncake) ;;
        16384) modes=(mooncake two_level local off) ;;
    esac
    for mode in "${modes[@]}"; do
        if ! run_case "$prefix" "$mode"; then
            echo "$(date -Is) Deployment $prefix/$mode reported an error; retaining raw output and continuing." >&2
            case_failed=1
        fi
    done
done

echo "$(date -Is) Transcribing accuracy audio with the uncached deployment"
if ! harness asr --mode off --prefix-tokens 4096 --num-gpu-blocks 1024 --accuracy-concurrency \
        --transcribe-root "$matrix"; then
    echo "$(date -Is) Transcription reported an error." >&2
    case_failed=1
fi
python "$matrix/summarize.py" "$matrix" --json "$matrix/summary.json" --strict > "$matrix/summary.txt" 2>&1 \
    || case_failed=1
python "$matrix/accuracy.py" "$matrix" --transcripts "$matrix/asr/transcripts.json" \
    --json "$matrix/accuracy.json" > "$matrix/accuracy.txt" 2>&1 || case_failed=1
publish

echo "$(date -Is) Done: matrix_failed=$case_failed"
exit "$case_failed"
