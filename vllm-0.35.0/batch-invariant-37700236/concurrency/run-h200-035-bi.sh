#!/usr/bin/env bash
#SBATCH --job-name=pr10491-bi035
#SBATCH --partition=ah200
#SBATCH --account=account
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:h200:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=04:30:00
#SBATCH --output=/scratch/user/pr10491-retest-20261203/v035-20261209/bi-slurm-%j.log
# Exactness under concurrency with batch-invariant kernels for PR 10491 at 75ac33e06
# on the 0.35 runtime. Same harness, trace and client settings as concurrency job
# 37444605, with --batch-invariant, 16K prefixes only, and a second uncached
# deployment as a determinism control. Each cached mode's outputs are compared with
# the uncached deployment's, request by request (compare_exact.py).
set -euo pipefail
umask 077
base=/scratch/user/pr10491-retest-20261203
run="$base/v035-20261209"
harness_dir="$base/concurrency-20261209/harness"
out="$run/bi-jobs/$SLURM_JOB_ID"
mkdir -p "$out"
local_dir=$(mktemp -d "/tmp/pr10491-bi035-$SLURM_JOB_ID.XXXXXX")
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
revision=75ac33e062138e5e66431b0afa7228e32ad0b878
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
cp "$run/run-h200-035-bi.sh" "$run/compare_exact.py" "$matrix/"
sha256sum "$matrix"/*.py "$matrix/run-h200-035-bi.sh" > "$matrix/driver-sha256.txt"
cp "$out/environment.log" "$matrix/environment.log"
publish

harness() {
    local name=$1
    shift
    export VLLM_RPC_BASE_PATH="$local_dir/rpc-$name"
    mkdir -p "$VLLM_RPC_BASE_PATH"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$matrix/$name.gpu-before.csv"
    local status=0
    timeout -s INT -k 3m 100m python -u "$matrix/launch.py" --harness "$matrix/benchmark.py" \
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
    local length=$1 mode=$2 name=$3 scale=$(( $1 / 4096 ))
    echo "$(date -Is) Starting $name, batch-invariant, timing concurrency 1 16 32, accuracy 16 32"
    harness "$name" --mode "$mode" --prefix-tokens "$length" --num-gpu-blocks "$((1024 * scale))" \
        --hot-documents 1 --overflow-documents 6 --rounds 3 --concurrency 1 16 32 \
        --requests-per-round 96 --output-tokens 32 --audio-output-tokens 48 \
        --store-size "$((8 * scale))GB" --transfer-buffer-size "${scale}GB" \
        --max-hs-bytes "$((268435456 * scale))" --accuracy-concurrency 16 32 --accuracy-text-tokens 24 \
        --batch-invariant
}

case_failed=0
for mode in off two_level local mooncake off-repeat; do
    if ! run_case 16384 "${mode%-repeat}" "16K-$mode"; then
        echo "$(date -Is) Deployment 16K-$mode reported an error; retaining raw output and continuing." >&2
        case_failed=1
    fi
done

python "$matrix/compare_exact.py" "$matrix" --prefix 16K --require-batch-invariant \
    --json "$matrix/exactness.json" > "$matrix/exactness.txt" 2>&1 || case_failed=1
publish

echo "$(date -Is) Done: matrix_failed=$case_failed"
exit "$case_failed"
