#!/usr/bin/env bash
#SBATCH --job-name=pr10491-acc035e
#SBATCH --partition=ah200
#SBATCH --account=account
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:h200:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/user/pr10491-retest-20261203/v035-20261209/slurm-%j.log
# PR 10491 head 9de9e1ad5 (main's vLLM 0.35.0 rebase merged) on the 0.35 runtime,
# with main's unmodified profiles:
# 1. Code2Wav cuDNN GPU tests, including the batch-invariant case;
# 2. the opt-in native Store HS tests against a local master;
# 3. the turn acceptance tests (qwen3_omni_moe.yaml, codec_cudnn_benchmark: true);
# 4. the duplex acceptance test (qwen3_omni_duplex.yaml, block_size: null).
set -euo pipefail
umask 077
base=/scratch/user/pr10491-retest-20261203
run="$base/v035-20261209"
out="$run/jobs/$SLURM_JOB_ID"
mkdir -p "$out"
# Early-signal copies on non-H200 GPUs. The reviewer asked for the H200 run, so
# these neither write its marker nor cancel it: the first early copy to pass
# cancels only the other early copy (same job name), and a later one exits.
marker="$run/acceptance-early-9de9e1ad5.passed"
if [[ -e $marker ]]; then
    echo "another copy already passed" | tee "$out/skipped.txt"
    exit 0
fi
turn_limit=${TURN_LIMIT:-25m}
duplex_limit=${DUPLEX_LIMIT:-12m}
local_dir=$(mktemp -d "/tmp/pr10491-acc035-$SLURM_JOB_ID.XXXXXX")
master=""
# Shared nodes may run the user's other jobs: signal only this job's processes.
job_pids() {
    local pid
    for pid in $(pgrep -u "$USER" -f "$1" 2>/dev/null); do
        if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "SLURM_JOB_ID=$SLURM_JOB_ID"; then
            echo "$pid"
        fi
    done
}
cleanup_servers() {
    local pid
    for pid in $(job_pids "vllm_omni.entrypoints.cli.main serve"); do
        kill -INT "$pid" 2>/dev/null || true
    done
    sleep 5
    for pid in $(job_pids "vllm_omni.entrypoints.cli.main serve") $(job_pids mooncake_master); do
        kill -KILL "$pid" 2>/dev/null || true
    done
    # Only this job's GPUs are visible inside the allocation.
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        kill -KILL "$pid" 2>/dev/null || true
    done
}
trap 'cleanup_servers; rm -rf -- "$local_dir"' EXIT
export SLURM_TMPDIR="$local_dir"
export PR10491_VENV="$local_dir/venv"
source "$base/env.sh"
unset MC_STORE_MEMCPY VLLM_KV_CACHE_LAYOUT VLLM_BATCH_INVARIANT PR10491_SHUTDOWN_HOOK_PATH
export PYTHONNOUSERSITE=1
# The cluster refuses `nvidia-cuda-mps-control -d`; an unreachable operator pipe takes
# vllm-omni's CudaMPSUnavailableError fallback, so stages run without MPS.
export CUDA_MPS_PIPE_DIRECTORY="$local_dir/unreachable-operator-mps"
head=9de9e1ad52f3c2753f25534d4311c851992056ed
{
    date -Is
    hostname
    echo "job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION account=$SLURM_JOB_ACCOUNT gpu=$CUDA_VISIBLE_DEVICES head=$head"
    echo "turn_limit=$turn_limit duplex_limit=$duplex_limit"
    echo "CUDA_MPS_PIPE_DIRECTORY=$CUDA_MPS_PIPE_DIRECTORY (unreachable on purpose)"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pci.bus_id --format=csv
    /usr/bin/python3 "$base/cuda-driver-check.py" 2
} > "$out/environment.log" 2>&1
tar -xf "$base/runtime-035.tar" -C "$local_dir"
# Main's CUDA images load cuDNN 9.25.1 from a private directory (Dockerfile.ci).
cudnn_lib="$PR10491_VENV/cudnn-private/nvidia/cudnn/lib"
export LD_PRELOAD="$cudnn_lib/libcudnn.so.9${LD_PRELOAD:+ $LD_PRELOAD}"
export LD_LIBRARY_PATH="$cudnn_lib:$LD_LIBRARY_PATH"
python -c 'import torch; from importlib.metadata import version; import vllm; print(torch.__version__, vllm.__version__, version("mooncake-transfer-engine-cuda13"), "cudnn", torch.backends.cudnn.version()); assert vllm.__version__ == "0.35.0"; assert torch.backends.cudnn.version() == 92501; assert torch.cuda.device_count()==2' >> "$out/environment.log"
cp "$run/run-acceptance-035-early.sh" "$out/run-acceptance-035-early.sh"

source_dir="$local_dir/head"
mkdir "$source_dir"
git -C "$base/review-src" archive "$head" | tar -xf - -C "$source_dir"
cat > "$source_dir/vllm_omni/_version.py" <<PY
# Generated for an archived source tree without .git.
__version__ = version = '0.35.0.dev0+g${head:0:9}'
__version_tuple__ = version_tuple = (0, 35, 0, 'dev0', 'g${head:0:9}')
__commit_id__ = commit_id = 'g${head:0:9}'
PY
(cd "$source_dir" && PYTHONPATH="$source_dir" python - "$source_dir" "$head" <<'PY'
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path
import sys

package = Path(find_spec("vllm_omni").origin).resolve().parent
assert package == Path(sys.argv[1]).resolve() / "vllm_omni", package
version = run_path(str(package / "_version.py"))["__version__"]
assert sys.argv[2][:8] in version, version
print(f"staged {sys.argv[2]} at {package} version={version}")
PY
) >> "$out/environment.log"
grep -n "codec_cudnn_benchmark: true" "$source_dir/vllm_omni/deploy/qwen3_omni_moe.yaml" >> "$out/environment.log"
grep -n "block_size: null" "$source_dir/vllm_omni/deploy/qwen3_omni_duplex.yaml" >> "$out/environment.log"

start_master() {
    local dir=$1 P0 P1 P2
    read -r P0 P1 P2 < <(python - <<'PY'
import socket
sockets = [socket.socket() for _ in range(3)]
for sock in sockets:
    sock.bind(("127.0.0.1", 0))
print(*(sock.getsockname()[1] for sock in sockets))
for sock in sockets:
    sock.close()
PY
)
    cat > "$dir/store.json" <<JSON
{"metadata_server":"http://127.0.0.1:$P1/metadata","master_server_address":"127.0.0.1:$P0","protocol":"tcp","device_name":"","mode":"embedded","global_segment_size":"4GB","local_buffer_size":"1GB","enable_offload":false}
JSON
    mooncake_master --rpc_port="$P0" --enable_http_metadata_server=true --http_metadata_server_host=127.0.0.1 \
        --http_metadata_server_port="$P1" --metrics_port="$P2" > "$dir/master.log" 2>&1 &
    master=$!
    sleep 3
}

failures=0
finish() {
    local label=$1 status=$2 dir="$out/$1"
    echo "$label exit=$status" | tee "$dir/exit-code.txt"
    grep -E "^(PASSED|FAILED|ERROR|SKIPPED) |passed|failed" "$dir/pytest.log" | tail -8 || true
    if (( status )); then failures=$((failures + 1)); fi
}

run_unit() {
    local label=$1 limit=$2 status=0
    shift 2
    local dir="$out/$label"
    mkdir -p "$dir"
    echo "$(date -Is) Running $label: $*"
    (
        cd "$source_dir"
        PYTHONPATH="$source_dir" timeout -s INT -k 1m "$limit" python -m pytest "$@" -vv -rA \
            -p no:cacheprovider --basetemp "$dir/pytest" --junitxml "$dir/junit.xml"
    ) > "$dir/pytest.log" 2>&1 || status=$?
    finish "$label" "$status"
}

run_store_unit() {
    local label=$1 limit=$2 status=0
    shift 2
    local dir="$out/$label"
    mkdir -p "$dir"
    start_master "$dir"
    echo "$(date -Is) Running $label: $*"
    (
        cd "$source_dir"
        PYTHONPATH="$source_dir" MOONCAKE_CONFIG_PATH="$dir/store.json" timeout -s INT -k 1m "$limit" \
            python -m pytest "$@" -vv -rA -p no:cacheprovider --basetemp "$dir/pytest" --junitxml "$dir/junit.xml"
    ) > "$dir/pytest.log" 2>&1 || status=$?
    kill "$master" 2>/dev/null || true
    wait "$master" 2>/dev/null || true
    finish "$label" "$status"
}

run_acceptance() {
    local label=$1 limit=$2 status=0
    shift 2
    local dir="$out/$label"
    mkdir -p "$dir"
    start_master "$dir"
    echo "$(date -Is) Running $label: $*"
    (
        cd "$source_dir"
        export VLLM_RPC_BASE_PATH="$local_dir/rpc-$label"
        mkdir -p "$VLLM_RPC_BASE_PATH"
        PYTHONPATH="$source_dir" MOONCAKE_CONFIG_PATH="$dir/store.json" VLLM_BATCH_INVARIANT=1 \
            timeout -s INT -k 3m "$limit" python -m pytest "$@" -vv -s -rA --run-level advanced_model \
            -p no:cacheprovider --basetemp "$dir/pytest" --junitxml "$dir/junit.xml"
    ) > "$dir/pytest.log" 2>&1 || status=$?
    kill "$master" 2>/dev/null || true
    wait "$master" 2>/dev/null || true
    cleanup_servers
    finish "$label" "$status"
}

run_unit cudnn-gpu 8m tests/model_executor/models/qwen3_omni/test_qwen3_omni_code2wav_cudnn.py
run_store_unit hs-store 8m tests/distributed/test_mooncake_hs_store.py
run_acceptance turn "$turn_limit" tests/engine/test_mooncake_turn_consistency_qwen3.py
run_acceptance duplex "$duplex_limit" tests/engine/test_mooncake_duplex_consistency_qwen3.py
grep -h -o -E "CacheConfig\(block_size=[0-9]+, user_specified_block_size=[A-Za-z]+" -r "$out/duplex" 2>/dev/null \
    | sort | uniq -c || true
echo "Code2Wav autotuning-skip log lines per run:"
grep -c "Code2Wav ignores codec_cudnn_benchmark" "$out/turn/pytest.log" "$out/duplex/pytest.log" || true
if (( failures == 0 )); then
    echo "$SLURM_JOB_ID $SLURM_JOB_PARTITION" > "$marker"
    for job in $(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -o %i); do
        if [[ $job != "$SLURM_JOB_ID" ]]; then
            scancel "$job" || true
        fi
    done
fi
echo "$(date -Is) Done: failures=$failures"
