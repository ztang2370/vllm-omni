#!/usr/bin/env bash
#SBATCH --job-name=pr10491-acc
#SBATCH --partition=ah200
#SBATCH --account=account
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:h200:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/user/pr10491-retest-20261203/concurrency-20261209/slurm-%j.log
# Native Mooncake acceptance bisect for PR 10491 (job 37234831 follow-up):
# 1. the duplex test (main's, from #10321) at the PR head, the merge before the
#    review fixes, main as merged, and the previously pushed PR head;
# 2. the PR's turn tests at the PR head with main's Code2Wav cuDNN autotuning
#    off. Under VLLM_BATCH_INVARIANT=1, main's codec_stream warmup (#11347)
#    reads the legacy cudnn.allow_tf32 getter and stage 2 fails to start.
set -euo pipefail
umask 077
base=/scratch/user/pr10491-retest-20261203
run="$base/concurrency-20261209"
out="$run/jobs/$SLURM_JOB_ID"
mkdir -p "$out"
local_dir=$(mktemp -d "/tmp/pr10491-acc-$SLURM_JOB_ID.XXXXXX")
master=""
cleanup_servers() {
    pkill -INT -u "$USER" -f "vllm_omni.entrypoints.cli.main serve" 2>/dev/null || true
    sleep 5
    pkill -KILL -u "$USER" -f "vllm_omni.entrypoints.cli.main serve" 2>/dev/null || true
    pkill -KILL -u "$USER" -x mooncake_master 2>/dev/null || true
    local pid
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
head=2b24e7c2545f663d7b07b80b10b4ff4d30443ba6
merge=1f04af85115e9a9ebecb8021ebc353c739e95699
main=01f5a2e29a4b5ee3717a152122e33ae645950a97
pushed=ef6ecf28ee2cfd0a9c22376fc02fa1c82c2bb1d9
{
    date -Is
    hostname
    echo "job=$SLURM_JOB_ID account=$SLURM_JOB_ACCOUNT gpu=$CUDA_VISIBLE_DEVICES"
    echo "head=$head merge=$merge main=$main pushed=$pushed"
    echo "CUDA_MPS_PIPE_DIRECTORY=$CUDA_MPS_PIPE_DIRECTORY (unreachable on purpose)"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pci.bus_id --format=csv
    /usr/bin/python3 "$base/cuda-driver-check.py" 2
} > "$out/environment.log" 2>&1
tar -xf "$base/runtime-034.tar" -C "$local_dir"
python -c 'import torch; from importlib.metadata import version; import vllm; print(torch.__version__, vllm.__version__, version("mooncake-transfer-engine-cuda13")); assert torch.cuda.device_count()==2' >> "$out/environment.log"
cp "$run/run-acceptance-bisect.sh" "$out/run-acceptance-bisect.sh"

stage() {
    local revision=$1 dir=$2
    mkdir "$dir"
    git -C "$base/review-src" archive "$revision" | tar -xf - -C "$dir"
    cat > "$dir/vllm_omni/_version.py" <<PY
# Generated for an archived source tree without .git.
__version__ = version = '0.34.0rc2.dev0+g${revision:0:9}'
__version_tuple__ = version_tuple = (0, 34, 0, 'rc2', 'dev0', 'g${revision:0:9}')
__commit_id__ = commit_id = 'g${revision:0:9}'
PY
    (cd "$dir" && PYTHONPATH="$dir" python - "$dir" "$revision" <<'PY'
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
}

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
run_tests() {
    local label=$1 source=$2 limit=$3
    shift 3
    local dir="$out/$label" status=0
    mkdir -p "$dir"
    start_master "$dir"
    echo "$(date -Is) Running $label: $*"
    (
        cd "$source"
        export VLLM_RPC_BASE_PATH="$local_dir/rpc-$label"
        mkdir -p "$VLLM_RPC_BASE_PATH"
        PYTHONPATH="$source" MOONCAKE_CONFIG_PATH="$dir/store.json" VLLM_BATCH_INVARIANT=1 \
            timeout -s INT -k 3m "$limit" python -m pytest "$@" -vv -s -rA --run-level advanced_model \
            -p no:cacheprovider --basetemp "$dir/pytest" --junitxml "$dir/junit.xml"
    ) > "$dir/pytest.log" 2>&1 || status=$?
    kill "$master" 2>/dev/null || true
    wait "$master" 2>/dev/null || true
    cleanup_servers
    echo "$label exit=$status" | tee "$dir/exit-code.txt"
    grep -E "^(PASSED|FAILED|ERROR) |passed|failed" "$dir/pytest.log" | tail -4 || true
    if (( status )); then failures=$((failures + 1)); fi
}

stage "$head" "$local_dir/head"
stage "$merge" "$local_dir/merge"
stage "$main" "$local_dir/main"
stage "$pushed" "$local_dir/pushed"
stage "$head" "$local_dir/head-cudnn-off"
config="$local_dir/head-cudnn-off/vllm_omni/deploy/qwen3_omni_moe.yaml"
sed -i 's/^\( *codec_cudnn_benchmark:\) true$/\1 false/' "$config"
diff <(git -C "$base/review-src" show "$head:vllm_omni/deploy/qwen3_omni_moe.yaml") "$config" \
    > "$out/head-cudnn-off.diff" || true
test "$(grep -c '^[<>]' "$out/head-cudnn-off.diff")" = 2

duplex=tests/engine/test_mooncake_duplex_consistency_qwen3.py
run_tests duplex-head "$local_dir/head" 25m "$duplex"
run_tests duplex-merge "$local_dir/merge" 25m "$duplex"
run_tests duplex-main "$local_dir/main" 25m "$duplex"
run_tests duplex-pushed "$local_dir/pushed" 25m "$duplex"
run_tests turn-head-cudnn-off "$local_dir/head-cudnn-off" 40m tests/engine/test_mooncake_turn_consistency_qwen3.py
echo "$(date -Is) Done: failures=$failures"
