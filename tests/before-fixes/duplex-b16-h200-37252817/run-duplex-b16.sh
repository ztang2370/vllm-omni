#!/usr/bin/env bash
#SBATCH --job-name=pr10491-b16
#SBATCH --partition=ah200
#SBATCH --account=account
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:h200:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/user/pr10491-retest-20261203/concurrency-20261209/slurm-%j.log
# Duplex acceptance at the PR head with the Thinker on the 16-token blocks the
# test assumes. Main's qwen3_omni_duplex.yaml (#11326) sets CUDA stage-0
# block_size: null, which overrides the test's block_size: 16; vLLM then picks
# 64 (job 37250534). This job changes only that line in a staged copy.
set -euo pipefail
umask 077
base=/scratch/user/pr10491-retest-20261203
run="$base/concurrency-20261209"
out="$run/jobs/$SLURM_JOB_ID"
mkdir -p "$out"
local_dir=$(mktemp -d "/tmp/pr10491-b16-$SLURM_JOB_ID.XXXXXX")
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
export CUDA_MPS_PIPE_DIRECTORY="$local_dir/unreachable-operator-mps"
head=2b24e7c2545f663d7b07b80b10b4ff4d30443ba6
{
    date -Is
    hostname
    echo "job=$SLURM_JOB_ID account=$SLURM_JOB_ACCOUNT gpu=$CUDA_VISIBLE_DEVICES head=$head"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pci.bus_id --format=csv
    /usr/bin/python3 "$base/cuda-driver-check.py" 2
} > "$out/environment.log" 2>&1
tar -xf "$base/runtime-034.tar" -C "$local_dir"
python -c 'import torch; from importlib.metadata import version; import vllm; print(torch.__version__, vllm.__version__, version("mooncake-transfer-engine-cuda13")); assert torch.cuda.device_count()==2' >> "$out/environment.log"
cp "$run/run-duplex-b16.sh" "$out/run-duplex-b16.sh"

source_dir="$local_dir/head-duplex-b16"
mkdir "$source_dir"
git -C "$base/review-src" archive "$head" | tar -xf - -C "$source_dir"
cat > "$source_dir/vllm_omni/_version.py" <<PY
# Generated for an archived source tree without .git.
__version__ = version = '0.34.0rc2.dev0+g${head:0:9}'
__version_tuple__ = version_tuple = (0, 34, 0, 'rc2', 'dev0', 'g${head:0:9}')
__commit_id__ = commit_id = 'g${head:0:9}'
PY
profile="$source_dir/vllm_omni/deploy/qwen3_omni_duplex.yaml"
sed -i 's/^\( *block_size:\) null$/\1 16/' "$profile"
diff <(git -C "$base/review-src" show "$head:vllm_omni/deploy/qwen3_omni_duplex.yaml") "$profile" \
    > "$out/duplex-b16.diff" || true
cat "$out/duplex-b16.diff" >> "$out/environment.log"
test "$(grep -c '^[<>]' "$out/duplex-b16.diff")" = 2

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
dir="$out/duplex-head-b16"
mkdir -p "$dir"
cat > "$dir/store.json" <<JSON
{"metadata_server":"http://127.0.0.1:$P1/metadata","master_server_address":"127.0.0.1:$P0","protocol":"tcp","device_name":"","mode":"embedded","global_segment_size":"4GB","local_buffer_size":"1GB","enable_offload":false}
JSON
mooncake_master --rpc_port="$P0" --enable_http_metadata_server=true --http_metadata_server_host=127.0.0.1 \
    --http_metadata_server_port="$P1" --metrics_port="$P2" > "$dir/master.log" 2>&1 &
master=$!
sleep 3
echo "$(date -Is) Running duplex-head-b16"
status=0
(
    cd "$source_dir"
    export VLLM_RPC_BASE_PATH="$local_dir/rpc"
    mkdir -p "$VLLM_RPC_BASE_PATH"
    PYTHONPATH="$source_dir" MOONCAKE_CONFIG_PATH="$dir/store.json" VLLM_BATCH_INVARIANT=1 \
        timeout -s INT -k 3m 15m python -m pytest tests/engine/test_mooncake_duplex_consistency_qwen3.py \
        -vv -s -rA --run-level advanced_model -p no:cacheprovider --basetemp "$dir/pytest" --junitxml "$dir/junit.xml"
) > "$dir/pytest.log" 2>&1 || status=$?
kill "$master" 2>/dev/null || true
wait "$master" 2>/dev/null || true
echo "duplex-head-b16 exit=$status" | tee "$dir/exit-code.txt"
grep -E "^(PASSED|FAILED|ERROR) |passed|failed" "$dir/pytest.log" | tail -4 || true
grep -o -E "CacheConfig\(block_size=[0-9]+, user_specified_block_size=[A-Za-z]+" "$dir/pytest.log" | sort | uniq -c || true
echo "$(date -Is) Done"
