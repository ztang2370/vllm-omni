#!/usr/bin/env bash
#SBATCH --job-name=pr10491-conc
#SBATCH --partition=ah200
#SBATCH --account=account
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:h200:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/user/pr10491-retest-20261203/concurrency-20261209/slurm-%j.log
# Concurrent E2E latency and accuracy for PR 10491 at the reviewed revision, then
# the native Mooncake GPU acceptance tests. Every phase keeps its raw output.
set -euo pipefail
umask 077
base=/scratch/user/pr10491-retest-20261203
run="$base/concurrency-20261209"
out="$run/jobs/$SLURM_JOB_ID"
mkdir -p "$out"
local_dir=$(mktemp -d "/tmp/pr10491-conc-$SLURM_JOB_ID.XXXXXX")
cleanup_servers() {
    # The harness stops its own process groups; this only clears leftovers
    # (including a private MPS daemon) before the next deployment.
    pkill -INT -u "$USER" -f "vllm_omni.entrypoints.cli.main serve" 2>/dev/null || true
    sleep 5
    pkill -KILL -u "$USER" -f "vllm_omni.entrypoints.cli.main serve" 2>/dev/null || true
    pkill -KILL -u "$USER" -x mooncake_master 2>/dev/null || true
    local pid
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        kill -KILL "$pid" 2>/dev/null || true
    done
    pkill -KILL -u "$USER" -x nvidia-cuda-mps-control 2>/dev/null || true
    pkill -KILL -u "$USER" -x nvidia-cuda-mps-server 2>/dev/null || true
}
trap 'cleanup_servers; rm -rf -- "$local_dir"' EXIT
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
revision=2b24e7c2545f663d7b07b80b10b4ff4d30443ba6
{
    date -Is
    hostname
    echo "job=$SLURM_JOB_ID account=$SLURM_JOB_ACCOUNT gpu=$CUDA_VISIBLE_DEVICES revision=$revision"
    echo "CUDA_MPS_PIPE_DIRECTORY=$CUDA_MPS_PIPE_DIRECTORY (unreachable on purpose: cuda_mps falls back to no MPS)"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pci.bus_id --format=csv
    df -h "$local_dir"
    /usr/bin/python3 "$base/cuda-driver-check.py" 2
} > "$out/environment.log" 2>&1
tar -xf "$base/runtime-034.tar" -C "$local_dir"
python -c 'import torch; from importlib.metadata import version; import vllm; print(torch.__version__, vllm.__version__, version("mooncake-transfer-engine-cuda13")); assert torch.cuda.device_count()==2; assert all(torch.ones(4,device=f"cuda:{i}").sum().item()==4 for i in range(2))' >> "$out/environment.log"

# Serve exactly the reviewed commit, with a generated version naming it.
runtime_source="$local_dir/omni-${revision:0:9}"
mkdir "$runtime_source"
git -C "$base/review-src" archive "$revision" | tar -xf - -C "$runtime_source"
cat > "$runtime_source/vllm_omni/_version.py" <<PY
# Generated for an archived source tree without .git.
__version__ = version = '0.34.0rc2.dev0+g${revision:0:9}'
__version_tuple__ = version_tuple = (0, 34, 0, 'rc2', 'dev0', 'g${revision:0:9}')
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

matrix="$out/concurrency"
mkdir -p "$matrix"
cp "$run"/harness/{benchmark.py,client.py,launch.py,summarize.py,accuracy.py} "$matrix/"
cp "$run/run-h200.sh" "$matrix/run-h200.sh"
sha256sum "$matrix"/*.py "$matrix/run-h200.sh" > "$matrix/driver-sha256.txt"
cp "$out/environment.log" "$matrix/environment.log"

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

# Native Mooncake acceptance: turn consistency (mixed promotion/failure) and duplex.
acceptance="$out/acceptance"
mkdir -p "$acceptance"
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
cat > "$acceptance/store.json" <<JSON
{"metadata_server":"http://127.0.0.1:$P1/metadata","master_server_address":"127.0.0.1:$P0","protocol":"tcp","device_name":"","mode":"embedded","global_segment_size":"4GB","local_buffer_size":"1GB","enable_offload":false}
JSON
mooncake_master --rpc_port="$P0" --enable_http_metadata_server=true --http_metadata_server_host=127.0.0.1 \
    --http_metadata_server_port="$P1" --metrics_port="$P2" > "$acceptance/master.log" 2>&1 &
master=$!
sleep 3
echo "$(date -Is) Running GPU acceptance tests"
acceptance_status=0
MOONCAKE_CONFIG_PATH="$acceptance/store.json" VLLM_BATCH_INVARIANT=1 \
    timeout -s INT -k 3m 100m python -m pytest \
    tests/engine/test_mooncake_turn_consistency_qwen3.py tests/engine/test_mooncake_duplex_consistency_qwen3.py \
    -vv -s -rA --run-level advanced_model -p no:cacheprovider --basetemp "$acceptance/pytest" \
    --junitxml "$acceptance/junit.xml" > "$acceptance/pytest.log" 2>&1 || acceptance_status=$?
kill "$master" 2>/dev/null || true
wait "$master" 2>/dev/null || true
echo "acceptance_exit=$acceptance_status" | tee "$acceptance/exit-code.txt"
echo "$(date -Is) Done: matrix_failed=$case_failed acceptance_exit=$acceptance_status"
if (( case_failed || acceptance_status )); then
    exit 1
fi
