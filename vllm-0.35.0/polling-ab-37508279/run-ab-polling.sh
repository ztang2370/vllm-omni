#!/usr/bin/env bash
#SBATCH --job-name=pr10491-abpoll
#SBATCH --partition=ah200
#SBATCH --account=account
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:h200:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=01:50:00
#SBATCH --output=/scratch/user/pr10491-retest-20261203/v035-20261209/abpoll-slurm-%j.log
# A/B diagnosis for PR 10491 on vLLM 0.35.0 at d9dfb7a0b: does vLLM 0.35's KV
# transfer polling (MooncakeStoreConnector.supports_transfer_polling, new in
# 0.35) explain why the Mooncake connector declines far fewer restores than on
# 0.34? An experiment-only patch (ab-polling/omni-polling-ab.patch) lets
# PR10491_KV_POLLING=0 turn polling off for OmniMooncakeStoreConnector and logs
# each step's load admissions. Harness and cell settings are job 37444605's.
set -euo pipefail
umask 077
base=/scratch/user/pr10491-retest-20261203
run="$base/v035-20261209"
harness_dir="$base/concurrency-20261209/harness"
patch_file="$run/ab-polling/omni-polling-ab.patch"
out="$run/ab-polling-jobs/$SLURM_JOB_ID"
mkdir -p "$out"
local_dir=$(mktemp -d "/tmp/pr10491-abpoll-$SLURM_JOB_ID.XXXXXX")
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
    for pid in $(job_pids "vllm_omni.entrypoints.cli.main serve") $(job_pids mooncake_master) \
            $(job_pids nvidia-cuda-mps-control) $(job_pids nvidia-cuda-mps-server); do
        kill -KILL "$pid" 2>/dev/null || true
    done
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        kill -KILL "$pid" 2>/dev/null || true
    done
}
publish() {
    local arm
    for arm in nopoll poll; do
        if [[ -d "$local_dir/$arm" ]]; then
            mkdir -p "$out/$arm"
            cp -a "$local_dir/$arm/." "$out/$arm/" || echo "$(date -Is) Copy of $arm failed" >&2
        fi
    done
}
trap 'cleanup_servers; publish; rm -rf -- "$local_dir"' EXIT
export SLURM_TMPDIR="$local_dir"
export PR10491_VENV="$local_dir/venv"
source "$base/env.sh"
unset MC_STORE_MEMCPY VLLM_KV_CACHE_LAYOUT VLLM_BATCH_INVARIANT PR10491_SHUTDOWN_HOOK_PATH
export PYTHONNOUSERSITE=1
export CUDA_MPS_PIPE_DIRECTORY="$local_dir/unreachable-operator-mps"
model_revision=26291f793822fb6be9555850f06dfe95f2d7e695
revision=d9dfb7a0bc3bf33585b951181d4e40845726c588
{
    date -Is
    hostname
    echo "job=$SLURM_JOB_ID account=$SLURM_JOB_ACCOUNT gpu=$CUDA_VISIBLE_DEVICES revision=$revision"
    nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,pci.bus_id --format=csv
    /usr/bin/python3 "$base/cuda-driver-check.py" 2
} > "$out/environment.log" 2>&1
tar -xf "$base/runtime-035.tar" -C "$local_dir"
cudnn_lib="$PR10491_VENV/cudnn-private/nvidia/cudnn/lib"
export LD_PRELOAD="$cudnn_lib/libcudnn.so.9${LD_PRELOAD:+ $LD_PRELOAD}"
export LD_LIBRARY_PATH="$cudnn_lib:$LD_LIBRARY_PATH"
python -c 'import torch; import vllm; print(torch.__version__, vllm.__version__, "cudnn", torch.backends.cudnn.version()); assert vllm.__version__ == "0.35.0"; assert torch.cuda.device_count()==2' >> "$out/environment.log"

runtime_source="$local_dir/omni-${revision:0:9}"
mkdir "$runtime_source"
git -C "$base/review-src" archive "$revision" | tar -xf - -C "$runtime_source"
cat > "$runtime_source/vllm_omni/_version.py" <<PY
# Generated for an archived source tree without .git.
__version__ = version = '0.35.0.dev0+g${revision:0:9}'
__version_tuple__ = version_tuple = (0, 35, 0, 'dev0', 'g${revision:0:9}')
__commit_id__ = commit_id = 'g${revision:0:9}'
PY
connector=vllm_omni/distributed/kv_transfer/mooncake/connector.py
cd "$runtime_source"
test "$(git hash-object "$connector")" = "$(git -C "$base/review-src" rev-parse "$revision:$connector")"
patch -p1 --no-backup-if-mismatch < "$patch_file"
export PYTHONPATH="$runtime_source"
{
    echo "vllm_omni_commit=$revision plus experiment patch:"
    sha256sum "$patch_file"
    echo "patched $connector $(git hash-object "$connector")"
    python -c 'import vllm_omni.distributed.kv_transfer.mooncake.connector as c; print("patched connector imports:", c.__file__)'
} >> "$out/environment.log" 2>&1
cp "$patch_file" "$out/"
cp "$run/ab-polling/run-ab-polling.sh" "$out/"

export PR10491_LOG_ADMISSION=1
harness() {
    local arm=$1 name=$2
    shift 2
    local matrix="$local_dir/$arm"
    mkdir -p "$matrix"
    if [[ ! -f "$matrix/benchmark.py" ]]; then
        cp "$harness_dir"/{benchmark.py,client.py,launch.py,summarize.py,accuracy.py} "$matrix/"
    fi
    if [[ $arm == nopoll ]]; then
        export PR10491_KV_POLLING=0
    else
        export PR10491_KV_POLLING=1
    fi
    export VLLM_RPC_BASE_PATH="$local_dir/rpc-$arm-$name"
    mkdir -p "$VLLM_RPC_BASE_PATH"
    local status=0
    timeout -s INT -k 3m 40m python -u "$matrix/launch.py" --harness "$matrix/benchmark.py" \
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
    local arm=$1 length=$2 mode=$3 scale=$(( $2 / 4096 ))
    local name="$((length / 1024))K-$mode"
    local levels=(1 16 32)
    if (( length == 8192 )); then levels=(1 32 16); fi
    echo "$(date -Is) Starting $arm $name"
    harness "$arm" "$name" --mode "$mode" --prefix-tokens "$length" --num-gpu-blocks "$((1024 * scale))" \
        --hot-documents 1 --overflow-documents 6 --rounds 3 --concurrency "${levels[@]}" \
        --requests-per-round 96 --output-tokens 32 --audio-output-tokens 48 \
        --store-size "$((8 * scale))GB" --transfer-buffer-size "${scale}GB" \
        --max-hs-bytes "$((268435456 * scale))" --accuracy-concurrency 16 32 --accuracy-text-tokens 24
}

case_failed=0
for spec in "nopoll 16384 mooncake" "poll 16384 mooncake" "nopoll 4096 two_level" "poll 4096 two_level" \
        "nopoll 4096 mooncake" "nopoll 8192 two_level"; do
    # shellcheck disable=SC2086
    if ! run_case $spec; then
        echo "$(date -Is) Deployment $spec reported an error; continuing." >&2
        case_failed=1
    fi
done
for arm in nopoll poll; do
    python "$local_dir/$arm/summarize.py" "$local_dir/$arm" --json "$local_dir/$arm/summary.json" \
        > "$local_dir/$arm/summary.txt" 2>&1 || case_failed=1
done
publish
echo "$(date -Is) Done: failed=$case_failed"
exit "$case_failed"
