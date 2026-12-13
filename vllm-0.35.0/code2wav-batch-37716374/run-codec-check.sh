#!/usr/bin/env bash
#SBATCH --job-name=pr10491-codec
#SBATCH --partition=ah200
#SBATCH --account=account
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/user/pr10491-retest-20261203/v035-20261209/codec-slurm-%j.log
# Does Code2Wav's incremental decoder give a request the same PCM in every CUDA-graph
# batch size? Same runtime, cuDNN and reviewed source (75ac33e06) as job 37700236,
# with VLLM_BATCH_INVARIANT=1; one H200.
set -euo pipefail
umask 077
base=/scratch/user/pr10491-retest-20261203
run="$base/v035-20261209"
out="$run/codec-jobs/$SLURM_JOB_ID"
mkdir -p "$out"
local_dir=$(mktemp -d "/tmp/pr10491-codec-$SLURM_JOB_ID.XXXXXX")
trap 'rm -rf -- "$local_dir"' EXIT
export SLURM_TMPDIR="$local_dir"
export PR10491_VENV="$local_dir/venv"
source "$base/env.sh"
unset MC_STORE_MEMCPY VLLM_KV_CACHE_LAYOUT PR10491_SHUTDOWN_HOOK_PATH
export PYTHONNOUSERSITE=1
revision=75ac33e062138e5e66431b0afa7228e32ad0b878
tar -xf "$base/runtime-035.tar" -C "$local_dir"
cudnn_lib="$PR10491_VENV/cudnn-private/nvidia/cudnn/lib"
export LD_PRELOAD="$cudnn_lib/libcudnn.so.9${LD_PRELOAD:+ $LD_PRELOAD}"
export LD_LIBRARY_PATH="$cudnn_lib:$LD_LIBRARY_PATH"
runtime_source="$local_dir/omni-${revision:0:9}"
mkdir "$runtime_source"
git -C "$base/review-src" archive "$revision" | tar -xf - -C "$runtime_source"
cat > "$runtime_source/vllm_omni/_version.py" <<PY
# Generated for an archived source tree without .git.
__version__ = version = '0.35.0.dev0+g${revision:0:9}'
__version_tuple__ = version_tuple = (0, 35, 0, 'dev0', 'g${revision:0:9}')
__commit_id__ = commit_id = 'g${revision:0:9}'
PY
export PYTHONPATH="$runtime_source"
cp "$run/codec_batch_check.py" "$run/run-codec-check.sh" "$out/"
sha256sum "$out/codec_batch_check.py" "$out/run-codec-check.sh" > "$out/driver-sha256.txt"
{
    date -Is
    echo "job=$SLURM_JOB_ID revision=$revision"
    nvidia-smi --query-gpu=name,driver_version --format=csv
    python -c 'import torch, vllm; print(torch.__version__, vllm.__version__, "cudnn", torch.backends.cudnn.version()); assert vllm.__version__ == "0.35.0"; assert torch.backends.cudnn.version() == 92501'
} > "$out/environment.log" 2>&1
cd "$local_dir"
VLLM_BATCH_INVARIANT=1 python -u "$out/codec_batch_check.py" "$MOONCAKE_TEST_MODEL" \
    "$runtime_source/vllm_omni/deploy/qwen3_omni_moe.yaml" "$out/codec-batch.json" > "$out/codec-batch.log" 2>&1
echo "$(date -Is) Done"
