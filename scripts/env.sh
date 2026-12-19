# Source this file in every new shell:   source scripts/env.sh
#
# SSP Cloud: only ~/work is persistent and it is small (~10 GB). The Onyxia image
# points UV_CACHE_DIR at ~/work/.cache/uv, which alone takes >5 GB once CUDA wheels
# are downloaded. Large, re-downloadable caches are redirected to the ephemeral
# (large) container disk instead. They are rebuilt automatically after a restart.

export UV_CACHE_DIR="${INSPECTION_UV_CACHE:-$HOME/.cache/uv}"
# Hugging Face models (Phase D VLMs can be several GB each).
export HF_HOME="${INSPECTION_HF_HOME:-$HOME/.cache/huggingface}"
# torchvision / timm pretrained backbones (Phase B).
export TORCH_HOME="${INSPECTION_TORCH_HOME:-$HOME/.cache/torch}"
# CPU threads: the container has a CPU *quota* (e.g. 4 CPUs) but sees all host cores
# (e.g. 104), so PyTorch/OpenMP default to ~52 threads and get throttled.
# Measured on Phase 0: 1024x1024 fp32 matmul 20 GFLOPS (52 threads) -> 286 GFLOPS (4).
if [ -z "${OMP_NUM_THREADS:-}" ]; then
    if [ -r /sys/fs/cgroup/cpu.max ] && read -r _quota _period < /sys/fs/cgroup/cpu.max && [ "$_quota" != "max" ]; then
        OMP_NUM_THREADS=$(( _quota / _period )); [ "$OMP_NUM_THREADS" -ge 1 ] || OMP_NUM_THREADS=1
    else
        OMP_NUM_THREADS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
    fi
    unset _quota _period
fi
export OMP_NUM_THREADS
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
# The off-volume venv (see scripts/setup_env.sh).
export INSPECTION_VENV="${INSPECTION_VENV:-$HOME/.venvs/industrial-inspection-ai}"
