#!/usr/bin/env bash
# Recreate the project's Python environment from uv.lock.
#
# Safe to re-run at any time (idempotent). Run it after every SSP Cloud service
# restart: the venv lives OUTSIDE the persistent volume (~/work is only ~10 GB and
# CUDA wheels take several GB), so it is lost on restart but rebuilt in minutes.
#
# Usage:  bash scripts/setup_env.sh            # install from the lockfile
#         INSPECTION_VENV=/some/path bash scripts/setup_env.sh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/env.sh
source "$PROJECT_DIR/scripts/env.sh"   # caches off the persistent volume
VENV_DIR="$INSPECTION_VENV"
cd "$PROJECT_DIR"

command -v uv >/dev/null || { echo "uv not found; install with: pip install uv" >&2; exit 1; }

# .venv in the project is a symlink to the off-volume venv, so uv, VS Code and
# Jupyter all find it at the conventional location.
mkdir -p "$(dirname "$VENV_DIR")"
if [ -e .venv ] && [ ! -L .venv ]; then
    echo "ERROR: $PROJECT_DIR/.venv exists and is not a symlink; refusing to touch it." >&2
    exit 1
fi
ln -sfn "$VENV_DIR" .venv

[ -d "$VENV_DIR" ] || uv venv --python 3.12 "$VENV_DIR"

if [ -f uv.lock ]; then
    uv sync --frozen          # exact versions from the lockfile
else
    uv sync                   # first run: resolve and write uv.lock
fi

# Jupyter kernel so notebooks use this environment (user-level, no sudo).
# Kernels do not inherit the shell, so bake the env.sh settings into the kernel spec.
uv run python -m ipykernel install --user --name industrial-inspection-ai \
    --display-name "Python (industrial-inspection-ai)" \
    --env OMP_NUM_THREADS "$OMP_NUM_THREADS" --env MKL_NUM_THREADS "$MKL_NUM_THREADS" \
    --env HF_HOME "$HF_HOME" --env TORCH_HOME "$TORCH_HOME" >/dev/null

echo "Environment ready: $VENV_DIR"
uv run python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
