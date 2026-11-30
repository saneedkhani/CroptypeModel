#!/usr/bin/env bash
# Create the Python environment for GeoCrop crop-type training (Linux / WSL / Git Bash on Windows).
#
#   bash setup/setup_env.sh                      PyTorch CUDA build chosen from the NVIDIA driver (nvidia-smi)
#   TORCH_CUDA=cu126 bash setup/setup_env.sh     force a wheel: cu118 cu121 cu124 cu126 cu128 cpu
#   PYTHON=python3.12 bash setup/setup_env.sh    use a specific interpreter (default: first of 3.12 3.11 3.10 3.13)
#   VENV_DIR=/path/to/venv bash setup/setup_env.sh
#   FORCE_TORCH=1 bash setup/setup_env.sh        reinstall PyTorch
#
# Writes outputs/logs/setup/setup_env_<time>.log and outputs/logs/setup/env_report.json. Safe to run again.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p outputs/logs/setup
LOG="outputs/logs/setup/setup_env_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== GeoCrop crop-type environment setup | repo: $REPO_ROOT | log: $LOG"

pick_python() {
  for c in ${PYTHON:-} python3.12 python3.11 python3.10 python3.13 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
      echo "$c"; return 0
    fi
  done
  return 1
}
PY="$(pick_python)" || { echo "ERROR: Python 3.10-3.13 not found (3.12 recommended). Install it, or set PYTHON=/path/to/python"; exit 1; }
echo "python: $(command -v "$PY") ($("$PY" -V 2>&1))"

VENV="${VENV_DIR:-$REPO_ROOT/.venv}"
if [ ! -d "$VENV" ]; then
  "$PY" -m venv "$VENV"
  echo "created virtual environment: $VENV"
else
  echo "using existing virtual environment: $VENV"
fi
if [ -f "$VENV/bin/activate" ]; then . "$VENV/bin/activate"; else . "$VENV/Scripts/activate"; fi
python -m pip install --upgrade pip wheel

TAG="${TORCH_CUDA:-auto}"
if [ "$TAG" = "auto" ]; then TAG="$(python setup/torch_index.py)"; fi
echo "PyTorch wheel: $TAG $( [ "$TAG" = cpu ] && echo '(no NVIDIA driver found - CPU only)')"
HAVE_OK=0
if python -c "import torch, sys; sys.exit(0 if ('$TAG' == 'cpu' or torch.cuda.is_available()) else 1)" >/dev/null 2>&1; then HAVE_OK=1; fi
if [ "$HAVE_OK" = 1 ] && [ "${FORCE_TORCH:-0}" != "1" ]; then
  echo "PyTorch already installed: $(python -c 'import torch; print(torch.__version__, "CUDA", torch.version.cuda)')"
else
  python -m pip uninstall -y torch >/dev/null 2>&1 || true
  python -m pip install torch --index-url "https://download.pytorch.org/whl/$TAG"
fi
python -m pip install -r requirements.txt
python setup/check_env.py --write
echo "== setup finished. Activate the environment in new shells with:"
echo "   source $VENV/bin/activate        (Git Bash on Windows: source $VENV/Scripts/activate)"
