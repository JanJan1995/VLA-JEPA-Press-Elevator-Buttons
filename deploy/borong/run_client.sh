#!/usr/bin/env bash
set -euo pipefail
RECIPE_DIR="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")" && pwd)"
cd "$RECIPE_DIR/../.."
PYTHON_BIN="${BORONG_PYTHON:-$HOME/miniconda3/envs/piper_lerobot_v044/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false
exec "$PYTHON_BIN" -u -m deploy.borong.runtime --config "${BORONG_CONFIG:-$RECIPE_DIR/config.mc509.json}" "$@"
