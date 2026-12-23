#!/usr/bin/env bash
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${recipe_dir}/../.."
python_bin="${VLA_PYTHON:-python}"
if [[ "${1:-}" != --execute ]]; then
  echo 'Preparation only; no training will start. Edit train.yaml and prepare stage/progress sidecars first.'
  exec "${python_bin}" "${recipe_dir}/prepare.py"
fi
if [[ "$(hostname)" != metachiph200server ]]; then
  echo 'GPU training must run through ssh H200, in the vla-jepa environment.' >&2
  exit 1
fi
"${python_bin}" "${recipe_dir}/prepare.py"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES="$("${python_bin}" -c 'import sys; from omegaconf import OmegaConf; print(OmegaConf.load(sys.argv[1]).template.physical_gpus)' "${recipe_dir}/preparation/train.yaml")"
export CUDA_VISIBLE_DEVICES
IFS=',' read -r -a gpu_ids <<< "${CUDA_VISIBLE_DEVICES}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
exec "${python_bin}" -m accelerate.commands.launch \
  --config_file "${recipe_dir}/preparation/accelerate.yaml" \
  --num_processes "${#gpu_ids[@]}" --main_process_port "${VLA_MASTER_PORT:-29649}" \
  "${recipe_dir}/train_entry.py" --config_yaml "${recipe_dir}/preparation/train.yaml"
