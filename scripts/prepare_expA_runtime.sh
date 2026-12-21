#!/usr/bin/env bash
set -euo pipefail

REPO=/home/keyi005/WBCDiffusion-v2
BASE_PYTHON=/projects/keyi005ssd/envs/wbcdiffusion/bin/python
ENV_PREFIX=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a
CACHE_ROOT=/projects/keyi005ssd/hf-cache
PIN_FILE=/projects/keyi005ssd/WBCDiffusion-v2-runs/config/expA-sd21-model-pin.json

mkdir -p \
  /projects/keyi005ssd/WBCDiffusion-v2-runs/logs \
  /projects/keyi005ssd/WBCDiffusion-v2-runs/config

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  "${BASE_PYTHON}" -m venv --system-site-packages "${ENV_PREFIX}"
fi

"${ENV_PREFIX}/bin/python" -m pip install \
  --disable-pip-version-check \
  -r "${REPO}/requirements-expA-cytodiff.txt"

"${ENV_PREFIX}/bin/python" "${REPO}/scripts/prepare_expA_model.py" \
  --cache-root "${CACHE_ROOT}" \
  --pin-file "${PIN_FILE}"

"${ENV_PREFIX}/bin/python" -c "import torch, diffusers, transformers, accelerate, peft; print('torch', torch.__version__, 'cuda_build', torch.version.cuda); print('diffusers', diffusers.__version__, 'transformers', transformers.__version__, 'accelerate', accelerate.__version__, 'peft', peft.__version__)"
