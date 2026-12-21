#!/usr/bin/env bash
#SBATCH --job-name=wbc-expC2-visual
#SBATCH --partition=cluster02
#SBATCH --qos=msc
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=2-00:00:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail
REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
JOB_ROOT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expC2-visual-definition/${SLURM_JOB_ID}
RUN_ROOT=${JOB_ROOT}/run
MODEL_PIN=/projects/keyi005ssd/WBCDiffusion-v2-runs/config/expA-sd21-model-pin.json

mkdir -p "${JOB_ROOT}/tmp" "${JOB_ROOT}/hf-home" "${JOB_ROOT}/cache" "${JOB_ROOT}/torch-home" "${JOB_ROOT}/cuda-cache" "${JOB_ROOT}/torch-extensions" "${JOB_ROOT}/triton-cache"
export TMPDIR="${JOB_ROOT}/tmp"
export TMP="${TMPDIR}"
export TEMP="${TMPDIR}"
export HF_HOME="${JOB_ROOT}/hf-home"
export XDG_CACHE_HOME="${JOB_ROOT}/cache"
export TORCH_HOME="${JOB_ROOT}/torch-home"
export CUDA_CACHE_PATH="${JOB_ROOT}/cuda-cache"
export TORCH_EXTENSIONS_DIR="${JOB_ROOT}/torch-extensions"
export TRITON_CACHE_DIR="${JOB_ROOT}/triton-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

"${PYTHON}" "${REPO}/scripts/run_cytodiff_expC_full_wbc.py" \
  --variant C2 \
  --config "${REPO}/configs/cyto_morphology_conditioned/expC_monocyte_vacuoles.yaml" \
  --prompt-root "${REPO}/data/splits/prompt_manifests/expC" \
  --model-pin "${MODEL_PIN}" \
  --output-dir "${RUN_ROOT}"
