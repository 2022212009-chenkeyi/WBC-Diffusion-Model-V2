#!/usr/bin/env bash
#SBATCH --job-name=wbc-expB-smoke
#SBATCH --partition=cluster02
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail

REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
RUN_ROOT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-smoke/${SLURM_JOB_ID}
DATA_ROOT=/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1
MODEL_PIN=/projects/keyi005ssd/WBCDiffusion-v2-runs/config/expA-sd21-model-pin.json

mkdir -p "${RUN_ROOT}"
export HF_HOME=/projects/keyi005ssd/hf-cache
export TOKENIZERS_PARALLELISM=false

"${PYTHON}" "${REPO}/scripts/run_cytodiff_wbcattplus_expB.py" \
  --image-root "${DATA_ROOT}" \
  --train-manifest "${REPO}/data/splits/prompt_manifests/prompts_train_eosinophil_class_plus_cell_size.csv" \
  --validation-manifest "${REPO}/data/splits/prompt_manifests/prompts_validation_eosinophil_class_plus_cell_size.csv" \
  --class-prompt-manifest "${REPO}/data/splits/prompt_manifests/prompts_train_eosinophil_class_only.csv" \
  --model-pin "${MODEL_PIN}" \
  --output-dir "${RUN_ROOT}" \
  --max-train-samples 2 \
  --max-validation-samples 4 \
  --epochs 1
