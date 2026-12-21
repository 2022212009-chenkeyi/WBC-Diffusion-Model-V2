#!/usr/bin/env bash
#SBATCH --job-name=wbc-expA-samples
#SBATCH --partition=cluster02
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=08:00:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail

REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
RUN_ROOT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-generated-926/${SLURM_JOB_ID}
MODEL_PIN=/projects/keyi005ssd/WBCDiffusion-v2-runs/config/expA-sd21-model-pin.json
ADAPTER=/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-formal/1783602/cytodiff_output/matek/shot1871_seed0_tpl1/lr0.0001_epoch10/Eosinophil/pytorch_lora_weights.safetensors

mkdir -p "${RUN_ROOT}"
export HF_HOME=/projects/keyi005ssd/hf-cache
export TOKENIZERS_PARALLELISM=false

"${PYTHON}" "${REPO}/scripts/generate_expA_samples.py" \
  --model-pin "${MODEL_PIN}" \
  --adapter "${ADAPTER}" \
  --prompt-manifest "${REPO}/data/splits/prompt_manifests/prompts_train_eosinophil_class_only.csv" \
  --output-dir "${RUN_ROOT}" \
  --batch-size 4
