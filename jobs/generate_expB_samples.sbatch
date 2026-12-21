#!/usr/bin/env bash
#SBATCH --job-name=wbc-expB-generate
#SBATCH --partition=cluster02
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=1-00:00:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail
REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
OUTPUT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-generated/1791523
MODEL_PIN=/projects/keyi005ssd/WBCDiffusion-v2-runs/config/expA-sd21-model-pin.json
ADAPTER=/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-formal/1791523/cytodiff_output/matek/shot1871_seed0_tpl1/lr0.0001_epoch10/Eosinophil/best_checkpoint/pytorch_lora_weights.safetensors

mkdir -p "$(dirname "${OUTPUT}")"
export HF_HOME=/projects/keyi005ssd/hf-cache
export TOKENIZERS_PARALLELISM=false
"${PYTHON}" "${REPO}/scripts/generate_expB_samples.py" \
  --model-pin "${MODEL_PIN}" \
  --adapter "${ADAPTER}" \
  --train-manifest "${REPO}/data/splits/prompt_manifests/prompts_train_eosinophil_class_plus_cell_size.csv" \
  --output-dir "${OUTPUT}"
"${PYTHON}" "${REPO}/scripts/build_expB_gallery.py" \
  --sample-root "${OUTPUT}" \
  --gallery-root "${REPO}/artifacts/expB"
