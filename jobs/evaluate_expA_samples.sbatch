#!/usr/bin/env bash
#SBATCH --job-name=wbc-expA-eval
#SBATCH --partition=cluster02
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=08:00:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail

REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
SAMPLES=/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-generated-926/1788704
CLASSIFIER=/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-evaluator/1788639/best_classifier.pt
OUTPUT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-final-evaluation/${SLURM_JOB_ID}
IMAGE_ROOT=/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1

mkdir -p "${OUTPUT}"
export HF_HOME=/projects/keyi005ssd/hf-cache
export TOKENIZERS_PARALLELISM=false

"${PYTHON}" "${REPO}/scripts/evaluate_expA_samples.py" \
  --manifest "${REPO}/data/splits/wbcattplus-split-manifest.csv" \
  --image-root "${IMAGE_ROOT}" \
  --sample-dir "${SAMPLES}" \
  --classifier "${CLASSIFIER}" \
  --output-dir "${OUTPUT}"
