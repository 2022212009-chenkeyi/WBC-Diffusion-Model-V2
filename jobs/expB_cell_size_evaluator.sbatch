#!/usr/bin/env bash
#SBATCH --job-name=wbc-expB-cell-eval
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
OUTPUT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-cell-size-evaluator/${SLURM_JOB_ID}
IMAGE_ROOT=/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1

mkdir -p "${OUTPUT}"
export TOKENIZERS_PARALLELISM=false

"${PYTHON}" "${REPO}/scripts/train_expB_cell_size_evaluator.py" \
  --manifest "${REPO}/data/splits/attribute_audit/wbcattplus_attribute_manifest.csv" \
  --image-root "${IMAGE_ROOT}" \
  --output-dir "${OUTPUT}"
