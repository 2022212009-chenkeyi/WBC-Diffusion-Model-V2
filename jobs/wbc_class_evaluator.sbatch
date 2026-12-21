#!/usr/bin/env bash
#SBATCH --job-name=wbc-class-evaluator
#SBATCH --partition=cluster02
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail

REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
RUN_ROOT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-evaluator/${SLURM_JOB_ID}
DATA_ROOT=/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1

mkdir -p "${RUN_ROOT}"
export TOKENIZERS_PARALLELISM=false

"${PYTHON}" "${REPO}/scripts/train_wbc_class_evaluator.py" \
  --manifest "${REPO}/data/splits/attribute_audit/wbcattplus_attribute_manifest.csv" \
  --image-root "${DATA_ROOT}" \
  --output-dir "${RUN_ROOT}"
