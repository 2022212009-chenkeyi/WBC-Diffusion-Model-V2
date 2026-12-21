#!/usr/bin/env bash
#SBATCH --job-name=wbc-expB-evaluate
#SBATCH --partition=cluster02
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail
REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
SAMPLES=/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-generated/1791523
OUTPUT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-final-evaluation/1791523
DATA_ROOT=/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1
MANIFEST=${REPO}/data/splits/attribute_audit/wbcattplus_attribute_manifest.csv
CLASS_EVALUATOR=/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-evaluator/1788639/best_classifier.pt
SIZE_EVALUATOR=/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-cell-size-evaluator/1791078/best_cell_size_classifier.pt

mkdir -p "${OUTPUT}"
export TOKENIZERS_PARALLELISM=false
"${PYTHON}" "${REPO}/scripts/evaluate_expB_samples.py" \
  --manifest "${MANIFEST}" \
  --image-root "${DATA_ROOT}" \
  --sample-root "${SAMPLES}" \
  --class-evaluator "${CLASS_EVALUATOR}" \
  --size-evaluator "${SIZE_EVALUATOR}" \
  --output-dir "${OUTPUT}"
