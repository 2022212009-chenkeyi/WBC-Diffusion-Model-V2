#!/usr/bin/env bash
#SBATCH --job-name=wbc-expB-mask-audit
#SBATCH --partition=cluster02
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail

REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
IMAGE_ROOT=/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1
OUTPUT=${REPO}/docs/data/expB_mask_size_proxy_validation.json

"${PYTHON}" "${REPO}/scripts/audit_expB_mask_size_proxy.py" \
  --manifest "${REPO}/data/splits/attribute_audit/wbcattplus_attribute_manifest.csv" \
  --image-root "${IMAGE_ROOT}" \
  --output "${OUTPUT}"
