#!/usr/bin/env bash
#SBATCH --job-name=wbc-expB-gallery
#SBATCH --partition=cluster02
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail
REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
SAMPLES=/projects/keyi005ssd/WBCDiffusion-v2-runs/expB-generated/1791523
"${PYTHON}" "${REPO}/scripts/build_expB_gallery.py" \
  --sample-root "${SAMPLES}" \
  --gallery-root "${REPO}/artifacts/expB"
