#!/usr/bin/env bash
#SBATCH --job-name=wbc-expC2-gen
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
JOB_ROOT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expC2-generation/${SLURM_JOB_ID}
MODEL_PIN=/projects/keyi005ssd/WBCDiffusion-v2-runs/config/expA-sd21-model-pin.json
ADAPTER=/projects/keyi005ssd/WBCDiffusion-v2-runs/expC2-visual-definition/1805435/run/cytodiff_output/matek/shot6158_seed0_tpl1/lr0.0001_epoch10/dataset-wise/best_checkpoint/pytorch_lora_weights.safetensors

mkdir -p "${JOB_ROOT}/tmp" "${JOB_ROOT}/hf-home" "${JOB_ROOT}/cache" "${JOB_ROOT}/torch-home" "${JOB_ROOT}/cuda-cache" "${JOB_ROOT}/torch-extensions" "${JOB_ROOT}/triton-cache"
export TMPDIR="${JOB_ROOT}/tmp" TMP="${JOB_ROOT}/tmp" TEMP="${JOB_ROOT}/tmp"
export HF_HOME="${JOB_ROOT}/hf-home" XDG_CACHE_HOME="${JOB_ROOT}/cache" TORCH_HOME="${JOB_ROOT}/torch-home"
export CUDA_CACHE_PATH="${JOB_ROOT}/cuda-cache" TORCH_EXTENSIONS_DIR="${JOB_ROOT}/torch-extensions" TRITON_CACHE_DIR="${JOB_ROOT}/triton-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false

"${PYTHON}" "${REPO}/scripts/generate_expC_samples.py" \
  --variant C2 --model-pin "${MODEL_PIN}" --adapter "${ADAPTER}" \
  --output-dir "${JOB_ROOT}/c2"
