#!/usr/bin/env bash
#SBATCH --job-name=wbc-expC-final-eval
#SBATCH --partition=cluster02
#SBATCH --qos=msc
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=1-00:00:00
#SBATCH --output=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.out
#SBATCH --error=/projects/keyi005ssd/WBCDiffusion-v2-runs/logs/%x-%j.err

set -euo pipefail
REPO=/home/keyi005/WBCDiffusion-v2
PYTHON=/projects/keyi005ssd/envs/wbcdiffusion-cyto-a/bin/python
JOB_ROOT=/projects/keyi005ssd/WBCDiffusion-v2-runs/expC-final-evaluation/${SLURM_JOB_ID}
LOCAL_TMP=/tmp/wbcC-final-${SLURM_JOB_ID}
MANIFEST=${REPO}/data/splits/attribute_audit/wbcattplus_attribute_manifest.csv
IMAGE_ROOT=/projects/_hdd/keyi005hdd/dinobloom/raw/wbcattplus/pbcseg_final_v1
 : "${C1_GENERATION_ROOT:?export C1_GENERATION_ROOT to the C1 generation job root}"
 : "${C2_GENERATION_ROOT:?export C2_GENERATION_ROOT to the C2 generation job root}"
 : "${VACUOLE_EVALUATOR_CHECKPOINT:?export VACUOLE_EVALUATOR_CHECKPOINT to best_vacuole_classifier.pt}"
CLASS_EVALUATOR=/projects/keyi005ssd/WBCDiffusion-v2-runs/expA-evaluator/1788639/best_classifier.pt

mkdir -p "${LOCAL_TMP}" "${JOB_ROOT}/hf-home" "${JOB_ROOT}/cache" "${JOB_ROOT}/torch-home" "${JOB_ROOT}/cuda-cache" "${JOB_ROOT}/torch-extensions" "${JOB_ROOT}/triton-cache"
export TMPDIR="${LOCAL_TMP}" TMP="${LOCAL_TMP}" TEMP="${LOCAL_TMP}"
export HF_HOME="${JOB_ROOT}/hf-home" XDG_CACHE_HOME="${JOB_ROOT}/cache" TORCH_HOME="${JOB_ROOT}/torch-home"
export CUDA_CACHE_PATH="${JOB_ROOT}/cuda-cache" TORCH_EXTENSIONS_DIR="${JOB_ROOT}/torch-extensions" TRITON_CACHE_DIR="${JOB_ROOT}/triton-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false

"${PYTHON}" "${REPO}/scripts/evaluate_expC_samples.py" \
  --manifest "${MANIFEST}" --image-root "${IMAGE_ROOT}" \
  --c1-root "${C1_GENERATION_ROOT}" --c2-root "${C2_GENERATION_ROOT}" \
  --class-evaluator "${CLASS_EVALUATOR}" --vacuole-evaluator "${VACUOLE_EVALUATOR_CHECKPOINT}" \
  --output-dir "${JOB_ROOT}/run"
