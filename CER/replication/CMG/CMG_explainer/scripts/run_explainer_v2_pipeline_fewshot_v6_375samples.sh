#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/users/PCS0289/sailesh/.conda/envs/codesum/bin/python}"
MODEL_ID="${MODEL_ID:-hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPLAINER_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${EXPLAINER_ROOT}/../.." && pwd)"

BASE_INPUT="${PROJECT_ROOT}/CMG/CMG_omega_data/data/omega_379_eval_context12_no_file_importance_v2.jsonl"
DATASET_FILE="${PROJECT_ROOT}/CMG/datasets/omega_java_381_v2/processed_dataset_dual_refs_context.json"

PROMPT_STAGE1="${EXPLAINER_ROOT}/prompts_fewshot_v6/stage1_prompt.txt"
PROMPT_STAGE2="${EXPLAINER_ROOT}/prompts_fewshot_v6/stage2_prompt.txt"
FEWSHOT_STAGE1_FILE="${EXPLAINER_ROOT}/prompts_fewshot_v6/stage1_cer_explainer_few_shot_examples.json"
FEWSHOT_STAGE2_FILE="${EXPLAINER_ROOT}/prompts_fewshot_v6/stage2_commit_generation_few_shot_examples.json"

OUT_ROOT="${EXPLAINER_ROOT}/outputs_v2_fewshot_v6_375samples"
STAGE1_OUT="${OUT_ROOT}/stage1_explanations_375_temp0.jsonl"
STAGE2_EXPL_ONLY_OUT="${OUT_ROOT}/stage2_explanation_only_predictions_375_temp0.jsonl"
STAGE2_CER_PLUS_OUT="${OUT_ROOT}/stage2_cer_plus_explanation_predictions_375_temp0.jsonl"

mkdir -p "${OUT_ROOT}"

echo "[1/5] Stage 1: Generate CER explanations (fewshot_v6, 375 samples before exclusion)"
cd "${EXPLAINER_ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" scripts/generate_cer_explanations.py \
  --input-file "${BASE_INPUT}" \
  --prompt-file "${PROMPT_STAGE1}" \
  --few-shot-examples-file "${FEWSHOT_STAGE1_FILE}" \
  --output-file "${STAGE1_OUT}" \
  --model-id "${MODEL_ID}" \
  --temperature 0.0 \
  --max-samples 379

echo "[2/5] Stage 2: Generate commit messages (explanation_only mode)"
CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" scripts/generate_commit_from_explanations.py \
  --mode explanation_only \
  --base-input-file "${BASE_INPUT}" \
  --explanations-file "${STAGE1_OUT}" \
  --prompt-file "${PROMPT_STAGE2}" \
  --few-shot-examples-file "${FEWSHOT_STAGE2_FILE}" \
  --output-file "${STAGE2_EXPL_ONLY_OUT}" \
  --model-id "${MODEL_ID}" \
  --temperature 0.2 \
  --max-new-tokens 200 \
  --allow-multiline \
  --max-samples 379

echo "[3/5] Stage 2: Generate commit messages (cer_plus_explanation mode)"
CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" scripts/generate_commit_from_explanations.py \
  --mode cer_plus_explanation \
  --base-input-file "${BASE_INPUT}" \
  --explanations-file "${STAGE1_OUT}" \
  --prompt-file "${PROMPT_STAGE2}" \
  --few-shot-examples-file "${FEWSHOT_STAGE2_FILE}" \
  --output-file "${STAGE2_CER_PLUS_OUT}" \
  --model-id "${MODEL_ID}" \
  --temperature 0.2 \
  --max-new-tokens 200 \
  --allow-multiline \
  --max-samples 379

echo "[4/5] Evaluation: explanation_only mode"
cd "${EXPLAINER_ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" ../CMG_omega_data/scripts/evaluate_predictions.py \
  --predictions-file "${STAGE2_EXPL_ONLY_OUT}" \
  --dataset-file "${DATASET_FILE}" \
  --target-field commit_message \
  --out-dir "${OUT_ROOT}/eval_explanation_only_ref_human_commit_message_temp0"

echo "[5/5] Evaluation: cer_plus_explanation mode"
CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" ../CMG_omega_data/scripts/evaluate_predictions.py \
  --predictions-file "${STAGE2_CER_PLUS_OUT}" \
  --dataset-file "${DATASET_FILE}" \
  --target-field commit_message \
  --out-dir "${OUT_ROOT}/eval_cer_plus_explanation_ref_human_commit_message_temp0"

echo "Pipeline complete. Results in: ${OUT_ROOT}"
