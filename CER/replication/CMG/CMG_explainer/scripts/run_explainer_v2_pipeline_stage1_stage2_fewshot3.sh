#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/users/PCS0289/sailesh/.conda/envs/codesum/bin/python}"
MODEL_ID="${MODEL_ID:-hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPLAINER_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${EXPLAINER_ROOT}/../.." && pwd)"

BASE_INPUT="${PROJECT_ROOT}/CMG/CMG_omega_data/data/omega_379_eval_context12_no_file_importance_v2.jsonl"
DATASET_FILE="${PROJECT_ROOT}/CMG/datasets/omega_java_381_v2/processed_dataset_dual_refs_context.json"

PROMPT_STAGE1_FEWSHOT="${EXPLAINER_ROOT}/prompts_fewshot_v2/stage1_prompt.txt"
PROMPT_STAGE2_FEWSHOT="${EXPLAINER_ROOT}/prompts_fewshot_v2/stage2_prompt.txt"
FEWSHOT_STAGE1_FILE="${EXPLAINER_ROOT}/prompts_fewshot_v2/stage1_cer_explainer_few_shot_3_examples.json"
FEWSHOT_STAGE2_FILE="${EXPLAINER_ROOT}/prompts_fewshot_v2/stage2_commit_generation_few_shot_3_examples.json"

OUT_ROOT="${EXPLAINER_ROOT}/outputs_v2"
STAGE1_OUT="${OUT_ROOT}/stage1_explanations_379_temp0_fewshot3.jsonl"
STAGE2_EXPL_ONLY_OUT="${OUT_ROOT}/stage2_explanation_only_predictions_379_temp0_stage1_stage2_fewshot3.jsonl"
STAGE2_CER_PLUS_OUT="${OUT_ROOT}/stage2_cer_plus_explanation_predictions_379_temp0_stage1_stage2_fewshot3.jsonl"

echo "[1/5] Preparing v2 base input JSONL"
cd "${PROJECT_ROOT}/CMG/CMG_omega_data"
"${PYTHON_BIN}" scripts/prepare_omega_samples.py \
  --dataset-root ../datasets/omega_java_381_v2 \
  --processed-dataset-file ../datasets/omega_java_381_v2/processed_dataset_dual_refs_context.json \
  --out-file data/omega_379_eval_context12_no_file_importance_v2.jsonl \
  --sample-count 379 \
  --seed 42 \
  --human-target-field commit_message \
  --omg-target-field target_omg

echo "[2/5] Running stage 1 explanations (few-shot=3)"
cd "${EXPLAINER_ROOT}"
"${PYTHON_BIN}" scripts/generate_cer_explanations.py \
  --input-file "${BASE_INPUT}" \
  --prompt-file "${PROMPT_STAGE1_FEWSHOT}" \
  --few-shot-examples-file "${FEWSHOT_STAGE1_FILE}" \
  --few-shot-max-examples 3 \
  --output-file "${STAGE1_OUT}" \
  --model-id "${MODEL_ID}" \
  --temperature 0.0 \
  --max-samples 379

echo "[3/5] Running stage 2 (explanation_only, few-shot=3)"
"${PYTHON_BIN}" scripts/generate_commit_from_explanations.py \
  --mode explanation_only \
  --base-input-file "${BASE_INPUT}" \
  --explanations-file "${STAGE1_OUT}" \
  --prompt-file "${PROMPT_STAGE2_FEWSHOT}" \
  --few-shot-examples-file "${FEWSHOT_STAGE2_FILE}" \
  --few-shot-max-examples 3 \
  --output-file "${STAGE2_EXPL_ONLY_OUT}" \
  --model-id "${MODEL_ID}" \
  --temperature 0.0 \
  --max-samples 379

echo "[4/5] Running stage 2 (cer_plus_explanation, few-shot=3)"
"${PYTHON_BIN}" scripts/generate_commit_from_explanations.py \
  --mode cer_plus_explanation \
  --base-input-file "${BASE_INPUT}" \
  --explanations-file "${STAGE1_OUT}" \
  --prompt-file "${PROMPT_STAGE2_FEWSHOT}" \
  --few-shot-examples-file "${FEWSHOT_STAGE2_FILE}" \
  --few-shot-max-examples 3 \
  --output-file "${STAGE2_CER_PLUS_OUT}" \
  --model-id "${MODEL_ID}" \
  --temperature 0.0 \
  --max-samples 379

echo "[5/5] Evaluating both stage 2 outputs"
"${PYTHON_BIN}" ../CMG_omega_data/scripts/evaluate_predictions.py \
  --predictions-file "${STAGE2_EXPL_ONLY_OUT}" \
  --dataset-file "${DATASET_FILE}" \
  --target-field commit_message \
  --out-dir "${OUT_ROOT}/eval_explanation_only_ref_human_commit_message_temp0_stage1_stage2_fewshot3"

"${PYTHON_BIN}" ../CMG_omega_data/scripts/evaluate_predictions.py \
  --predictions-file "${STAGE2_CER_PLUS_OUT}" \
  --dataset-file "${DATASET_FILE}" \
  --target-field commit_message \
  --out-dir "${OUT_ROOT}/eval_cer_plus_explanation_ref_human_commit_message_temp0_stage1_stage2_fewshot3"

echo "Done. Stage1+Stage2 few-shot outputs are under: ${OUT_ROOT}"
