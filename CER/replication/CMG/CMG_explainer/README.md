# CMG Explainer Pipeline

This folder contains an isolated two-stage ablation pipeline:

- Stage 1: CER -> short structured explanation
- Stage 2: explanation (or CER+explanation) -> commit message

Model for both stages:
- hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4

Reference for evaluation:
- commit_message from CMG/datasets/omega_java_381/processed_dataset.json

## Input base

Uses the current best data setting from omega experiments:

- ../CMG_omega_data/data/omega_379_eval_context12_no_file_importance.jsonl

This keeps:
- CER (with anchors)
- PR/issues context only

## Stage 1: Generate explanations

Run from CMG/CMG_explainer:

/users/PCS0289/sailesh/.conda/envs/codesum/bin/python scripts/generate_cer_explanations.py \
  --input-file ../CMG_omega_data/data/omega_379_eval_context12_no_file_importance.jsonl \
  --prompt-file prompts/stage1_cer_explainer_zero_shot.txt \
  --output-file outputs/stage1_explanations_379.jsonl \
  --temperature 0.0 \
  --max-samples 379

## Stage 2A: Explanation only -> commit message

/users/PCS0289/sailesh/.conda/envs/codesum/bin/python scripts/generate_commit_from_explanations.py \
  --mode explanation_only \
  --base-input-file ../CMG_omega_data/data/omega_379_eval_context12_no_file_importance.jsonl \
  --explanations-file outputs/stage1_explanations_379.jsonl \
  --prompt-file prompts/stage2_commit_generation_zero_shot.txt \
  --output-file outputs/stage2_explanation_only_predictions_379_temp0.jsonl \
  --temperature 0.0 \
  --max-samples 379

Evaluate:

/users/PCS0289/sailesh/.conda/envs/codesum/bin/python ../CMG_omega_data/scripts/evaluate_predictions.py \
  --predictions-file outputs/stage2_explanation_only_predictions_379_temp0.jsonl \
  --dataset-file ../datasets/omega_java_381/processed_dataset.json \
  --target-field commit_message \
  --out-dir outputs/eval_explanation_only_ref_human_commit_message_temp0

## Stage 2B: CER + explanation -> commit message

/users/PCS0289/sailesh/.conda/envs/codesum/bin/python scripts/generate_commit_from_explanations.py \
  --mode cer_plus_explanation \
  --base-input-file ../CMG_omega_data/data/omega_379_eval_context12_no_file_importance.jsonl \
  --explanations-file outputs/stage1_explanations_379.jsonl \
  --prompt-file prompts/stage2_commit_generation_zero_shot.txt \
  --output-file outputs/stage2_cer_plus_explanation_predictions_379_temp0.jsonl \
  --temperature 0.0 \
  --max-samples 379

Evaluate:

/users/PCS0289/sailesh/.conda/envs/codesum/bin/python ../CMG_omega_data/scripts/evaluate_predictions.py \
  --predictions-file outputs/stage2_cer_plus_explanation_predictions_379_temp0.jsonl \
  --dataset-file ../datasets/omega_java_381/processed_dataset.json \
  --target-field commit_message \
  --out-dir outputs/eval_cer_plus_explanation_ref_human_commit_message_temp0

## Token usage

Per-sample token and latency fields are embedded directly in stage2 output rows:

- stage1_input_tokens
- stage1_output_tokens
- stage1_latency_s
- stage2_input_tokens
- stage2_output_tokens
- stage2_latency_s
- total_tokens

## Omega v3 rerun setup

Use these v3 prompt files (paste your approved prompt text here):

- prompts_v3/stage1_cer_explainer_zero_shot_v3.txt
- prompts_v3/stage2_commit_generation_zero_shot_v3.txt

v3 outputs are written to:

- outputs_v3/

Run the full v3 two-stage pipeline with one command:

chmod +x scripts/run_explainer_v3_pipeline.sh
scripts/run_explainer_v3_pipeline.sh

What this script does:

1. Builds base input from `../datasets/omega_java_381_v3/processed_dataset_dual_refs_context.json`
2. Runs stage 1 with `prompts_v3/stage1_cer_explainer_zero_shot_v3.txt`
3. Runs stage 2 `explanation_only`
4. Runs stage 2 `cer_plus_explanation`
5. Evaluates both against `commit_message`
