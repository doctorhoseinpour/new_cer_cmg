# CMG Omega Data Pipeline (AWQ Llama3 8B)

This folder runs commit message generation on Omega Java samples using an instruction-tuned AWQ-quantized Llama3 8B model.

## What this pipeline does

1. Reads Omega entries from `CMG/datasets/omega_java_381/processed_dataset.json`
2. Resolves CER files for each commit
3. Builds a sampled evaluation set (default: 15 samples)
4. Runs local AWQ inference with Llama3 8B
5. Evaluates predictions using `commit_message` from `processed_dataset.json`
6. Saves BLEU, ROUGE-L, and METEOR metrics

Note: `omega_java_381` currently contains 379 entries (see `cer_summary.json`).

## Setup

From workspace root:

```bash
cd CMG/CMG_omega_data
pip install -r requirements_awq.txt
```

For gated models, authenticate if needed:

```bash
huggingface-cli login
```

## Step 1: Prepare 15 omega samples

```bash
python scripts/prepare_omega_samples.py \
  --dataset-root ../datasets/omega_java_381 \
  --out-file data/omega_15_eval.jsonl \
  --sample-count 15 \
  --seed 42
```

## Step 2: Run AWQ Llama3 8B inference

```bash
python scripts/run_llama3_awq.py \
  --input-file data/omega_15_eval.jsonl \
  --prompt-file prompts/cer_prompt_template.txt \
  --output-file outputs/predictions_omega15_awq.jsonl \
  --model-id hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 \
  --max-samples 15
```

This command also reads ground truth from `../datasets/omega_java_381/processed_dataset.json`
and writes metrics to:

- `outputs/metrics_omega15_awq.json`
- `outputs/metrics_omega15_awq.csv`

## Input/Output formats

- Input row: `commit_id`, `repo`, `input.cer`, `target`
- Output row: `commit_id`, `repo`, `target`, `predicted`
- Metrics: aggregate + per-sample BLEU, ROUGE-L, METEOR

## Using your own prompt

Replace `prompts/cer_prompt_template.txt` with your exact prompt text.
The script supports both `{input}` and `{cer}` placeholders.

## Important runtime notes

- AWQ with vLLM requires a compatible CUDA/GPU setup.
- If the model ID is unavailable, pass another AWQ instruction-tuned Llama3 8B model via `--model-id`.
