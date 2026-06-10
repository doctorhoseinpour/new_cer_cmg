#!/usr/bin/env bash
# Serve an SLM for the FIDEX pipeline via vLLM (OpenAI-compatible endpoint), 16K context.
#
# Study lineup (pick one per run via SLM_MODEL; AWQ variants fit the 24 GB 4090 with room to spare):
#   Qwen/Qwen2.5-7B-Instruct-AWQ                       (default; official AWQ, ungated)
#   hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 (Llama-3.1, 128K-capable)
#   <a Ministral-8B-Instruct-2410 build>               (Mistral 2024, 128K-capable)
# The old OMEGA Llama-3-8B-8K model is intentionally NOT here (dropped from the study).
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL="${SLM_MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
PORT="${SLM_PORT:-8001}"
MAXLEN="${SLM_MAXLEN:-16384}"
UTIL="${SLM_UTIL:-0.80}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

QUANT=()
if [[ "$MODEL" == *AWQ* || "$MODEL" == *awq* ]]; then
  QUANT=(--quantization awq_marlin)
elif [[ "$MODEL" == *bnb* || "$MODEL" == *4bit* ]]; then
  QUANT=(--quantization bitsandbytes --load-format bitsandbytes)
elif [[ "$MODEL" == *FP8* || "$MODEL" == *fp8* ]]; then
  QUANT=(--quantization fp8)
fi

exec .venv/bin/vllm serve "$MODEL" \
  "${QUANT[@]}" \
  --port "$PORT" \
  --max-model-len "$MAXLEN" \
  --gpu-memory-utilization "$UTIL" \
  --api-key lm-studio \
  --disable-log-requests
