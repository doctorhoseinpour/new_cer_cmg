#!/usr/bin/env bash
# Serve the Zeng et al. LLM-judge via vLLM, OpenAI-compatible endpoint (cmeval default port 8000).
#
# FIDELITY-FIRST MODEL CHOICE:
#   The paper used FULL-PRECISION Qwen/QwQ-32B on 8x A100. Full QwQ-32B is ~32.5B params in bf16
#   = ~65 GB of weights, which CANNOT fit a single 24 GB RTX 4090 (impossible regardless of
#   --max-model-len, since weights alone exceed VRAM). The faithful OPEN option that fits is the
#   official 4-bit AWQ quant Qwen/QwQ-32B-AWQ (~19 GB) -- logged as deviation #4. GPT-4 API is the
#   last-resort fallback.
#
# Usage:
#   JUDGE_MODEL=Qwen/QwQ-32B-AWQ ./serve_judge.sh        # default: the open judge that fits
#   JUDGE_MODEL=Qwen/QwQ-32B     ./serve_judge.sh        # will OOM on a 24 GB card (see above)
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL="${JUDGE_MODEL:-Qwen/QwQ-32B-AWQ}"
PORT="${JUDGE_PORT:-8000}"
MAXLEN="${JUDGE_MAXLEN:-16384}"
# KV-cache dtype: 'auto' (fp16) caps QwQ-32B-AWQ at ~16K on a 24 GB card. For 32K, pass
# JUDGE_KVDTYPE=fp8 (halves the KV cache, minor approximation) so it fits.
KVDTYPE="${JUDGE_KVDTYPE:-auto}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

QUANT_FLAG=()
if [[ "$MODEL" == *AWQ* || "$MODEL" == *awq* ]]; then
  QUANT_FLAG=(--quantization awq_marlin)
fi

exec .venv/bin/vllm serve "$MODEL" \
  "${QUANT_FLAG[@]}" \
  --port "$PORT" \
  --max-model-len "$MAXLEN" \
  --kv-cache-dtype "$KVDTYPE" \
  --gpu-memory-utilization 0.95 \
  --api-key abc123 \
  --disable-log-requests
