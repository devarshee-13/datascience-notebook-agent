#!/usr/bin/env bash
# serve_model.sh — start a local vllm OpenAI-compatible server for Qwen3-4B
set -euo pipefail

MODEL="${VLLM_MODEL:-Qwen/Qwen3-4B}"
PORT="${VLLM_PORT:-8001}"
GPU_UTIL="${VLLM_GPU_UTIL:-0.85}"
MAX_LEN="${VLLM_MAX_LEN:-32768}"
ADAPTER="${LORA_ADAPTER_PATH:-}"

echo "▶ Starting vllm server for $MODEL on port $PORT"

ARGS=(
    serve "$MODEL"
    --port "$PORT"
    --max-model-len "$MAX_LEN"
    --gpu-memory-utilization "$GPU_UTIL"
    --enable-prefix-caching
    --trust-remote-code
    # Qwen3 thinking mode: strip <think>…</think> from outputs by default
    # Remove the two lines below if you want raw reasoning tokens visible
    --reasoning-parser deepseek_r1
    --enable-reasoning
)

# Attach LoRA adapter if fine-tuned weights exist
if [[ -n "$ADAPTER" && -d "$ADAPTER" ]]; then
    echo "  ↳ Loading LoRA adapter from $ADAPTER"
    ARGS+=(--lora-modules "ds-agent=$ADAPTER")
    ARGS+=(--enable-lora)
fi

exec python -m vllm.entrypoints.openai.api_server "${ARGS[@]}"
