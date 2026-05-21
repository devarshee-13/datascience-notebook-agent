#!/usr/bin/env bash
# start.sh — bring up vllm model server, FastAPI agent, and terminal UI
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
ENV_FILE="$ROOT/.env"

# ── load .env ────────────────────────────────────────────────────────────────
if [[ -f "$ENV_FILE" ]]; then
    set -o allexport
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +o allexport
else
    echo "⚠  No .env found — copy .env.example to .env and configure it first."
    exit 1
fi

VLLM_PORT="${VLLM_PORT:-8001}"
AGENT_PORT="${AGENT_API_PORT:-8000}"
AGENT_HOST="${AGENT_API_HOST:-127.0.0.1}"

cleanup() {
    echo ""
    echo "▶ Shutting down…"
    [[ -n "${VLLM_PID:-}" ]] && kill "$VLLM_PID" 2>/dev/null || true
    [[ -n "${API_PID:-}" ]]  && kill "$API_PID"  2>/dev/null || true
    wait 2>/dev/null || true
    echo "  Done."
}
trap cleanup EXIT INT TERM

# ── 1. vllm model server ─────────────────────────────────────────────────────
echo "▶ [1/3] Starting vllm model server…"
bash "$SCRIPT_DIR/serve_model.sh" > "$ROOT/logs/vllm.log" 2>&1 &
VLLM_PID=$!
echo "  PID $VLLM_PID  (logs → logs/vllm.log)"

# wait for vllm to be ready
echo "  Waiting for vllm on port $VLLM_PORT…"
for i in $(seq 1 60); do
    if curl -sf "http://localhost:$VLLM_PORT/health" > /dev/null 2>&1; then
        echo "  ✓ vllm ready"
        break
    fi
    sleep 3
    if [[ $i -eq 60 ]]; then
        echo "  ✗ vllm failed to start after 180s. Check logs/vllm.log"
        exit 1
    fi
done

# ── 2. FastAPI agent server ───────────────────────────────────────────────────
echo "▶ [2/3] Starting FastAPI agent server…"
mkdir -p "$ROOT/logs"
cd "$ROOT"
uv run uvicorn src.api.main:app \
    --host "$AGENT_HOST" \
    --port "$AGENT_PORT" \
    --log-level info \
    > "$ROOT/logs/api.log" 2>&1 &
API_PID=$!
echo "  PID $API_PID  (logs → logs/api.log)"

echo "  Waiting for agent API on port $AGENT_PORT…"
for i in $(seq 1 20); do
    if curl -sf "http://$AGENT_HOST:$AGENT_PORT/health" > /dev/null 2>&1; then
        echo "  ✓ agent API ready at http://$AGENT_HOST:$AGENT_PORT"
        break
    fi
    sleep 1
    if [[ $i -eq 20 ]]; then
        echo "  ✗ agent API failed to start. Check logs/api.log"
        exit 1
    fi
done

# ── 3. Terminal UI ────────────────────────────────────────────────────────────
echo "▶ [3/3] Launching terminal UI…"
echo ""
uv run python -m src.ui.terminal \
    --api-url "http://$AGENT_HOST:$AGENT_PORT"
