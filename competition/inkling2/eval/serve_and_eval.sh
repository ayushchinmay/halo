#!/usr/bin/env bash
# Score a merged Inkling-2-Mini checkpoint on the public suite.
#
# Usage: bash competition/inkling2/eval/serve_and_eval.sh [merged-checkpoint-dir]
#        The checkpoint defaults to ./runs/v2b-repro, the output of compete/reproduce_v2b.sh.
# Env:   SEEDS="37 107 271"  PORT=8000  MULTI_IF_WORKERS=8  RUN_MULTI_IF=1
#
# The Halo ECR vLLM image cannot load Mini (transformers 5.22.2 vs the model's 5.24.0
# `inkling2_loop`), so this pulls vLLM's official Mini image. Nothing is rebuilt.
set -euo pipefail

MODEL_DIR=${1:-${MODEL_DIR:-./runs/v2b-repro}}
[[ -f "$MODEL_DIR/config.json" ]] || { echo "not a merged checkpoint (no config.json): $MODEL_DIR" >&2; exit 1; }
MODEL_DIR=$(cd "$MODEL_DIR" && pwd)
PORT=${PORT:-8000}
STAGE=${STAGE:-/tmp/halo-eval-$(date +%s)}
NAME="halo-eval-$$"
SEEDS=${SEEDS:-"37 107 271"}
export NLTK_DATA=${NLTK_DATA:-/tmp/nltk_data}

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker run -d --rm --name "$NAME" --gpus all --ipc=host -p "$PORT:8000" \
  -v "$MODEL_DIR":/model:ro \
  vllm/vllm-openai:inkling-2-mini /model \
  --served-model-name inkling-2-mini-adapted --port 8000 \
  --tensor-parallel-size 1 --moe-backend triton --enable-prefix-caching \
  --max-model-len 16384 --gpu-memory-utilization 0.85 \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling

CONTAINER_PID=$(docker inspect -f '{{.State.Pid}}' "$NAME" 2>/dev/null || echo 0)
if [[ "$CONTAINER_PID" == "0" ]]; then
  echo "vllm container did not start" >&2
  docker logs "$NAME" 2>&1 | tail -50 || true
  exit 1
fi

ready=0
for _ in $(seq 1 180); do
  if ! kill -0 "$CONTAINER_PID" 2>/dev/null; then
    echo "vllm PID $CONTAINER_PID died during startup" >&2
    docker logs "$NAME" 2>&1 | tail -80 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
    ready=1
    break
  fi
  sleep 5
done
if [[ "$ready" != "1" ]]; then
  echo "vllm did not become ready in 900s" >&2
  docker logs "$NAME" 2>&1 | tail -80 || true
  exit 1
fi

cd "$(dirname "$0")/.."
for SEED in $SEEDS; do
  echo "=== seed $SEED ==="
  python3 eval/run_suite.py --endpoint "http://127.0.0.1:$PORT/v1" \
    --model inkling-2-mini-adapted --seed "$SEED" --stage "$STAGE/seed-$SEED"
done

if [[ "${RUN_MULTI_IF:-1}" == "1" && -f eval/multi_if_parallel.py ]]; then
  echo "=== Multi-IF /50 (workers ${MULTI_IF_WORKERS:-8}) ==="
  timeout 1800 python3 eval/multi_if_parallel.py --endpoint "http://127.0.0.1:$PORT/v1" \
    --model inkling-2-mini-adapted --workers "${MULTI_IF_WORKERS:-8}" \
    --output "$STAGE/multi_if.json"
fi
