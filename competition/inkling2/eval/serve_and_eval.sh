#!/usr/bin/env bash
# Score a merged Inkling-2-Mini checkpoint on the 60-case panel and the 24-task suite.
#
# The Halo ECR vLLM image cannot load Mini (transformers 5.22.2 vs the model's 5.24.0
# `inkling2_loop`), so this pulls vLLM's official Mini image. The model directory must contain
# the merged config/tokenizer/safetensors; the image is public and nothing is rebuilt.
#
# Usage: bash competition/inkling2/eval/serve_and_eval.sh /path/to/merged-checkpoint
set -euo pipefail

MODEL_DIR=${1:?usage: serve_and_eval.sh <merged_model_dir>}
PORT=${PORT:-8000}
STAGE=${STAGE:-/tmp/halo-eval-$(date +%s)}
NAME="halo-eval-$$"

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker run -d --rm --name "$NAME" --gpus all --ipc=host -p "$PORT:8000" \
  -v "$MODEL_DIR":/model:ro \
  vllm/vllm-openai:inkling-2-mini /model \
  --served-model-name inkling-2-mini-adapted --port 8000 \
  --tensor-parallel-size 1 --moe-backend triton --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
  --gpu-memory-utilization 0.85

for _ in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
    break
  fi
  sleep 5
done
if ! curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
  docker logs "$NAME" 2>&1 | tail -50
  exit 1
fi

cd "$(dirname "$0")/.."
python3 eval/run_suite.py --endpoint "http://127.0.0.1:$PORT/v1" \
  --model inkling-2-mini-adapted --stage "$STAGE"
