#!/usr/bin/env bash
# Launch W independent vLLM rollout workers (1 GPU per worker) with prefix caching enabled.
# Usage: bash workers/launch_vllm.sh [NUM_WORKERS=2] [BASE_PORT=8001] [MODEL=allenai/OLMo-2-0425-1B]
set -euo pipefail

NUM_WORKERS=${1:-2}
BASE_PORT=${2:-8001}
MODEL=${3:-allenai/OLMo-2-0425-1B}
LOG_DIR=${LOG_DIR:-results/worker_logs}
mkdir -p "$LOG_DIR"

for ((i = 0; i < NUM_WORKERS; i++)); do
  PORT=$((BASE_PORT + i))
  echo "Launching vLLM worker w${i} on GPU ${i}, port ${PORT} (${MODEL})..."
  CUDA_VISIBLE_DEVICES=$i nohup python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --dtype bfloat16 \
    --enable-prefix-caching \
    --port "$PORT" \
    --host 127.0.0.1 \
    > "${LOG_DIR}/worker_${i}.log" 2>&1 &
done
echo "Started ${NUM_WORKERS} workers on ports ${BASE_PORT}..$((BASE_PORT + NUM_WORKERS - 1))."
