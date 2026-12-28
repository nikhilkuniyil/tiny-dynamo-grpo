#!/usr/bin/env bash
# Launch W independent vLLM rollout workers (1 GPU per worker) with 16-token prefix caching & dev cache-reset hook.
# Usage: bash workers/launch_vllm.sh [NUM_WORKERS=2] [BASE_PORT=8001] [MODEL=allenai/OLMo-2-0425-1B]
set -euo pipefail

NUM_WORKERS=${1:-2}
BASE_PORT=${2:-8001}
MODEL=${3:-allenai/OLMo-2-0425-1B}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
LOG_DIR=${LOG_DIR:-results/worker_logs}
mkdir -p "$LOG_DIR"

# Auto-select dtype: Volta/Turing (cc < 8.0, e.g. V100) require float16 (half); Ampere+ use bfloat16
if [ -z "${DTYPE:-}" ]; then
  CC_MAJOR=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | cut -d. -f1)
  if [ "${CC_MAJOR:-8}" -lt 8 ]; then
    DTYPE="half"
  else
    DTYPE="bfloat16"
  fi
fi
echo "Using vLLM dtype=${DTYPE}, max_model_len=${MAX_MODEL_LEN}, gpu_memory_utilization=${GPU_MEM_UTIL}"

# Respect parent CUDA_VISIBLE_DEVICES if set, otherwise use 0..NUM_WORKERS-1
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
  GPUS=()
  for ((i = 0; i < NUM_WORKERS; i++)); do GPUS+=("$i"); done
fi

PYTHON_BIN=${PYTHON_BIN:-.venv/bin/python}
[ -x "$PYTHON_BIN" ] || PYTHON_BIN=python3

PIDS=()
for ((i = 0; i < NUM_WORKERS; i++)); do
  PORT=$((BASE_PORT + i))
  GPU_ID=${GPUS[$i]}
  echo "Launching vLLM worker w${i} on GPU ${GPU_ID}, port ${PORT} (${MODEL})..."
  CUDA_VISIBLE_DEVICES=$GPU_ID VLLM_SERVER_DEV_MODE=1 nohup "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --dtype "$DTYPE" \
    --block-size 16 \
    --enable-prefix-caching \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --port "$PORT" \
    --host 127.0.0.1 \
    > "${LOG_DIR}/worker_${i}.log" 2>&1 &
  PIDS+=("$!")
done

printf "%s\n" "${PIDS[@]}" > "${LOG_DIR}/worker_pids.txt"
echo "Started ${NUM_WORKERS} workers (PIDs: ${PIDS[*]}). Waiting for /health readiness..."
for ((i = 0; i < NUM_WORKERS; i++)); do
  PORT=$((BASE_PORT + i))
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "  w${i} (port ${PORT}) READY"
      break
    fi
    sleep 2
  done
done
