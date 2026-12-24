#!/usr/bin/env bash
# Set up a fresh Linux 2x or 4x GPU node for tiny-dynamo-grpo Phase 1.
# Run from the grpo-router directory.
set -euo pipefail

python3 -c 'import sys; assert sys.version_info >= (3, 11), f"need Python 3.11+, got {sys.version}"'
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
N_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "Detected ${N_GPUS} GPUs."
[ "$N_GPUS" -ge 2 ] || echo "WARNING: fewer than 2 GPUs detected; multi-worker isolation requires >= 2 GPUs."

python3 -m venv .venv
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -q vllm transformers huggingface_hub pytest

# Pre-download pinned OLMo-2-0425-1B revision so workers start offline & deterministically
.venv/bin/python -c '
from huggingface_hub import snapshot_download
p = snapshot_download("allenai/OLMo-2-0425-1B", revision="a1847dff35000b4271fa70afc5db10fd29fedbdf")
print("Cached OLMo-2-0425-1B at:", p)
'

.venv/bin/pytest -q
echo "GPU_NODE_SETUP_DONE"
