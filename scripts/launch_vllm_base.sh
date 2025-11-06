#!/bin/sh
set -euo pipefail
. .venv/bin/activate
export MPLBACKEND=Agg
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
MODEL_ID=${MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_ID" \
  --host 0.0.0.0 --port 8000 \
  --dtype auto \
  --max-model-len 2048 \
  --trust-remote-code
