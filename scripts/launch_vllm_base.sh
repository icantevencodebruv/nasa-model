#!/bin/sh
set -euo pipefail
. .venv/bin/activate
export MPLBACKEND=Agg
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name qwen2p5-base \
  --host 0.0.0.0 --port 8000 \
  --dtype auto \
  --max-model-len 2048 \
  --trust-remote-code
