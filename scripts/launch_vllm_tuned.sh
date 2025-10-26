#!/bin/sh
set -euo pipefail
. .venv/bin/activate
export MPLBACKEND=Agg
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
if [ $# -ne 1 ]; then echo "usage: scripts/launch_vllm_tuned.sh /absolute/path/to/merged_model"; exit 1; fi
python -m vllm.entrypoints.openai.api_server \
  --model "$1" \
  --served-model-name qwen2p5-tuned \
  --host 0.0.0.0 --port 8001 \
  --dtype auto \
  --max-model-len 2048 \
  --trust-remote-code
