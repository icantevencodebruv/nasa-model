#!/bin/sh
set -euo pipefail
. .venv/bin/activate
pip install -U vllm "transformers>=4.44" accelerate tiktoken einops
