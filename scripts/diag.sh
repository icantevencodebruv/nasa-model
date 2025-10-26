#!/bin/sh
set -euo pipefail
. .venv/bin/activate || true
python -V
python -c "import torch,sys; print('mps:', hasattr(torch.backends,'mps') and torch.backends.mps.is_available())"
python -c "import vllm,sys; print('vllm', vllm.__version__, 'py', sys.version)"
curl -s http://localhost:8000/v1/models || true
