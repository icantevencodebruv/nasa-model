#!/bin/sh
set -euo pipefail
. .venv/bin/activate
export MPLBACKEND=Agg
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
python - <<'PY'
import sys, subprocess
pkgs=[
 "numpy==1.26.4",
 "torch==2.8.0","torchvision==0.23.0","torchaudio==2.8.0",
 "faiss-cpu==1.11.0","fsspec==2024.6.1",
 "einops==0.8.1","tiktoken==0.12.0","transformers==4.57.1","accelerate==0.29.3",
 "datasets==2.21.0","evaluate==0.4.6","reportlab==4.4.4","scikit-learn==1.7.2","matplotlib==3.10.7","httpx==0.27.2","rich==13.9.4","pydantic-settings==2.11.0"
]
subprocess.check_call([sys.executable,"-m","pip","install","--upgrade","--force-reinstall",*pkgs])
PY
