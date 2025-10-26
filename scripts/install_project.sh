#!/bin/sh
set -euo pipefail
. .venv/bin/activate
poetry config installer.max-workers 1
poetry lock
poetry install --no-interaction --no-ansi
python - <<'PY'
import sys, subprocess
subprocess.check_call([sys.executable,"-m","pip","install","-r","constraints/constraints-macos-arm.txt","-c","constraints/constraints-macos-arm.txt"])
PY
