#!/bin/sh
set -euo pipefail
. .venv/bin/activate
export MPLBACKEND=Agg
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
poetry run abx eval-tuned
poetry run abx report --outputs Base.pdf Finetuned.pdf --compare Compare.pdf
