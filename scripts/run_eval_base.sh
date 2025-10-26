#!/bin/sh
set -euo pipefail
. .venv/bin/activate
export MPLBACKEND=Agg
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
poetry run abx eval-base
poetry run abx report --outputs Base.pdf
