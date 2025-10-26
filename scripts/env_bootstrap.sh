#!/bin/sh
set -euo pipefail
brew install python@3.11 || true
deactivate 2>/dev/null || true
rm -rf .venv
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install poetry
