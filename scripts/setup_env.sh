#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "${root}"
python_bin="${THINKING_SWITCHES_PYTHON:-python3.11}"
"${python_bin}" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .
echo "Environment ready. Activate with: source .venv/bin/activate"
echo "Training also requires tmux."
