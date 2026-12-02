#!/usr/bin/env bash
# Create a working environment for this repository.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3.12}"

if command -v uv >/dev/null 2>&1; then
    uv venv --python "$PYTHON" .venv
    # shellcheck disable=SC1091
    source .venv/bin/activate
    uv pip install freqtrade datasieve xgboost tensorboard
    uv pip install torch --index-url https://download.pytorch.org/whl/cpu
else
    "$PYTHON" -m venv .venv
    # shellcheck disable=SC1091
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
    pip install torch --index-url https://download.pytorch.org/whl/cpu
fi

echo
echo "Environment ready. Activate it with:"
echo "  source $(pwd)/.venv/bin/activate"
