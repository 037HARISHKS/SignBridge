#!/usr/bin/env bash
# Trains the sign model from ai/dataset/raw with the project's Python. Extra options are passed through,
# e.g. scripts/train.sh --epochs 40
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || { echo "No .venv - run scripts/setup.sh first"; exit 1; }
exec .venv/bin/python -m ai.training.train "$@"
