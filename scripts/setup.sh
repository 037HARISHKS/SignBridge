#!/usr/bin/env bash
# One-time setup: Python venv, Node packages, MediaPipe assets and .env.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3.11 python3.13 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then PY="$c"; break; fi
  done
fi
[ -n "$PY" ] || { echo "Python 3.11+ is required"; exit 1; }
echo "==> Python: $($PY --version)"

[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r backend/requirements-dev.txt
if [ "$(uname)" = "Linux" ]; then
  # CPU-only PyTorch wheel (avoids downloading CUDA libraries)
  .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/pip install -q -r ai/requirements.txt

echo "==> Node: $(node --version)"
(cd signaling && npm install --no-audit --no-fund --loglevel=error)
(cd frontend && npm install --no-audit --no-fund --loglevel=error && npm run assets)

if [ ! -f .env ]; then
  SECRET=$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(48))')
  sed "s|^JWT_SECRET=.*|JWT_SECRET=${SECRET}|" .env.example > .env
  echo "==> created .env with a random JWT_SECRET"
fi
echo "==> setup complete. Start everything with: scripts/dev.sh"
