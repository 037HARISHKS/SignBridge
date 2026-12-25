#!/usr/bin/env bash
# Starts backend (8000), signaling (4000) and frontend (5173) with auto-reload
# on code changes. Ctrl+C stops all.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] || { echo "No .env - run scripts/setup.sh first"; exit 1; }

pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

(cd backend && ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir app) &
pids+=($!)
(cd signaling && node --watch src/index.js) &
pids+=($!)
(cd frontend && npx vite --host 127.0.0.1 --port 5173) &
pids+=($!)

echo "SignBridge AI: open http://localhost:5173"
wait
