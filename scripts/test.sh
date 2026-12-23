#!/usr/bin/env bash
# Runs every automated test suite (Python, signaling, frontend unit tests).
# The two-browser end-to-end test needs the stack running: see tests/e2e/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "==> Python (backend + AI)";  .venv/bin/python -m pytest
echo "==> Signaling server";        (cd signaling && npm test --silent)
echo "==> Frontend unit tests";     (cd frontend && npx vitest run)
echo "==> Frontend typecheck";      (cd frontend && npx tsc --noEmit -p .)
echo "All suites passed."
