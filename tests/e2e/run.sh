#!/usr/bin/env bash
# Isolated end-to-end run: starts its own backend (8001), signaling (4001) and
# Vite (5174) with a temporary database/dataset/models folder, trains a tiny
# SYNTHETIC model for the browser-inference test, runs Playwright with the local
# Google Chrome, validates the browser-recorded sample with the Python loader,
# and cleans up. Does not touch your dev data or a running dev stack.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
E2E_TMP="$(mktemp -d -t signbridge-e2e)"
PY="$ROOT/.venv/bin/python"
pids=()
cleanup() {
  for p in "${pids[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
  rm -rf "$E2E_TMP"
}
trap cleanup EXIT INT TERM

export JWT_SECRET="e2e-$($PY -c 'import secrets; print(secrets.token_urlsafe(40))')"
export CORS_ORIGINS="http://127.0.0.1:5174,http://localhost:5174"
export DATABASE_URL="sqlite:///$E2E_TMP/e2e.db"
export DATASET_DIR="$E2E_TMP/dataset"
export MODELS_DIR="$E2E_TMP/models"
export PRETRAINED_DIR="$E2E_TMP/pretrained"  # tests start with no model; ignore the built-in one
export ADMIN_EMAILS="e2e-admin@example.com"
export AUTH_RATE_LIMIT="1000/60"
export OLLAMA_URL=""

echo "==> synthetic model for the browser-inference test (NOT ISL data)"
(cd "$ROOT" && "$PY" -m ai.scripts.make_synthetic_dataset --out "$E2E_TMP/syn" --classes 4 --participants 3 --reps 4 >/dev/null)
(cd "$ROOT" && "$PY" -m ai.training.train --raw-dir "$E2E_TMP/syn" --no-vocab --synthetic --out-dir "$MODELS_DIR" \
  --version e2e-synthetic --epochs 10 --aug-copies 1 --threads 2 --min-samples 3 >/dev/null)

echo "==> fake webcam clip from tests/e2e/fixtures/hand_victory.jpg"
HAND="$E2E_TMP/hand.y4m"
ffmpeg -loglevel error -y -loop 1 -i "$ROOT/tests/e2e/fixtures/hand_victory.jpg" -t 2 \
  -vf "scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2:color=0xd8d4cc,fps=15,format=yuv420p" \
  -f yuv4mpegpipe "$HAND"

echo "==> starting isolated stack"
(cd "$ROOT/backend" && exec "$ROOT/.venv/bin/uvicorn" app.main:app --host 127.0.0.1 --port 8001 --log-level warning) &
pids+=($!)
(cd "$ROOT/signaling" && SIGNALING_PORT=4001 exec node src/index.js) &
pids+=($!)
(cd "$ROOT/frontend" && BACKEND_URL=http://127.0.0.1:8001 SIGNALING_URL=http://127.0.0.1:4001 exec npx vite --host 127.0.0.1 --port 5174 --strictPort --bypass-lock --logLevel warn) &
pids+=($!)
for _ in $(seq 1 60); do
  if curl -sf http://127.0.0.1:5174/api/health >/dev/null && curl -sf http://127.0.0.1:4001/health >/dev/null; then break; fi
  sleep 1
done
curl -sf http://127.0.0.1:5174/api/health >/dev/null || { echo "stack did not start"; exit 1; }

echo "==> playwright"
cd "$ROOT/tests/e2e"
[ -d node_modules ] || npm install --no-audit --no-fund --loglevel=error
E2E_BASE_URL=http://127.0.0.1:5174 E2E_HAND_Y4M="$HAND" E2E_MODEL_VERSION=e2e-synthetic npx playwright test "$@"

echo "==> browser-recorded samples pass the Python training loader"
FULL_RUN=$([ "$#" -eq 0 ] && echo 1 || echo 0)
(cd "$ROOT" && "$PY" - "$DATASET_DIR" "$FULL_RUN" <<'EOF'
import sys
from pathlib import Path
from ai.training.dataset import DEFAULT_VOCAB, load_dataset
from ai.training.features import sample_features
rep = load_dataset(Path(sys.argv[1]), DEFAULT_VOCAB)
if rep.total_files == 0 and sys.argv[2] != "1":
    print("   skipped (no samples recorded in this partial run)")
    sys.exit(0)
assert rep.total_files >= 1, "no samples were recorded"
assert not rep.errors, rep.errors
for s in rep.valid:
    x = sample_features(s)
    assert x.shape == (30, 147) and (x[:, 0].any() or x[:, 66].any()), "no hand features"
print(f"   {len(rep.valid)} browser-recorded sample(s) valid; feature tensor {x.shape}")
EOF
)
echo "E2E passed."
