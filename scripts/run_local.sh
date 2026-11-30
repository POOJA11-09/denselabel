#!/usr/bin/env bash
# Run DenseLabel WITHOUT Docker (after scripts/setup_lab.sh). SQLite + background jobs in threads;
# the prebuilt frontend (frontend/dist) is served by the API on port 8000.
#   bash scripts/run_local.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ ! -x "$ROOT/.venv/bin/python" ]; then echo "Run scripts/setup_lab.sh first"; exit 1; fi
source "$ROOT/scripts/lab_env.sh"
if [ ! -f frontend/dist/index.html ]; then
  echo "frontend/dist missing - build it with Node >= 18: (cd frontend && npm ci && npm run build)"; exit 1
fi
mkdir -p "$DATA_DIR"
cd backend
alembic upgrade head
echo "Starting on port ${PORT:-8000} ..."
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
