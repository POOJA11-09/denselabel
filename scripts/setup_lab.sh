#!/usr/bin/env bash
# One-time setup on a lab machine WITHOUT Docker (JupyterHub / plain Linux with an NVIDIA GPU).
#   bash scripts/setup_lab.sh
# Creates .venv, installs PyTorch for your GPU and all requirements, checks the GPU and prints
# the URL to open the app. Takes 5-15 minutes (PyTorch is ~3 GB).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# Blackwell GPUs (RTX 50xx / RTX PRO 6000) need CUDA >= 12.8 wheels; cu128 also works on older GPUs.
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

echo "== 1/4 virtual environment (.venv)"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv || { echo "python3 -m venv failed - try: python3 -m pip install --user virtualenv && python3 -m virtualenv .venv"; exit 1; }
fi
PY="$ROOT/.venv/bin/python"
"$PY" -m pip install -q --upgrade pip wheel

echo "== 2/4 PyTorch from $TORCH_INDEX_URL"
"$PY" -m pip install -q torch torchvision --index-url "$TORCH_INDEX_URL"

echo "== 3/4 requirements"
"$PY" -m pip install -q -r backend/requirements-lab.txt

echo "== 4/4 checks"
"$PY" - <<'PYEOF'
import torch, transformers, sys
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)
if not torch.cuda.is_available():
    print("WARNING: CUDA not available to PyTorch - the app will run on CPU (no SAM 3 by default).")
else:
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    x = torch.randn(2048, 2048, device="cuda")
    y = (x @ x).sum().item()  # fails here if the wheel does not support this GPU
    free, total = torch.cuda.mem_get_info()
    print(f"GPU OK: {name}, compute capability {cap}, free {free/2**30:.0f} / {total/2**30:.0f} GB")
from transformers import Sam3Model, Sam2Model  # noqa: F401
print("SAM 2 / SAM 3 classes available in transformers")
PYEOF
(cd backend && "$PY" -m pytest -q 2>&1 | tail -15) || echo "!! some tests failed - send the lines above"

mkdir -p data/appdata data/hf data/results
SHM=$(df -m /dev/shm 2>/dev/null | awk 'NR==2{print $2}')
echo "shared memory /dev/shm: ${SHM:-?} MB (training uses WORKERS=0 data loading by default)"
echo
echo "Setup finished. Next:"
echo "  1. put your token into .env  (cp .env.example .env; edit HF_TOKEN=...)"
echo "  2. source scripts/lab_env.sh && python backend/download_models.py"
echo "  3. bash scripts/run_local.sh      (keep this terminal open)"
if [ -n "${JUPYTERHUB_SERVICE_PREFIX:-}" ]; then
  echo "  4. open in the browser:  <your hub address>${JUPYTERHUB_SERVICE_PREFIX}proxy/8000/"
  "$PY" - 2>/dev/null <<'PYEOF' || true
import importlib.util, subprocess, sys
ok = subprocess.run(["python3", "-c", "import jupyter_server_proxy"], capture_output=True).returncode == 0
print("     jupyter-server-proxy:", "installed" if ok else "NOT FOUND -> run: python3 -m pip install --user jupyter-server-proxy, then restart your Jupyter server (Hub Control Panel -> Stop / Start)")
PYEOF
else
  echo "  4. open http://localhost:8000"
fi
