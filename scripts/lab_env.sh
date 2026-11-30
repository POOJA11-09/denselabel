# Source this in every new lab terminal:   source scripts/lab_env.sh
# Activates .venv and sets the paths used by run_local.sh and the eval scripts.
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_ROOT/.venv/bin/activate"
set -a; [ -f "$_ROOT/.env" ] && . "$_ROOT/.env"; set +a
export DATA_DIR="$_ROOT/data/appdata"
export DATABASE_URL="sqlite:///$_ROOT/data/appdata/denselabel.db"
export HF_HOME="$_ROOT/data/hf"
export TORCH_HOME="$_ROOT/data/torch"
export JOBS_MODE=thread
export STATIC_DIR="$_ROOT/frontend/dist"
export DATA="$_ROOT/data"            # used by eval/reproduce.sh
mkdir -p "$_ROOT/data/results" "$_ROOT/data/appdata"
export WORKERS="${WORKERS:-0}"        # DataLoader workers (0 = safe in containers with small /dev/shm)
export SAM3_MODE="${SAM3_MODE:-auto}"
cd "$_ROOT"
echo "DenseLabel environment active ($(python --version), data in $DATA)"
