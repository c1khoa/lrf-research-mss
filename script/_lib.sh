# Shared helpers for script/run.sh, script/setup_colab.sh, script/setup_kaggle.sh (sourced, not run).

say()  { printf '\033[1m── %s\033[0m\n' "$*"; }
warn() { printf '\033[33m! %s\033[0m\n' "$*"; }
die()  { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

# MUSDB18-HQ root = the folder with train/ (and val/, test/). The Kaggle zip holds musdb18hq/, so depending on
# where it was unzipped the root is .../musdb18hq or .../musdb18hq/musdb18hq: look for train/ in both.
find_root() {
  local d
  for d in "$@"; do
    [ -d "$d/train" ] && { echo "$d"; return 0; }
    [ -d "$d/musdb18hq/train" ] && { echo "$d/musdb18hq"; return 0; }
  done
  return 1
}

gpu_check() {
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    nvidia-smi -L
  else
    warn "NO GPU: training would run on CPU (Colab: Runtime -> Change runtime type -> GPU; Kaggle: Accelerator GPU)"
  fi
}

# DAGSHUB_TOKEN (+ DAGSHUB_USER) -> the MLflow credentials train.py reads
mlflow_env() {
  if [ -n "${DAGSHUB_TOKEN:-}" ]; then
    export MLFLOW_TRACKING_USERNAME="${DAGSHUB_USER:-c1khoa}"
    export MLFLOW_TRACKING_PASSWORD="$DAGSHUB_TOKEN"
  elif [ -z "${MLFLOW_TRACKING_PASSWORD:-}" ]; then
    warn "DAGSHUB_TOKEN not set: no MLflow tracking, and no resume from DagsHub in a new session"
  fi
}

mlflow_check() {
  [ -n "${MLFLOW_TRACKING_PASSWORD:-}" ] || return 0
  python - <<'PY' || warn "MLflow check failed: wrong token, or no internet"
import sys
sys.path.insert(0, "src")
import mlflow
from utils.config import load_config, need
mlflow.set_tracking_uri(need(load_config("train"), "mlflow.tracking_uri"))
print("  mlflow experiments:", [e.name for e in mlflow.search_experiments()])
PY
}

show_data() {
  echo "  data: $DATA"
  echo "  contents: $(ls "$DATA" | tr '\n' ' ')"
  du -sh "$DATA" 2>/dev/null | sed 's/^/  size: /' || true
}
