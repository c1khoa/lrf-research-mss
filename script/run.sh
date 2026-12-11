#!/usr/bin/env bash
# One command for a whole training run on Kaggle, Colab or locally: setup, data, then start or resume.
# Run it again in every new session: it continues from the newest last.pt (local runs/ or MLflow / DagsHub)
# and stops at once when the run already reached train.steps. docs/04_kaggle-colab-local.md has the notebook cells.
#
#   bash script/run.sh --model lrf_fixed --seed 1
#   bash script/run.sh --model lrf --seed 2                    # name lrf_liquid_s2 (as the existing runs)
#   bash script/run.sh --model lrf --seed 0 --name lrf_liquid_s0_40k -- --set train.steps=40000
#   bash script/run.sh --model stft_erb_gru --seed 0 --data /path/to/musdb18hq --figures-every 1
#   bash script/run.sh --setup-only        # notebook Cell 1: packages, dataset, path and MLflow checks, no training
#
# Options: --model M (configs/M.yaml), --seed S, --name NAME (default <model>_s<seed>; lrf -> lrf_liquid_s<seed>),
#          --data PATH (MUSDB18-HQ root; default: Kaggle input / Colab download / configs/musdb.yaml locally),
#          --figures-every N (new runs only, default 5), -- then any extra train.py arguments (e.g. --set k=v).
# Env: DAGSHUB_TOKEN (+ DAGSHUB_USER, default c1khoa) for MLflow; on Colab KAGGLE_USERNAME + KAGGLE_KEY
#      (or KAGGLE_API_TOKEN) to download the dataset. Plain `python src/train.py ...` still works as before.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

say()  { printf '\033[1m── %s\033[0m\n' "$*"; }
warn() { printf '\033[33m! %s\033[0m\n' "$*"; }
die()  { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

MODEL="" SEED="" NAME="" DATA="" FIG=5 SETUP_ONLY=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model)          MODEL="$2"; shift 2 ;;
    --seed)           SEED="$2"; shift 2 ;;
    --name)           NAME="$2"; shift 2 ;;
    --data)           DATA="$2"; shift 2 ;;
    --figures-every)  FIG="$2"; shift 2 ;;
    --setup-only)     SETUP_ONLY=1; shift ;;
    --)               shift; EXTRA=("$@"); break ;;
    -h|--help)        sed -n '2,17p' "$0"; exit 0 ;;
    *)                die "unknown option: $1 (see --help)" ;;
  esac
done
if [ "$SETUP_ONLY" = 0 ]; then
  [ -n "$MODEL" ] || die "--model is required (a file in configs/, e.g. lrf, lrf_fixed, stft_erb_gru)"
  [ -n "$SEED" ]  || die "--seed is required"
  [ -f "configs/$MODEL.yaml" ] || die "configs/$MODEL.yaml not found"
  if [ -z "$NAME" ]; then
    if [ "$MODEL" = lrf ]; then NAME="lrf_liquid_s$SEED"; else NAME="${MODEL}_s$SEED"; fi
  fi
fi

# platform ----------------------------------------------------------------------------------------------------
if [ -d /kaggle/input ]; then
  PLATFORM=kaggle
elif [ -d /content ] && { [ -n "${COLAB_RELEASE_TAG:-}" ] || python -c "import google.colab" >/dev/null 2>&1; }; then
  PLATFORM=colab
else
  PLATFORM=local
fi
if [ "$SETUP_ONLY" = 1 ]; then say "run.sh · $PLATFORM · setup only"; else say "run.sh · $PLATFORM · model $MODEL · seed $SEED · name $NAME"; fi
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || warn "no nvidia-smi: training on CPU / MPS"

# packages (local: use the current env as is) ----------------------------------------------------------------
case "$PLATFORM" in
  kaggle) pip install -q museval mlflow-skinny ;;
  colab)  pip install -q museval mlflow-skinny kaggle ;;
esac

# data -------------------------------------------------------------------------------------------------------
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
if [ -z "$DATA" ]; then
  case "$PLATFORM" in
    kaggle)
      DATA="$(find_root /kaggle/input/datasets/anhkhoacs/musicdb18-hq /kaggle/input/musicdb18-hq \
              $(find /kaggle/input -maxdepth 5 -type d -name train -printf '%h\n' 2>/dev/null))" \
        || die "MUSDB18-HQ not found under /kaggle/input: Add Input -> dataset anhkhoacs/musicdb18-hq" ;;
    colab)
      if ! DATA="$(find_root /content/musdb18hq /content)"; then
        say "downloading MUSDB18-HQ from Kaggle (first session only)"
        if [ -n "${KAGGLE_USERNAME:-}" ] && [ -n "${KAGGLE_KEY:-}" ]; then
          mkdir -p ~/.kaggle
          printf '{"username": "%s", "key": "%s"}\n' "$KAGGLE_USERNAME" "$KAGGLE_KEY" > ~/.kaggle/kaggle.json
          chmod 600 ~/.kaggle/kaggle.json
        elif [ -z "${KAGGLE_API_TOKEN:-}" ]; then
          die "set KAGGLE_USERNAME + KAGGLE_KEY (or KAGGLE_API_TOKEN) to download the dataset"
        fi
        [ -n "${KAGGLE_API_TOKEN:-}" ] && export KAGGLE_API_TOKEN
        df -h /content | tail -1
        mkdir -p /content/kaggle_data /content/musdb18hq
        kaggle datasets download -d anhkhoacs/musicdb18-hq -p /content/kaggle_data
        ls /content/kaggle_data/*.zip >/dev/null 2>&1 || die "download failed: no zip in /content/kaggle_data"
        say "unzipping"
        unzip -q -o /content/kaggle_data/*.zip -d /content/musdb18hq      # same layout as the old notebook
        rm -f /content/kaggle_data/*.zip
        DATA="$(find_root /content/musdb18hq /content)" || die "no train/ folder after unzipping, see ls /content/musdb18hq"
      fi ;;
  esac
fi
DATA_SET=()
if [ -n "$DATA" ]; then
  [ -d "$DATA/train" ] || die "dataset not found: $DATA/train does not exist (use --data PATH)"
  DATA_SET=(--set "dataset.root=$DATA")
  echo "  data: $DATA  ($(ls "$DATA" | tr '\n' ' '))"
  [ "$SETUP_ONLY" = 1 ] && du -sh "$DATA" 2>/dev/null || true
fi

# MLflow / DagsHub -------------------------------------------------------------------------------------------
if [ -n "${DAGSHUB_TOKEN:-}" ]; then
  export MLFLOW_TRACKING_USERNAME="${DAGSHUB_USER:-c1khoa}"
  export MLFLOW_TRACKING_PASSWORD="$DAGSHUB_TOKEN"
elif [ -z "${MLFLOW_TRACKING_PASSWORD:-}" ]; then
  warn "DAGSHUB_TOKEN not set: no MLflow tracking, and no resume from DagsHub in a new session"
fi
if [ -n "${MLFLOW_TRACKING_PASSWORD:-}" ] && [ "$SETUP_ONLY" = 1 ]; then
  python - <<'PY' || warn "MLflow check failed: wrong token, or no internet"
import os, sys
sys.path.insert(0, "src")
import mlflow
from utils.config import load_config, need
mlflow.set_tracking_uri(need(load_config("train"), "mlflow.tracking_uri"))
print("  mlflow experiments:", [e.name for e in mlflow.search_experiments()])
PY
fi
if [ "$SETUP_ONLY" = 1 ]; then
  say "setup done: now run Cell 2 (script/run.sh --model ... --seed ...)"
  exit 0
fi

# start, resume or stop --------------------------------------------------------------------------------------
OUT="" STEPS=""
for a in ${EXTRA[@]+"${EXTRA[@]}"}; do
  case "$a" in run.out=*) OUT="${a#run.out=}" ;; train.steps=*) STEPS="${a#train.steps=}" ;; esac
done
say "checkpoint"
STATE="$(python script/fetch_run.py "$NAME" "$OUT" "$STEPS" | tee /dev/stderr | tail -1)"
case "$STATE" in
  done)
    say "$NAME already finished: nothing to do"; exit 0 ;;
  resume)
    say "resuming $NAME"
    python src/train.py --name "$NAME" --resume ${DATA_SET[@]+"${DATA_SET[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} ;;
  new)
    say "new run $NAME"
    python src/train.py --model "$MODEL" --name "$NAME" --seed "$SEED" ${DATA_SET[@]+"${DATA_SET[@]}"} \
      --set "eval.figures.every=$FIG" ${EXTRA[@]+"${EXTRA[@]}"} ;;
  *) die "script/fetch_run.py printed '$STATE'" ;;
esac
say "$NAME: done"
