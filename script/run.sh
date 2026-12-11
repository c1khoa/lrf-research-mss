#!/usr/bin/env bash
# One command for a whole training run on Kaggle, Colab or locally: setup, data, then start or resume.
# Run it again in every new session: it continues from the newest last.pt (local runs/ or MLflow / DagsHub)
# and stops at once when the run already reached train.steps. docs/04_kaggle-colab-local.md has the notebook cells.
#
#   bash script/run.sh --model lrf_fixed --seed 1
#   bash script/run.sh --model lrf --seed 2                    # name lrf_liquid_s2 (as the existing runs)
#   bash script/run.sh --model lrf --seed 0 --name lrf_liquid_s0_40k -- --set train.steps=40000
#   bash script/run.sh --model stft_erb_gru --seed 0 --data /path/to/musdb18hq --figures-every 1
#   bash script/run.sh --setup-only        # setup only (same as script/setup_colab.sh / setup_kaggle.sh)
#   bash script/run.sh --platform colab --model lrf --seed 0 --name lrf_liquid_s0   # force the platform
#
# Options: --model M (configs/M.yaml), --seed S, --name NAME (default <model>_s<seed>; lrf -> lrf_liquid_s<seed>),
#          --data PATH (MUSDB18-HQ root; default: Kaggle input / Colab download / configs/musdb.yaml locally),
#          --figures-every N (new runs only, default 5), --platform colab|kaggle|local (default: detected),
#          --setup-only, -- then any extra train.py arguments (e.g. --set k=v).
# Env: DAGSHUB_TOKEN (+ DAGSHUB_USER, default c1khoa) for MLflow; on Colab KAGGLE_USERNAME + KAGGLE_KEY
#      (or KAGGLE_API_TOKEN) to download the dataset. Plain `python src/train.py ...` still works as before.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

. script/_lib.sh

MODEL="" SEED="" NAME="" DATA="" FIG=5 SETUP_ONLY=0 PLATFORM=""
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model)          MODEL="$2"; shift 2 ;;
    --seed)           SEED="$2"; shift 2 ;;
    --name)           NAME="$2"; shift 2 ;;
    --data)           DATA="$2"; shift 2 ;;
    --figures-every)  FIG="$2"; shift 2 ;;
    --setup-only)     SETUP_ONLY=1; shift ;;
    --platform)       PLATFORM="$2"; shift 2 ;;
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

# platform: --platform wins; Colab is checked first (Colab images also have a /kaggle folder) ------------------
if [ -z "$PLATFORM" ]; then
  if [ -n "${COLAB_RELEASE_TAG:-}" ] || python -c "import google.colab" >/dev/null 2>&1; then
    PLATFORM=colab
  elif [ -n "${KAGGLE_KERNEL_RUN_TYPE:-}" ]; then
    PLATFORM=kaggle
  else
    PLATFORM=local
  fi
fi
case "$PLATFORM" in colab|kaggle|local) ;; *) die "--platform must be colab, kaggle or local" ;; esac
if [ "$SETUP_ONLY" = 1 ]; then say "run.sh · $PLATFORM · setup only"; else say "run.sh · $PLATFORM · model $MODEL · seed $SEED · name $NAME"; fi

# setup: packages, GPU, data, MLflow credentials (script/setup_<platform>.sh; local: the current env as is) ----
case "$PLATFORM" in
  colab)  . script/setup_colab.sh;  setup_colab ;;
  kaggle) . script/setup_kaggle.sh; setup_kaggle ;;
  local)  gpu_check; mlflow_env ;;
esac
DATA_SET=()
if [ -n "$DATA" ]; then
  [ -d "$DATA/train" ] || die "dataset not found: $DATA/train does not exist (use --data PATH)"
  DATA_SET=(--set "dataset.root=$DATA")
fi
if [ "$SETUP_ONLY" = 1 ]; then
  mlflow_check
  say "setup done: now Cell 2 (script/run.sh --platform $PLATFORM --model ... --seed ... --name ...)"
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
