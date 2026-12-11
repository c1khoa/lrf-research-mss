#!/usr/bin/env bash
# Kaggle setup: packages, GPU check, finds MUSDB18-HQ under /kaggle/input (Add Input -> anhkhoacs/musicdb18-hq),
# MLflow check. Sets DATA when sourced.
#
#   !bash /kaggle/working/lrf-research-mss/script/setup_kaggle.sh     # notebook Cell 1
# Env: DAGSHUB_TOKEN (+ DAGSHUB_USER).

setup_kaggle() {
  say "setup · kaggle"
  pip install -q museval mlflow-skinny
  gpu_check
  [ -n "${DATA:-}" ] || DATA="$(find_root /kaggle/input/datasets/anhkhoacs/musicdb18-hq /kaggle/input/musicdb18-hq \
          $(find /kaggle/input -maxdepth 5 -type d -name train -printf '%h\n' 2>/dev/null))" \
    || die "MUSDB18-HQ not found under /kaggle/input: Add Input -> dataset anhkhoacs/musicdb18-hq"
  show_data
  mlflow_env
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then       # run directly (notebook Cell 1)
  set -euo pipefail
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
  . script/_lib.sh
  setup_kaggle
  mlflow_check
  say "setup done: now Cell 2 (script/run.sh --platform kaggle --model ... --seed ... --name ...)"
fi
