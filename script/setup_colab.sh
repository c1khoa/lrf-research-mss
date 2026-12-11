#!/usr/bin/env bash
# Colab setup (the old notebook's Cell 1, as a script): packages, GPU check, Kaggle credentials, MUSDB18-HQ
# download + unzip into /content/musdb18hq (first session only), MLflow check. Sets DATA when sourced.
#
#   !bash /content/lrf-research-mss/script/setup_colab.sh      # notebook Cell 1
# Env: KAGGLE_USERNAME + KAGGLE_KEY (or KAGGLE_API_TOKEN), DAGSHUB_TOKEN (+ DAGSHUB_USER).

setup_colab() {
  say "setup · colab"
  pip install -q museval mlflow-skinny kaggle
  gpu_check
  df -h /content | tail -1 | sed 's/^/  disk: /'
  if [ -n "${DATA:-}" ] || DATA="$(find_root /content/musdb18hq /content)"; then
    echo "  dataset already here, no download"
  else
    say "downloading MUSDB18-HQ from Kaggle (first session only)"
    if [ -n "${KAGGLE_USERNAME:-}" ] && [ -n "${KAGGLE_KEY:-}" ]; then
      mkdir -p /root/.kaggle
      printf '{"username": "%s", "key": "%s"}\n' "$KAGGLE_USERNAME" "$KAGGLE_KEY" > /root/.kaggle/kaggle.json
      chmod 600 /root/.kaggle/kaggle.json
    elif [ -n "${KAGGLE_API_TOKEN:-}" ]; then
      export KAGGLE_API_TOKEN
    else
      die "set KAGGLE_USERNAME + KAGGLE_KEY (or KAGGLE_API_TOKEN) in Cell 1 to download the dataset"
    fi
    mkdir -p /content/kaggle_data /content/musdb18hq
    kaggle datasets download -d anhkhoacs/musicdb18-hq -p /content/kaggle_data
    ls /content/kaggle_data/*.zip >/dev/null 2>&1 || die "download failed: no zip in /content/kaggle_data"
    say "unzipping into /content/musdb18hq"
    python -c "import glob, zipfile; zipfile.ZipFile(sorted(glob.glob('/content/kaggle_data/*.zip'))[0]).extractall('/content/musdb18hq')"
    rm -f /content/kaggle_data/*.zip
    DATA="$(find_root /content/musdb18hq)" || die "no train/ folder after unzipping: ls /content/musdb18hq"
  fi
  show_data
  mlflow_env
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then       # run directly (notebook Cell 1)
  set -euo pipefail
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
  . script/_lib.sh
  setup_colab
  mlflow_check
  say "setup done: now Cell 2 (script/run.sh --platform colab --model ... --seed ... --name ...)"
fi
