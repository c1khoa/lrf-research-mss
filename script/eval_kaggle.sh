#!/usr/bin/env bash
# Test-set evaluation on Kaggle in one notebook cell (after the usual Cell 1: token + git clone + setup).
# A CPU session is enough (Accelerator: None, so no GPU quota is used); Internet on; Add Input -> musicdb18-hq.
#
#   !bash /kaggle/working/lrf-research-mss/script/eval_kaggle.sh                         # every finished run
#   !bash /kaggle/working/lrf-research-mss/script/eval_kaggle.sh lrf_gru_s0 lrf_k32_s0    # only these runs
#   !LIMIT=2 bash /kaggle/working/lrf-research-mss/script/eval_kaggle.sh stft_erb_gru_s0  # quick check
#
# What it does:
#   1. setup (script/setup_kaggle.sh): packages, MUSDB18-HQ under /kaggle/input, DagsHub credentials
#   2. which runs: the arguments, or every training run on MLflow (tag kind=train) except SKIP and smoke_*;
#      runs already evaluated on MLflow (a FINISHED run "report/<name>") are skipped, so re-running the notebook
#      after a session ended continues where it stopped (REDO=1 evaluates them again)
#   3. downloads each run from MLflow (script/fetch_run.py) and keeps the ones that reached train.steps
#   4. script/eval_all.sh: JOBS evaluations at a time, one thread each; with MLFLOW=1 (default here) every model
#      is logged to DagsHub as soon as it is done (summary.csv, per-track csv, models.csv; no audio), so
#      nothing is lost if the session hits Kaggle's 12 h limit
#   5. /kaggle/working/results_eval.zip (Output tab after "Save Version"): every csv / log / figure of results/
#      and the demo audio of examples/ (10 s of 2 test tracks per model, ~2-3 MB per model); the per-track
#      audio of FIGS=1 (tracks/.../audio/, ~0.7 GB per model) stays out of the zip but is in /kaggle/working
#
# Env: DAGSHUB_TOKEN (+ DAGSHUB_USER) as in Cell 1; JOBS, LIMIT, FIGS, SKIP, MLFLOW, REDO as in eval_all.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
. script/_lib.sh
. script/setup_kaggle.sh
setup_kaggle                                   # sets DATA, exports MLFLOW_TRACKING_USERNAME / _PASSWORD
[ -n "${MLFLOW_TRACKING_PASSWORD:-}" ] || die "DAGSHUB_TOKEN not set: needed to download the runs from DagsHub"

export SKIP="${SKIP:-lrf_fixed_s1}"
LIMIT="${LIMIT:-}"
if [ -n "$LIMIT" ]; then export MLFLOW="${MLFLOW:-0}"; else export MLFLOW="${MLFLOW:-1}"; fi   # no quick checks on DagsHub

# runs to evaluate --------------------------------------------------------------------------------------------
say "runs on MLflow"
NAMES=()
MIX="${MIXTURE:-1}"
while IFS= read -r n; do
  case "$n" in "") ;; "#mixture-done") MIX=0; echo "  mixture: already evaluated on MLflow, skipped" ;; *) NAMES+=("$n") ;; esac
done < <(python - "$SKIP" "${REDO:-0}" "${LIMIT}" "$([ "${FIGS:-0}" = 1 ] && echo _figs)" "$@" <<'PY'
import sys
sys.path.insert(0, "src")
import mlflow
from utils.config import load_config, need
skip, redo, limit, suffix, wanted = set(sys.argv[1].split()), sys.argv[2] == "1", sys.argv[3], sys.argv[4], sys.argv[5:]
cfg = load_config("train")
mlflow.set_tracking_uri(need(cfg, "mlflow.tracking_uri"))
exp = [need(cfg, "mlflow.experiment")]
train, finished = set(), set()
for r in mlflow.search_runs(experiment_names=exp, output_format="list", filter_string="tags.kind = 'train'"):
    n, p, m = r.data.tags.get("run"), r.data.params, r.data.metrics
    if not n:
        continue
    train.add(n)
    if "epoch" in m and "train.steps" in p and m["epoch"] * int(p["train.epoch_steps"]) >= int(p["train.steps"]):
        finished.add(n)
done = set()
if not redo and not limit:          # a quick LIMIT check never counts as done
    for r in mlflow.search_runs(experiment_names=exp, output_format="list", filter_string="tags.kind = 'report'"):
        if r.info.status == "FINISHED":
            done.add(r.data.tags.get("tag"))
if "mixture" in done:
    print("#mixture-done")
names = wanted or sorted(n for n in train if n not in skip and not n.startswith("smoke"))
for n in names:
    if n not in train:
        print(f"  {n}: no training run on MLflow, skipped", file=sys.stderr)
    elif n not in finished:
        print(f"  {n}: still training, skipped", file=sys.stderr)
    elif n + suffix in done:
        print(f"  {n}: already evaluated on MLflow (report/{n}{suffix}), skipped (REDO=1 to redo)", file=sys.stderr)
    else:
        print(n)
PY
)
[ ${#NAMES[@]} -gt 0 ] || { say "nothing to evaluate"; exit 0; }

say "download ${#NAMES[@]} runs from MLflow"
READY=()
for n in "${NAMES[@]}"; do
  state="$(python script/fetch_run.py "$n" 2>&1 | tail -1 || true)"
  if [ "$state" = done ]; then READY+=("$n"); echo "  $n: ready"; else echo "  $n: $state (not finished), skipped"; fi
done
[ ${#READY[@]} -gt 0 ] || { say "no finished run to evaluate"; exit 0; }

# evaluate ----------------------------------------------------------------------------------------------------
say "evaluate ${#READY[@]} runs on the test set"
status=0
DATA="$DATA" MIXTURE="$MIX" bash script/eval_all.sh "${READY[@]}" || status=$?

# results/ without audio, for the Output tab ------------------------------------------------------------------
python - <<'PY' && say "results: /kaggle/working/results_eval.zip"
import os, zipfile
with zipfile.ZipFile("/kaggle/working/results_eval.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for d, _, files in os.walk("results"):
        for f in files:
            path = os.path.join(d, f)
            if not (f.endswith(".wav") and f"{os.sep}tracks{os.sep}" in path):   # per-track audio: too big
                z.write(path)
PY
exit $status
