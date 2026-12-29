#!/usr/bin/env bash
# Evaluate trained runs on the test set, each into its own results/<name>/ (no seed merging).
#
#   bash script/eval_all.sh                                  # every finished runs/<name>/ (except SKIP), + mixture
#   bash script/eval_all.sh lrf_liquid_s0 stft_erb_gru_s0    # only these runs
#   LIMIT=3 bash script/eval_all.sh lrf_liquid_s0            # quick check on 3 test tracks -> results/<name>_lim3/
#
# Options (environment variables):
#   JOBS=N         evaluations running at the same time (default: 5 on macOS, nproc on Linux / Kaggle). Each one is a single-threaded process
#                  (THREADS): one LRF pass is a sequential loop over 8 ms blocks and runs fastest on 1 thread,
#                  so N parallel jobs give ~N times the throughput. Keep N <= physical cores (6 on this Mac).
#   THREADS=1      torch / BLAS threads per evaluation
#   DATA=PATH      MUSDB18-HQ root (the folder with test/); default: dataset.root of configs/musdb.yaml
#   PY=python      interpreter (default: python of the active env, e.g. conda activate lrf-env)
#   LIMIT=N        only the first N test tracks (evaluate.limit); the tag gets _limN
#   FIGS=1         also draw per-track figures + 10 s audio for every test track (tracks/<model>/<track>/: STFT,
#                  waveforms, LRF tau; ~1 GB per model). Results go to results/<name>_figs/, so a model
#                  already evaluated without figures is evaluated again there; the mixture is left out
#   MIXTURE=0      skip the mixture baseline (default: evaluated once, results/mixture/)
#   REPORT=1       also run src/report.py inside each results/<name>/ (default off: one model, no seeds)
#   MLFLOW=1       also log each evaluation as a report/<name> run on MLflow / DagsHub (default off)
#   SKIP="a b"     run names never evaluated (default: lrf_fixed_s1, trained with liquid=true by mistake)
#
# Progress: one line per start / end here; the full output of each evaluation is in results/_logs/<tag>.log
# (tail -f it to watch one). Re-running is safe: a run whose results/<tag>/summary.csv exists is skipped; a
# folder left by a crashed evaluation (no summary.csv) is renamed to <tag>.failed_<time> and evaluated again.
# A failing run does not stop the others. At the end: one table of every evaluated run.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY="${PY:-python}"
if [ -z "${JOBS:-}" ]; then
  if [ "$(uname)" = Darwin ]; then JOBS=5; else JOBS="$(nproc 2>/dev/null || echo 4)"; fi
fi
THREADS="${THREADS:-1}"
LIMIT="${LIMIT:-}"
SKIP="${SKIP:-lrf_fixed_s1}"
LOGS=results/_logs
CLAIMS="$LOGS/.claims.$$"
mkdir -p "$LOGS" "$CLAIMS"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" \
       VECLIB_MAXIMUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"

# runs to evaluate: the arguments, or every runs/<name>/ whose last.pt reached train.steps (slow LRF first, so
# the long jobs start early and the short ones fill the gaps at the end)
NAMES=()
if [ $# -gt 0 ]; then
  NAMES=("$@")
else
  while IFS= read -r n; do [ -n "$n" ] && NAMES+=("$n"); done < <("$PY" - "$SKIP" <<'EOF'
import os, sys, torch
skip = set(sys.argv[1].split())
names = []
for n in sorted(os.listdir("runs")):
    d = os.path.join("runs", n)
    if n in skip or n.startswith("smoke") or not all(os.path.exists(os.path.join(d, f)) for f in ("config.yaml", "best.pt", "last.pt")):
        continue
    ck = torch.load(os.path.join(d, "last.pt"), map_location="cpu", weights_only=False)
    if ck["step"] >= ck["config"]["train"]["steps"]:
        names.append(n)
fast = lambda n: 1 if n.startswith(("stft", "convtasnet")) else 0
print("\n".join(sorted(names, key=lambda n: (fast(n), n))))
EOF
)
fi

SETS=(--set "mlflow.enabled=$([ "${MLFLOW:-0}" = 1 ] && echo true || echo false)")
[ "${FIGS:-0}" = 1 ] || SETS+=(--set "evaluate.figures.tracks=[]")
[ "${REPORT:-0}" = 1 ] || SETS+=(--set "evaluate.report=false")
[ -n "$LIMIT" ] && SETS+=(--set "evaluate.limit=$LIMIT")
if [ -n "${DATA:-}" ]; then
  [ -d "$DATA/test" ] || { echo "DATA=$DATA has no test/ folder" >&2; exit 1; }
  SETS+=(--set "dataset.root=$DATA")
fi
suffix="$([ "${FIGS:-0}" = 1 ] && echo _figs)${LIMIT:+_lim$LIMIT}"

MODELS=()
for n in ${NAMES[@]+"${NAMES[@]}"}; do
  case " $SKIP " in *" $n "*) echo "skip $n (in SKIP)"; continue ;; esac
  MODELS+=("run:$n")
done
[ "${MIXTURE:-1}" = 1 ] && [ "${FIGS:-0}" != 1 ] && MODELS+=("mixture")   # no figures for the mixture
TOTAL=${#MODELS[@]}
echo "── $TOTAL evaluations, $JOBS at a time, $THREADS thread(s) each · logs: $LOGS/<tag>.log"

eval_one() {   # spec -> results/<tag>/; prints one line at start and one at the end
  local spec="$1" tag out start
  tag="${spec#run:}$suffix"
  out="results/$tag"
  if [ -f "$out/summary.csv" ]; then
    echo "   $tag: already done, skipped"; return 0
  fi
  if [ -d "$out" ] && [ -n "$(ls -A "$out")" ]; then
    mv "$out" "$out.failed_$(date +%Y%m%d_%H%M%S)"
  fi
  start=$(date +%s)
  echo "▶  $(date '+%H:%M') $tag"
  if "$PY" src/evaluate.py --models "$spec" --tag "$tag" "${SETS[@]}" > "$LOGS/$tag.log" 2>&1; then
    echo "✓  $(date '+%H:%M') $tag ($(( ($(date +%s) - start) / 60 )) min)"
  else
    echo "✗  $(date '+%H:%M') $tag FAILED, see $LOGS/$tag.log"
  fi
}

worker() {     # takes the next unclaimed model (mkdir is atomic, so two workers never take the same one)
  local spec
  for spec in "${MODELS[@]}"; do
    mkdir "$CLAIMS/${spec#run:}" 2>/dev/null || continue
    eval_one "$spec"
  done
}

trap 'kill 0 2>/dev/null' INT TERM          # Ctrl-C stops every running evaluation
t0=$(date +%s)
for _ in $(seq 1 "$JOBS"); do worker & done
wait
rm -rf "$CLAIMS"
echo "── all done in $(( ($(date +%s) - t0) / 60 )) min"

# one table of every evaluated run: cSDR (median over tracks) per source, avg, and uSDR avg
failed=()
tags=()
for spec in "${MODELS[@]}"; do
  tag="${spec#run:}$suffix"
  if [ -f "results/$tag/summary.csv" ]; then tags+=("$tag"); else failed+=("$tag"); fi
done
"$PY" - ${tags[@]+"${tags[@]}"} <<'EOF'
import csv, os, sys
src = ["vocals", "drums", "bass", "other"]
rows = []
for t in sys.argv[1:]:
    by = {r["source"]: r for r in csv.DictReader(open(os.path.join("results", t, "summary.csv")))}
    if not all(s in by for s in src):
        continue
    c = [float(by[s]["cSDR"]) for s in src]
    u = [float(by[s]["uSDR"]) for s in src]
    rows.append([t] + c + [sum(c) / 4, sum(u) / 4])
if rows:
    rows.sort(key=lambda r: -r[5])
    head = ["run", *src, "cSDR avg", "uSDR avg"]
    print("\n" + f"{head[0]:<26}" + "".join(f"{h:>10}" for h in head[1:]))
    for r in rows:
        print(f"{r[0]:<26}" + "".join(f"{v:>10.2f}" for v in r[1:]))
    with open("results/summary_all.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows([[r[0]] + [round(v, 3) for v in r[1:]] for r in rows])
    print("\n-> results/summary_all.csv")
EOF
[ ${#failed[@]} -eq 0 ] || { echo "not finished / failed: ${failed[*]}"; exit 1; }
