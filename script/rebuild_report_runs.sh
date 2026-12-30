#!/usr/bin/env bash
# Rebuild the report/* MLflow runs that still carry the old per-model keys <metric>/<model>/<source>
# (cSDR/run_lrf_liquid_s0/vocals ...): MLflow cannot delete a metric, so each such run is copied to a new run
# with the same name, tags, params, times and artifacts but only the model-free keys
# eval_<split>/<metric>/<source|avg>, then the old run is deleted (soft delete: DagsHub "Deleted" runs,
# restorable). Afterwards the cSDR/run_* ... chart sections disappear and eval_<split>/* compares every model.
#
#   bash script/rebuild_report_runs.sh            # dry run: list what would be rebuilt, change nothing
#   bash script/rebuild_report_runs.sh --apply    # do it
#
# Safe to re-run: runs with only new keys are skipped; if a previous run stopped between "copy" and "delete",
# the existing copy (tag rebuilt_from=<old run id>) is reused instead of making a second one.
# Credentials: DAGSHUB_TOKEN from the environment or .env (never printed). Python: $PY, default python.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source script/_lib.sh

if [ -z "${DAGSHUB_TOKEN:-}" ] && [ -f .env ]; then
  DAGSHUB_TOKEN="$(grep -E '^DAGSHUB_TOKEN=' .env | head -1 | cut -d= -f2- | tr -d '"'"'"'\r')"
fi
[ -n "${DAGSHUB_TOKEN:-}" ] || die "DAGSHUB_TOKEN not set (environment or .env)"
mlflow_env
export MLFLOW_DISABLE_AGENT_HINT=1

"${PY:-python}" - "${1:-}" <<'PY'
import os, sys, tempfile
import numpy as np
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

sys.path.insert(0, "src")
from utils.config import load_config, need

apply = sys.argv[1] == "--apply"
if sys.argv[1] not in ("", "--apply"):
    sys.exit(f"unknown option {sys.argv[1]!r} (use --apply, or nothing for a dry run)")
KEYS = ("cSDR", "SIR", "SAR", "uSDR")
c = MlflowClient(need(load_config("train"), "mlflow.tracking_uri"))
exp = c.get_experiment_by_name(need(load_config("train"), "mlflow.experiment")).experiment_id
runs = c.search_runs([exp], "tags.kind = 'report'", max_results=1000)
copies = {r.data.tags["rebuilt_from"]: r for r in runs if "rebuilt_from" in r.data.tags}


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


todo = 0
for r in sorted(runs, key=lambda r: r.info.run_name):
    old = {k: v for k, v in r.data.metrics.items() if k.split("/")[0] in KEYS and k.count("/") == 2}
    if not old:
        continue                                                     # already model-free (new or rebuilt)
    models = sorted({k.split("/")[1] for k in old})
    name = r.info.run_name
    if len(models) != 1:
        print(f"  skip {name}: {len(models)} models in one run {models} (re-evaluate it instead)")
        continue
    todo += 1
    split = r.data.params.get("evaluate.split", "test")
    new = {f"eval_{split}/{k.split('/')[0]}/{k.split('/')[2]}": v for k, v in old.items()}
    for m in KEYS:
        new[f"eval_{split}/{m}/avg"] = float(np.mean([v for k, v in old.items() if k.startswith(m + "/")]))
    print(f"  {name:32s} {models[0]:30s} cSDR avg {new[f'eval_{split}/cSDR/avg']:6.3f}  "
          f"{len(old)} old keys -> {len(new)} new" + ("" if apply else "  (dry run)"))
    if not apply:
        continue

    if r.info.run_id in copies:                                      # copy made by an interrupted earlier run
        nid = copies[r.info.run_id].info.run_id
        print(f"    copy exists ({nid[:8]}), only deleting the old run")
    else:
        tags = {k: v for k, v in r.data.tags.items() if k != "mlflow.runName"}
        tags.update({"model": models[0].replace("run_", "run:", 1), "rebuilt_from": r.info.run_id})
        n = c.create_run(exp, start_time=r.info.start_time, tags=tags, run_name=name)
        nid = n.info.run_id
        for ps in chunks([Param(k, v) for k, v in r.data.params.items()], 100):
            c.log_batch(nid, params=ps)
        ts = r.info.end_time or r.info.start_time
        c.log_batch(nid, metrics=[Metric(k, float(v), ts, 0) for k, v in new.items()])
        with tempfile.TemporaryDirectory() as d:
            c.download_artifacts(r.info.run_id, "", d)
            files = sum(len(f) for _, _, f in os.walk(d))
            if files:
                c.log_artifacts(nid, d)
        c.set_terminated(nid, r.info.status, end_time=r.info.end_time)
        got = c.get_run(nid)
        if set(got.data.metrics) != set(new):
            sys.exit(f"    ✗ copy {nid} of {name} has metrics {sorted(got.data.metrics)}: old run kept, stopping")
        print(f"    copied -> {nid[:8]} ({len(new)} metrics, {len(r.data.params)} params, {files} files)")
    c.delete_run(r.info.run_id)
    print(f"    deleted old {r.info.run_id[:8]} (restorable from the Deleted runs)")

print(f"── {todo} run(s) with old keys" + ("" if apply else "; nothing changed (add --apply to rebuild them)"))
PY
