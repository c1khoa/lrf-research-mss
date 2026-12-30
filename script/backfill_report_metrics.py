"""Add model-free keys eval_<split>/<metric>/<source|avg> to existing report/* MLflow runs that only have the old
<metric>/<model>/<source> keys (so one chart compares every model). Additive: old keys stay (MLflow cannot
delete metrics). Credentials: MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD.

    python script/backfill_report_metrics.py [--dry]
"""
import sys
import mlflow
import numpy as np

URI, EXP = "https://dagshub.com/c1khoa/LRF-Research-MSS.mlflow", "lrf-mss"
KEYS = ("cSDR", "SIR", "SAR", "uSDR")
dry = "--dry" in sys.argv
c = mlflow.MlflowClient(URI)
exp = c.get_experiment_by_name(EXP).experiment_id
for r in c.search_runs([exp], "tags.kind = 'report'", max_results=500):
    split = r.data.params.get("evaluate.split", "test")
    old = {k: v for k, v in r.data.metrics.items() if k.split("/")[0] in KEYS and k.count("/") == 2}
    models = sorted({k.split("/")[1] for k in old})
    if len(models) != 1:
        print(f"skip {r.info.run_name}: {len(models)} models in one run ({models})")
        continue
    new = {f"eval_{split}/{k.split('/')[0]}/{k.split('/')[2]}": v for k, v in old.items()}
    for m in KEYS:
        vals = [v for k, v in old.items() if k.startswith(m + "/")]
        new[f"eval_{split}/{m}/avg"] = float(np.mean(vals))
    print(r.info.run_name, split, models[0], f"cSDR avg {new[f'eval_{split}/cSDR/avg']:.3f}", "(dry)" if dry else "")
    if not dry:
        for k, v in new.items():
            c.log_metric(r.info.run_id, k, v, step=0)
        c.set_tag(r.info.run_id, "model", models[0].replace("run_", "run:", 1))
