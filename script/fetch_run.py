"""Pick where a run continues from, for script/run.sh: the newest of runs/<name>/last.pt (local or from git) and
the checkpoint of the same run on MLflow / DagsHub (configs/train.yaml: mlflow).

    python script/fetch_run.py <name> [run.out] [train.steps]   # last line printed: new | resume | done
        run.out, train.steps: the same overrides as train.py --set (empty = the run's own / configs value)

new     nothing anywhere: start the run
resume  runs/<name>/ holds the newest last.pt (downloaded from MLflow if that one is newer) + mlflow_run_id
done    the newest last.pt already reached train.steps
"""
import os, shutil, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from utils.config import load_config, need, project_path  # noqa: E402

FILES = ["config.yaml", "log.txt", "train.csv", "valid.csv", "checkpoints/last.pt", "checkpoints/best.pt"]


def step_of(path):
    if not os.path.exists(path):
        return -1
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return int(ck["step"]), int(need(ck["config"], "train.steps"))


def remote(name, cfg, tmp):
    """Download the newest MLflow run tagged run=<name>, kind=train, into tmp; its run id, or None."""
    if not os.environ.get("MLFLOW_TRACKING_PASSWORD"):
        print("  mlflow: no credentials, local checkpoint only")
        return None
    try:
        import mlflow
        mlflow.set_tracking_uri(need(cfg, "mlflow.tracking_uri"))
        runs = mlflow.search_runs(experiment_names=[need(cfg, "mlflow.experiment")],
                                  filter_string=f"tags.run = '{name}' and tags.kind = 'train'",
                                  order_by=["attributes.start_time DESC"], max_results=1, output_format="list")
        if not runs:
            return None
        rid = runs[0].info.run_id
        os.makedirs(tmp, exist_ok=True)
        for f in FILES:
            try:
                shutil.copy(mlflow.artifacts.download_artifacts(run_id=rid, artifact_path=f), tmp)
            except Exception as e:  # noqa: BLE001 -- best.pt may be missing, keep going
                print(f"  mlflow: {f} not downloaded ({type(e).__name__})")
        return rid
    except Exception as e:  # noqa: BLE001 -- no network / bad token: fall back to the local checkpoint
        print(f"  mlflow: lookup failed ({type(e).__name__}: {str(e).splitlines()[0][:120]})")
        return None


def main(name, out=None, steps=None):
    cfg = load_config("train")
    run_dir = os.path.join(project_path(out or need(cfg, "run.out")), name)
    tmp = run_dir + ".remote"
    shutil.rmtree(tmp, ignore_errors=True)
    rid = remote(name, cfg, tmp)
    loc, rem = step_of(os.path.join(run_dir, "last.pt")), step_of(os.path.join(tmp, "last.pt"))
    print(f"  checkpoint: local step {loc[0] if loc != -1 else '-'}, mlflow step {rem[0] if rem != -1 else '-'}")
    if rem != -1 and (loc == -1 or rem[0] > loc[0]):
        os.makedirs(run_dir, exist_ok=True)
        for f in os.listdir(tmp):
            shutil.copy(os.path.join(tmp, f), run_dir)
        loc = rem
    if rid and os.path.exists(os.path.join(run_dir, "last.pt")):
        with open(os.path.join(run_dir, "mlflow_run_id"), "w") as f:      # --resume logs into the same run
            f.write(rid)
    shutil.rmtree(tmp, ignore_errors=True)
    if loc == -1:
        print("new")
    elif loc[0] >= (int(steps) if steps else loc[1]):
        print("done")
    else:
        print("resume")


if __name__ == "__main__":
    a = sys.argv[1:] + ["", ""]
    main(a[0], a[1] or None, a[2] or None)
