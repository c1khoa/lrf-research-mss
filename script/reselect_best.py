"""Re-pick best.pt of finished runs by a new criterion (default avg = mean SDR over the targets), locally and on
MLflow / DagsHub, in one command.

Only last.pt and best.pt (picked by the old eval.select, vocals) exist, so the new best.pt is whichever of the two
scores higher in valid.csv; the epoch that really scored best may be neither (the gap is printed). Per run:
    1. bring runs/<name>/ up to date from MLflow (script/fetch_run.py)
    2. if last.pt scores higher: best.pt -> best_<old>.pt, last.pt -> best.pt (runs/<name>/)
    3. upload both to checkpoints/ of the same MLflow run, and tag it best_select=<select> (also when best.pt stays)
Runs that have not reached train.steps are skipped: resume them with --set eval.select=avg instead
(src/training/trainer.py recomputes the best on resume), so a live Kaggle session never races this script.

Needs MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD (DagsHub user + token).

    python script/reselect_best.py lrf_liquid_s0 stft_erb_gru_s1 ...       # does everything
    python script/reselect_best.py --dry-run lrf_liquid_s0 ...              # table only, nothing written
    python script/reselect_best.py --no-upload lrf_liquid_s0 ...            # runs/<name>/ only
"""
import argparse, csv, os, shutil, sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "script"))
from utils.config import load_config, need, project_path  # noqa: E402
import fetch_run  # noqa: E402


def score(row, targets, select):
    return sum(float(row[t]) for t in targets) / len(targets) if select == "avg" else float(row[select])


def upload(d, files, select, cfg):
    """Files of runs/<name>/ into checkpoints/ of the run's MLflow run (id from runs/<name>/mlflow_run_id)."""
    import mlflow
    with open(os.path.join(d, "mlflow_run_id")) as f:
        rid = f.read().strip()
    client = mlflow.MlflowClient(need(cfg, "mlflow.tracking_uri"))
    for f in files:
        client.log_artifact(rid, os.path.join(d, f), "checkpoints")
    client.set_tag(rid, "best_select", select)
    return rid


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+")
    p.add_argument("--select", default="avg", help="avg or a target (vocals, drums, ...)")
    p.add_argument("--dry-run", action="store_true", help="print the table, write nothing")
    p.add_argument("--no-upload", action="store_true", help="write runs/<name>/ only, not MLflow")
    a = p.parse_args()
    cfg = load_config("train")
    upload_on = not (a.dry_run or a.no_upload)
    if upload_on and not os.environ.get("MLFLOW_TRACKING_PASSWORD"):
        sys.exit("MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD not set (or use --no-upload / --dry-run)")
    out = project_path(need(cfg, "run.out"))
    report = []
    for name in a.names:
        print(f"── {name}")
        d = os.path.join(out, name)
        fetch_run.main(name)                          # newest of runs/<name> and MLflow (local copies go stale)
        if not os.path.exists(os.path.join(d, "last.pt")):
            report.append(f"{name:<24}no last.pt locally or on MLflow: skipped")
            continue
        run_cfg = load_config(os.path.join(d, "config.yaml"))
        targets = list(need(run_cfg, "dataloader.targets"))
        with open(os.path.join(d, "valid.csv"), newline="") as f:
            rows = {int(r["step"]): score(r, targets, a.select) for r in csv.DictReader(f)}
        ck = {k: torch.load(os.path.join(d, k + ".pt"), map_location="cpu", weights_only=False)
              for k in ("best", "last") if os.path.exists(os.path.join(d, k + ".pt"))}
        at = {k: int(c["step"]) for k, c in ck.items()}
        steps = int(need(ck["last"]["config"], "train.steps"))
        if at["last"] < steps:
            report.append(f"{name:<24}still training ({at['last']}/{steps}): skipped, resume with "
                          f"--set eval.select={a.select}")
            continue
        missing = sorted(s for s in at.values() if s not in rows)
        if missing:
            report.append(f"{name:<24}valid.csv has no row for step {missing}: skipped")
            continue
        old = ck.get("best", ck["last"]).get("select", "vocals")
        top = max(rows, key=rows.get)
        pick = "last" if "best" not in at or rows[at["last"]] > rows[at["best"]] else "best"
        cell = lambda k: f"{at[k]//1000}k {rows[at[k]]:.3f}" if k in at else "-"
        action = "keep best.pt" if pick == "best" else "best.pt <- last.pt"
        if not a.dry_run:
            files = []
            if pick == "last":
                if "best" in at:
                    shutil.copy(os.path.join(d, "best.pt"), os.path.join(d, f"best_{old}.pt"))
                    files.append(f"best_{old}.pt")
                c = ck["last"]
                c["best"], c["select"] = rows[at["last"]], a.select
                torch.save(c, os.path.join(d, "best.pt"))
                files.append("best.pt")
            if upload_on:
                upload(d, files, a.select, cfg)
                action += f" · MLflow: {', '.join(files) or 'tag only'}"
        report.append(f"{name:<24}{cell('best'):>14}{cell('last'):>14}{f'{top//1000}k {rows[top]:.3f}':>14}"
                      f"{rows[top] - rows[at[pick]]:>7.3f}  {action}")
    print(f"\n{'run':<24}{'best.pt':>14}{'last.pt':>14}{'true best':>14}{'gap':>7}  action ({a.select})")
    print("\n".join(report))
    if a.dry_run:
        print("dry run: nothing written")


if __name__ == "__main__":
    main()
