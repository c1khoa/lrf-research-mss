"""Train a model with the shared recipe. Run from the project root (docs/03_training.md):

    python src/train.py --model lrf --name lrf_liquid_s0
    python src/train.py --model lrf --name lrf_fixed_s1 --seed 1 --set model.liquid=false
    python src/train.py --model lrf --name smoke --set train.steps=20 --set train.epoch_steps=10 --set eval.limit=2
    python src/train.py --name lrf_liquid_s0 --resume                   # continue from runs/<name>/last.pt

Config = configs/musdb.yaml + configs/train.yaml + configs/<model>.yaml, then every --set (a key that must
already exist). The merged result is saved as runs/<name>/config.yaml; --resume reloads that file.
"""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # src/

from training.trainer import Trainer  # noqa: E402
from utils.config import load_config, load_run_config, merge, need, parse_sets, project_path, save_config  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a source separation model (configs/train.yaml).",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--model", help="configs/<model>.yaml and src/models/<model>.py (not needed with --resume)")
    p.add_argument("--name", required=True, help="run name: outputs go to <run.out>/<name>/")
    p.add_argument("--seed", type=int, help="shortcut for --set run.seed=N")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config key, e.g. --set train.steps=2000 (repeatable)")
    p.add_argument("--resume", action="store_true", help="continue runs/<name>/last.pt with its saved config")
    return p.parse_args(argv)


def run_config(a):
    sets = a.set + ([f"run.seed={a.seed}"] if a.seed is not None else [])
    if not a.resume:
        if not a.model:
            sys.exit("--model is required for a new run")
        return load_run_config(["musdb", "train", a.model], sets), sets
    # resume: the run's own config, plus explicit changes (e.g. more steps)
    out = project_path(need(merge(load_config("train"), parse_sets(sets)), "run.out"))
    saved = os.path.join(out, a.name, "config.yaml")
    if not os.path.exists(saved):
        sys.exit(f"--resume: {saved} not found")
    return merge(load_config(saved), parse_sets(sets)), sets


def main(argv=None):
    a = parse_args(argv)
    cfg, sets = run_config(a)
    run_dir = os.path.join(project_path(need(cfg, "run.out")), a.name)
    last = os.path.join(run_dir, "last.pt")

    if a.resume and not os.path.exists(last):
        sys.exit(f"--resume: {last} not found")
    if not a.resume and os.path.exists(run_dir) and os.listdir(run_dir):
        sys.exit(f"{run_dir} already exists: pick another --name, or add --resume to continue it")

    trainer = Trainer(cfg, run_dir)
    if a.resume:
        trainer.resume(last)
        if sets:
            trainer.log.info(f"overrides on resume: {' '.join(sets)}")
    save_config(cfg, os.path.join(run_dir, "config.yaml"))
    trainer.fit()


if __name__ == "__main__":  # required: DataLoader workers re-import this file under 'spawn' (macOS, Windows)
    main()
