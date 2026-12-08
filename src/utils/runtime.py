"""Run-level helpers shared by src/train.py and src/evaluate.py: seeding, device choice, logging."""
import csv, os, random, time

import numpy as np, torch
from tqdm import tqdm


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name):
    """'auto' -> cuda if available, else cpu. cuda.device_count() respects CUDA_VISIBLE_DEVICES=""."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.device_count() else "cpu")
    return torch.device(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class RunLog:
    """Console (through tqdm.write, so progress bars stay intact) + log.txt + csv tables in one run directory."""

    def __init__(self, run_dir, width):
        self.dir, self.width = run_dir, width
        os.makedirs(run_dir, exist_ok=True)
        self._txt = open(os.path.join(run_dir, "log.txt"), "a", encoding="utf-8")

    def info(self, msg=""):
        tqdm.write(msg)
        self._txt.write(msg + "\n")
        self._txt.flush()

    def rule(self, title=""):
        self.info(f"── {title} " + "─" * max(0, self.width - 4 - len(title)) if title else "─" * self.width)

    def table(self, rows):
        """[(key, value), ...] -> aligned 'key : value' lines."""
        width = max(len(k) for k, _ in rows)
        for k, v in rows:
            self.info(f"  {k:<{width}} : {v}")

    def csv(self, name, row):
        """Append one row to <run_dir>/<name>.csv, writing the header the first time."""
        path = os.path.join(self.dir, name + ".csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, row.keys())
            if new:
                w.writeheader()
            w.writerow(row)

    def close(self):
        self._txt.close()


class Meter:
    """Running means of named values since the last reset."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum, self.n, self.t0 = {}, 0, time.time()

    def update(self, values):
        for k, v in values.items():
            self.sum[k] = self.sum.get(k, 0.0) + float(v)
        self.n += 1

    def mean(self):
        return {k: v / max(self.n, 1) for k, v in self.sum.items()}

    def seconds_per_step(self):
        return (time.time() - self.t0) / max(self.n, 1)


def fmt_duration(seconds):
    seconds = int(seconds)
    h, m, s = seconds // 3600, seconds // 60 % 60, seconds % 60
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"
