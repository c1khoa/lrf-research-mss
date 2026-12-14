"""One training run of any registered model with the shared recipe (configs/train.yaml, docs/03).

Per run directory runs/<name>/:
    config.yaml        the full merged config (musdb + train + model + --set)
    log.txt            everything printed to the console
    train.csv          every `log.every` steps: mean loss terms, grad norm, lr, s/step
    valid.csv          every epoch: SDR per target and of the mixture (sum of estimates vs input)
    last.pt / best.pt  model + optimizer + step/epoch + RNG states; best by eval.select (a target, or avg =
                       mean SDR over the targets, mixture excluded)
    nonfinite_<k>.pt   the first batches whose gradient was not finite (skipped)
    mlflow_run_id      the MLflow run of this run (configs/train.yaml: mlflow); --resume logs into the same one

MLflow: params = the flattened config; tags kind=train, model, seed, params; metrics train/* every log.every steps
and valid/* every epoch; artifacts config.yaml, logs and csv, figures/epoch_<k> and figures/final_best
(mlflow.upload_ext files only)
and checkpoints/ (mlflow.checkpoints), uploaded after every epoch so a killed session loses nothing.

Resuming continues exactly where last.pt stopped: Adam state, step, epoch, best score and RNG states are
restored, and the data of every epoch is fixed by (seed, epoch, idx) (src/data/dataset.py).
"""
import csv, math, os, random, time

import numpy as np, torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import RemixDataset, TrackDataset, worker_init
from evaluation.figures import TrackFigure
from evaluation.metrics import sdr
from evaluation.separate import separate, traceable
from models import build, estimates
from training.losses import SeparationLoss
from utils.config import need
from utils.runtime import Meter, RunLog, count_params, fmt_duration, pick_device, seed_everything
from utils.tracking import Tracker, flatten


class _Postfix:
    """tqdm puts ', ' in front of a str postfix; any other object is formatted as is."""

    def __init__(self, text):
        self.text = text

    def __format__(self, spec):
        return self.text


class Trainer:
    def __init__(self, cfg, run_dir):
        self.cfg, self.dir = cfg, run_dir
        self.log = RunLog(run_dir, int(need(cfg, "log.width")))
        self.seed = int(need(cfg, "run.seed"))
        seed_everything(self.seed)
        self.device = pick_device(need(cfg, "run.device"))

        # model, loss, optimizer
        self.model = build(cfg).to(self.device)
        self.loss = SeparationLoss(cfg).to(self.device)
        self.lr, self.lr_floor = float(need(cfg, "optim.lr")), float(need(cfg, "optim.lr_floor"))
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=tuple(need(cfg, "optim.betas")),
                                    eps=float(need(cfg, "optim.eps")),
                                    weight_decay=float(need(cfg, "optim.weight_decay")))

        # schedule
        self.steps = int(need(cfg, "train.steps"))
        self.epoch_steps = int(need(cfg, "train.epoch_steps"))
        self.epochs = math.ceil(self.steps / self.epoch_steps)
        self.batch_size = int(need(cfg, "train.batch_size"))
        self.grad_clip = float(need(cfg, "train.grad_clip"))
        self.max_dumps = int(need(cfg, "train.nonfinite_dumps"))

        # data: training excerpts are a whole number of model blocks
        self.targets = list(need(cfg, "dataloader.targets"))
        self.train_set = RemixDataset(split="train", targets=self.targets, length=self.epoch_steps * self.batch_size,
                                      multiple=self.model.hop, seed=self.seed, cfg=cfg)
        self.valid_set = TrackDataset(split=need(cfg, "eval.split"), targets=self.targets, cfg=cfg, cache=True)
        workers = int(need(cfg, "dataloader.num_workers"))
        extra = dict(worker_init_fn=worker_init, persistent_workers=bool(need(cfg, "dataloader.persistent_workers")),
                     prefetch_factor=int(need(cfg, "dataloader.prefetch_factor"))) if workers else {}
        self.loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=False, num_workers=workers,
                                 pin_memory=self.device.type == "cuda", drop_last=True, **extra)

        # validation
        limit = need(cfg, "eval.limit")
        self.n_valid = len(self.valid_set) if limit is None else min(int(limit), len(self.valid_set))
        cs = need(cfg, "eval.chunk_seconds")
        sr = self.train_set.sr
        self.chunk = None if cs is None else int(cs * sr) // self.model.hop * self.model.hop
        self.chunk_batch = int(need(cfg, "eval.chunk_batch"))
        self.select = need(cfg, "eval.select")
        self.sdr_eps = float(need(cfg, "eval.sdr_eps"))
        assert self.select in self.targets + ["avg"], \
            f"eval.select {self.select!r} is not one of {self.targets + ['avg']}"
        self.fig_every = int(need(cfg, "eval.figures.every"))
        names, pick = self.valid_set.names[:self.n_valid], need(cfg, "eval.figures.tracks")
        self.fig_tracks = [i for i, n in enumerate(names) if pick is None or n in set(pick)]
        self.fig_missing = sorted(set(pick or []) - set(names))          # named tracks not in valid / eval.limit
        self.fig_final = bool(need(cfg, "eval.figures.final"))
        self.figure = TrackFigure(need(cfg, "figures"), sr)

        self.track = Tracker(cfg, self.log)
        self.upload_ckpt = bool(need(cfg, "mlflow.checkpoints"))

        self.log_every = int(need(cfg, "log.every"))
        self.bar_width = int(need(cfg, "log.bar_width"))
        self.step, self.epoch, self.best, self.dumps = 0, 0, -math.inf, 0

    def _state(self):
        return {"step": self.step, "epoch": self.epoch, "best": self.best, "select": self.select, "dumps": self.dumps,
                "model": self.model.state_dict(), "optim": self.opt.state_dict(), "config": self.cfg,
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}}

    def _save(self, name):
        path = os.path.join(self.dir, name)
        torch.save(self._state(), path + ".tmp")
        os.replace(path + ".tmp", path)  # never leaves a half-written checkpoint behind

    def resume(self, path):
        # load on the CPU: load_state_dict copies to the model / optimizer device; the RNG state must stay on the CPU
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optim"])
        self.step, self.epoch, self.best, self.dumps = ck["step"], ck["epoch"], ck["best"], ck["dumps"]
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        old = ck.get("select", "vocals")              # checkpoints before `select` was saved: selected by vocals
        if old != self.select:
            self.best, at = self._best_from_csv()
            if at == self.step:                       # the best epoch is the one being resumed: it is last.pt
                self._save("best.pt")
                note = "best.pt rewritten from last.pt"
            else:
                note = f"best.pt on disk is still the {old} pick until beaten"
            self.log.info(f"  eval.select changed {old} -> {self.select}: best recomputed from valid.csv "
                          f"({self.best:.2f} dB at step {at}); {note}")
        self.log.info(f"resumed from {path}: step {self.step}, epoch {self.epoch}, best {self.select} {self.best:.2f} dB")

    def score(self, val):
        """The selection score of one validation result (eval.select)."""
        if self.select == "avg":
            return float(np.mean([val[t] for t in self.targets]))
        return val[self.select]

    def _best_from_csv(self):
        """(best score of eval.select, its step) over the rows of valid.csv up to the resumed step; (-inf, None)
        without rows."""
        path = os.path.join(self.dir, "valid.csv")
        if not os.path.exists(path):
            return -math.inf, None
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) <= self.step]
        return max(((self.score({t: float(r[t]) for t in self.targets}), int(r["step"])) for r in rows),
                   default=(-math.inf, None))

    def lr_at(self, step):
        """Cosine decay from lr to lr_floor * lr over the run (same schedule for every run: fair ablations)."""
        f = self.lr_floor
        return self.lr * (f + (1 - f) * 0.5 * (1 + math.cos(math.pi * step / self.steps)))

    def train_step(self, targets):
        """One optimizer step on a batch of targets (B, S, L); returns the values to log."""
        lr = self.lr_at(self.step)
        for g in self.opt.param_groups:
            g["lr"] = lr
        targets = targets.to(self.device, non_blocking=True)
        est = estimates(self.model(targets.sum(1)))
        ref = torch.nn.functional.pad(targets, (self.model.delay, 0))[..., :targets.shape[-1]]  # output lags by `delay`
        loss, parts = self.loss(est, ref)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        skipped = not torch.isfinite(gn)
        if skipped:
            self._dump(targets, loss)
        else:
            self.opt.step()
        return {**parts, "grad": 0.0 if skipped else gn.item(), "lr": lr, "skipped": float(skipped)}

    def _dump(self, targets, loss):
        self.dumps += 1
        self.log.info(f"step {self.step}: non-finite gradient (loss {loss.item():.4g}), batch skipped")
        if self.dumps <= self.max_dumps:
            torch.save({"targets": targets.cpu(), "model": self.model.state_dict(), "step": self.step},
                       os.path.join(self.dir, f"nonfinite_{self.dumps}.pt"))

    @torch.no_grad()
    def validate(self):
        """Mean global SDR per target over the validation tracks, plus `mixture`: the sum of the estimates
        against the input (how well the model's outputs still add up to the mixture)."""
        self.model.eval()
        scores = {t: [] for t in self.targets + ["mixture"]}
        for i in tqdm(range(self.n_valid), desc="  valid", unit="track", leave=False,
                      ncols=self.log.width):
            ref, _ = self.valid_set[i]
            mix = ref.sum(0)
            est = separate(self.model, mix, self.device, self.chunk, self.chunk_batch)
            for k, t in enumerate(self.targets):
                scores[t].append(sdr(est[k], ref[k], self.sdr_eps))
            scores["mixture"].append(sdr(est.sum(0), mix, self.sdr_eps))
        self.model.train()
        return {k: float(np.mean(v)) for k, v in scores.items()}

    def draw_tracks(self, tracks, folder, label):
        """Full-track figures of the given validation tracks in figures/<folder>/: one stateful pass each
        (estimates + trace, e.g. tau). label: which weights, shown in every title."""
        self.model.eval()
        out = os.path.join(self.dir, "figures", folder)
        can = traceable(self.model)
        for i in tqdm(tracks, desc="  figures", unit="track", leave=False, ncols=self.log.width):
            ref, name = self.valid_set[i]
            mix = ref.sum(0)
            est, tr = separate(self.model, mix, self.device, trace=True) if can else \
                (separate(self.model, mix, self.device), None)
            scores = {t: sdr(est[k], ref[k], self.sdr_eps) for k, t in enumerate(self.targets)}
            self.figure.draw(os.path.join(out, name), mix.numpy(), ref.numpy(), est.numpy(), self.targets, tr,
                             scores, f"{os.path.basename(self.dir)} · {label} · {name} · stateful pass, SDR per inference")
        self.model.train()
        return out

    def header(self):
        self.log.rule(f"run {os.path.basename(self.dir)}")
        self.log.table([
            ("model", f"{need(self.cfg, 'model.name')} · {count_params(self.model):,} params · "
                      f"hop {self.model.hop} · delay {self.model.delay} samples"),
            ("device", str(self.device)),
            ("data", f"{len(self.train_set.tracks)} train / {self.n_valid} valid tracks · targets {self.targets}"),
            ("excerpt", f"{self.train_set.L} samples ({self.train_set.L / self.train_set.sr:.2f} s) · "
                        f"batch {self.batch_size}"),
            ("augment", self.train_set.aug.describe()),
            ("schedule", f"{self.steps:,} steps = {self.epochs} epochs × {self.epoch_steps} · "
                         f"lr {self.lr:g} → {self.lr * self.lr_floor:g} (cosine)"),
            ("validation", f"every epoch · " + ("full stateful pass" if self.chunk is None else
                                                f"{self.chunk / self.train_set.sr:g} s chunks") +
                           f" · best by {self.select}"),
            ("figures", (f"every {self.fig_every} epoch(s) · {len(self.fig_tracks)} tracks"
                         if self.fig_every and self.fig_tracks else "per epoch off") +
                        (f" · at the end all {self.n_valid} tracks with best.pt" if self.fig_final else "")),
            ("seed", str(self.seed)),
            ("output", self.dir),
            ("mlflow", self.track.describe()),
        ])
        if self.fig_missing:
            self.log.info(f"  eval.figures.tracks not among the validation tracks (skipped): {self.fig_missing}")
        self.log.rule()

    def _start_tracking(self):
        name = os.path.basename(self.dir)
        tags = {"kind": "train", "run": name, "model": need(self.cfg, "model.name"), "seed": self.seed,
                "params": count_params(self.model), "device": str(self.device)}
        self.track.start(name, tags, flatten(self.cfg), os.path.join(self.dir, "mlflow_run_id"))

    def _upload(self, improved):
        """Small files every epoch: a killed session (Kaggle) loses at most one epoch on the server too."""
        self.track.files([os.path.join(self.dir, f) for f in ("config.yaml", "log.txt", "train.csv", "valid.csv")])
        if self.upload_ckpt:
            self.track.files([os.path.join(self.dir, "last.pt")] + ([os.path.join(self.dir, "best.pt")]
                                                                    if improved else []), "checkpoints")

    def fit(self):
        self._start_tracking()
        try:
            self._fit()
        except BaseException as e:
            self.track.end("KILLED" if isinstance(e, KeyboardInterrupt) else "FAILED")
            raise
        self.track.files([os.path.join(self.dir, "log.txt")])          # with the final lines
        self.track.end("FINISHED")

    def _fit(self):
        self.header()
        width = len(str(self.epochs))
        t_start, steps_start = time.time(), self.step
        bar_fmt = ("{desc} {percentage:3.0f}%|{bar:WIDTH}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
                   " {postfix}").replace("WIDTH", str(self.bar_width))
        window, epoch_meter = Meter(), Meter()

        while self.epoch < self.epochs and self.step < self.steps:
            self.train_set.set_epoch(self.epoch)  # before iterating: workers read it from shared memory
            n = min(self.epoch_steps, self.steps - self.step)
            bar = tqdm(total=n, desc=f"epoch {self.epoch + 1:>{width}}/{self.epochs}", unit="step",
                       bar_format=bar_fmt, dynamic_ncols=True)
            window.reset(); epoch_meter.reset()
            for i, batch in enumerate(self.loader):
                if i == n:
                    break
                self.step += 1
                stats = self.train_step(batch)
                window.update(stats); epoch_meter.update(stats)
                m = window.mean()
                bar.postfix = _Postfix(f"│ loss {m['loss']:.4f} │ wave {m['wave']:.4f} │ stft {m['stft']:.4f} │ "
                                       f"grad {m['grad']:.2f} │ lr {stats['lr']:.2e}")
                bar.update()
                if self.step % self.log_every == 0:
                    self.log.csv("train", {"step": self.step, "epoch": self.epoch + 1,
                                           **{k: round(v, 6) for k, v in m.items()},
                                           "s_per_step": round(window.seconds_per_step(), 4)})
                    self.track.metrics({**{f"train/{k}": v for k, v in m.items()},
                                        "train/s_per_step": window.seconds_per_step()}, self.step)
                    window.reset()
            bar.close()
            self.epoch += 1
            self._end_epoch(epoch_meter, t_start, steps_start, width)

        if self.fig_final:
            self._final_figures()
        self.log.rule("done")
        self.log.info(f"  best {self.select} {self.best:.2f} dB · checkpoints in {self.dir}")
        self.log.close()

    def _final_figures(self):
        """Every validation track drawn with best.pt (the model evaluate.py will use), in figures/final_best/."""
        path = os.path.join(self.dir, "best.pt")
        if not os.path.exists(path):
            self.log.info("  figs  │ final: no best.pt, skipped")
            return
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])                         # training is over: last.pt is on disk
        t_fig = time.time()
        out = self.draw_tracks(range(self.n_valid), "final_best",
                               f"best.pt (epoch {ck['epoch']} · step {ck['step']})")
        self.log.info(f"  figs  │ final, best.pt of epoch {ck['epoch']} │ {self.n_valid} tracks → {out} │ "
                      f"{time.time() - t_fig:.0f} s")
        self.track.tree(out, "figures/final_best")

    def _end_epoch(self, meter, t_start, steps_start, width):
        m, sps = meter.mean(), meter.seconds_per_step()
        t_val = time.time()
        val = self.validate()
        t_val = time.time() - t_val

        score = self.score(val)
        improved = score > self.best
        prev, self.best = self.best, max(self.best, score)
        self._save("last.pt")
        if improved:
            self._save("best.pt")
        self.log.csv("valid", {"step": self.step, "epoch": self.epoch, **{k: round(v, 4) for k, v in val.items()},
                               "best": int(improved), "seconds": round(t_val, 1)})
        self.track.metrics({**{f"valid/{k}": v for k, v in val.items()}, f"valid/best_{self.select}": self.best,
                            **({"valid/avg": score} if self.select == "avg" else {}), "epoch": self.epoch}, self.step)

        elapsed = time.time() - t_start
        done = self.step - steps_start
        eta = elapsed / max(done, 1) * (self.steps - self.step)
        mark = f"  ★ best {self.select}" + ("" if prev == -math.inf else f" (+{score - prev:.2f})") \
            if improved else ""
        self.log.info(f"epoch {self.epoch:>{width}}/{self.epochs} · step {self.step:,}/{self.steps:,} · "
                      f"{sps:.2f} s/step · elapsed {fmt_duration(elapsed)} · ETA {fmt_duration(eta)}")
        self.log.info(f"  train │ loss {m['loss']:.4f} │ wave {m['wave']:.4f} │ stft {m['stft']:.4f} │ "
                      f"grad {m['grad']:.2f} │ skipped {int(m['skipped'] * meter.n)}")
        self.log.info("  valid │ " + " │ ".join(f"{k} {v:6.2f} dB" for k, v in val.items()) +
                      f" │ {t_val:.0f} s{mark}")
        if self.fig_every and self.fig_tracks and self.epoch % self.fig_every == 0:
            t_fig = time.time()
            out = self.draw_tracks(self.fig_tracks, f"epoch_{self.epoch:03d}",
                                   f"epoch {self.epoch} · step {self.step}")
            self.log.info(f"  figs  │ {len(self.fig_tracks)} tracks → {out} │ {time.time() - t_fig:.0f} s")
            self.track.tree(out, f"figures/{os.path.basename(out)}")
        self._upload(improved)
