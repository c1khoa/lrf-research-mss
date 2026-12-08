"""Final evaluation on the test set (configs/eval.yaml, docs/00 section 1.3). Run from the project root:

    python src/evaluate.py --models run:lrf_liquid_s0,run:lrf_fixed_s0
    python src/evaluate.py --models mixture,umxhq,htdemucs           # external references (group C)
    python src/evaluate.py --models run:lrf_liquid_s0 --set evaluate.limit=3

Every model gets the identical 16 kHz mono mixture from TrackDataset. Trained runs (run:<name>) are rebuilt
from runs/<name>/config.yaml and run in ONE stateful causal pass per track. Pretrained references are resampled
to their native rate (stereo) and back. Metrics per source: cSDR / SIR / SAR (BSSEval v4, 1 s windows, median
over windows then over tracks, as SiSEC18) and uSDR (global SDR, mean over tracks, as MDX21).

Output in results/<tag>/: <model>.csv (per track and source) and summary.csv; the summary is also printed.
"""
import argparse, gc, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # src/

import numpy as np, torch, torchaudio  # noqa: E402
from tqdm import tqdm  # noqa: E402

from data.dataset import TrackDataset  # noqa: E402
from evaluation.metrics import bss_eval, sdr  # noqa: E402
from evaluation.separate import separate  # noqa: E402
from models import build  # noqa: E402
from utils.config import load_config, load_run_config, need, project_path  # noqa: E402
from utils.runtime import RunLog, count_params, pick_device  # noqa: E402


# ------------------------------------------------------------------------------------------------- models
def load_run(name, device, cfg):
    """run:<name> -> (params, fn(x) -> (S, T)) from runs/<name>/config.yaml and its checkpoint."""
    run_dir = os.path.join(project_path(need(cfg, "run.out")), name)
    run_cfg = load_config(os.path.join(run_dir, "config.yaml"))
    assert list(need(run_cfg, "dataloader.targets")) == list(need(cfg, "evaluate.targets")), \
        f"{name} was trained on {need(run_cfg, 'dataloader.targets')}, evaluating {need(cfg, 'evaluate.targets')}"
    model = build(run_cfg).to(device).eval()
    ck = torch.load(os.path.join(run_dir, need(cfg, "evaluate.checkpoint")), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    return count_params(model), lambda x: separate(model, x, device)


def load_pretrained(name, device, cfg, sr, targets):
    """External references, imported only when asked for (poetry group `baselines`). Both predict the 4 MUSDB
    stems; they are grouped into `targets` with dataset.groups (e.g. accompaniment = drums + bass + other)."""
    stems = list(need(cfg, "dataset.stems"))
    groups = need(cfg, "dataset.groups")
    group = lambda y: torch.stack([sum(y[stems.index(m)] for m in groups[t]) for t in targets])  # noqa: E731
    if name == "umxhq":
        import openunmix
        p = need(cfg, "pretrained.umxhq")
        m = openunmix.umxhq(targets=stems, residual=False, device=device, niter=int(p["niter"]))
        native = int(p["rate"])

        def run(x):
            y = m(_up(x, sr, native)[None].to(device))[0]          # (stems, 2 channels, T), in `stems` order
            return group(_down(y.cpu(), native, sr))
        return count_params(m), run
    if name == "htdemucs":
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
        p = need(cfg, "pretrained.htdemucs")
        m = get_model("htdemucs").to(device).eval()
        order = [m.sources.index(s) for s in stems]                 # demucs order -> `stems` order

        def run(x):
            mix = _up(x, sr, m.samplerate)
            mean, std = mix.mean(), mix.std()                         # same normalisation as the demucs CLI
            y = apply_model(m, ((mix - mean) / std)[None], device=device, split=bool(p["split"]),
                            overlap=float(p["overlap"]))[0] * std + mean
            return group(_down(y.cpu(), m.samplerate, sr)[order])
        return count_params(m), run
    raise KeyError(f"unknown model {name!r}: use mixture, umxhq, htdemucs or run:<name>")


def _up(x, sr, native):
    return torchaudio.functional.resample(x, sr, native).expand(2, -1).contiguous()


def _down(y, native, sr):
    return torchaudio.functional.resample(y.mean(-2), native, sr)


def make(spec, device, cfg, sr, targets):
    if spec == "mixture":  # lower bound: the mixture as every estimate
        return 0, lambda x: x.expand(len(targets), -1).clone()
    if spec.startswith("run:"):
        return load_run(spec[4:], device, cfg)
    return load_pretrained(spec, device, cfg, sr, targets)


# ------------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", required=True, help="comma list: mixture, umxhq, htdemucs, run:<name>")
    p.add_argument("--tag", help="output folder name under evaluate.out (default: the --models string)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key")
    a = p.parse_args(argv)

    cfg = load_run_config(["musdb", "train", "eval"], a.set)
    device = pick_device(need(cfg, "run.device"))
    targets = list(need(cfg, "evaluate.targets"))
    data = TrackDataset(split=need(cfg, "evaluate.split"), targets=targets, cfg=cfg)
    limit = need(cfg, "evaluate.limit")
    n = len(data) if limit is None else min(int(limit), len(data))
    sr = data.sr
    win, hop = int(need(cfg, "evaluate.bss_window") * sr), int(need(cfg, "evaluate.bss_hop") * sr)
    eps = float(need(cfg, "eval.sdr_eps"))
    tag = a.tag or a.models.replace(":", "_").replace("/", "_").replace(",", "+")
    log = RunLog(os.path.join(project_path(need(cfg, "evaluate.out")), tag), int(need(cfg, "log.width")))

    log.rule(f"evaluate · {need(cfg, 'evaluate.split')} · {n} tracks · {device}")
    summary = []
    for spec in a.models.split(","):
        params, run = make(spec, device, cfg, sr, targets)
        t_run = t_audio = 0.0
        rows = []
        bar = tqdm(range(n), desc=f"{spec:<24}", unit="track", dynamic_ncols=True)
        for i in bar:
            ref, track = data[i]
            mix = ref.sum(0)
            t0 = time.time()
            with torch.no_grad():
                est = run(mix)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_run += time.time() - t0
            t_audio += mix.shape[-1] / sr
            assert torch.isfinite(est).all(), f"{spec} produced NaN/inf on {track}"
            r, e = ref.numpy(), est.numpy()[:, :ref.shape[1]].copy()
            del est
            gc.collect()
            m = bss_eval(e, r, win, hop)
            for k, t in enumerate(targets):
                rows.append({"model": spec, "track": track, "source": t, "cSDR": m["cSDR"][k], "SIR": m["SIR"][k],
                             "SAR": m["SAR"][k], "uSDR": sdr(e[k], r[k], eps)})
            bar.set_postfix_str(f"{targets[0]} cSDR {rows[-len(targets)]['cSDR']:.2f}")
        for row in rows:
            log.csv(spec.replace(":", "_"), row)
        for t in targets:
            sel = [r for r in rows if r["source"] == t]
            summary.append({"model": spec, "source": t, "params": params, "RTF": round(t_run / t_audio, 4),
                            **{k: round(float(np.median([r[k] for r in sel])), 3) for k in ("cSDR", "SIR", "SAR")},
                            "uSDR": round(float(np.mean([r["uSDR"] for r in sel])), 3)})

    for row in summary:
        log.csv("summary", row)
    log.rule("summary (cSDR/SIR/SAR: median over tracks · uSDR: mean)")
    log.info(f"  {'model':<26}{'source':<15}{'params':>11}{'RTF':>8}{'cSDR':>8}{'SIR':>8}{'SAR':>8}{'uSDR':>8}")
    for s in summary:
        log.info(f"  {s['model']:<26}{s['source']:<15}{s['params']:>11,}{s['RTF']:>8.3f}"
                 f"{s['cSDR']:>8.2f}{s['SIR']:>8.2f}{s['SAR']:>8.2f}{s['uSDR']:>8.2f}")
    log.info(f"\n  saved to {log.dir}")
    log.close()


if __name__ == "__main__":
    main()
