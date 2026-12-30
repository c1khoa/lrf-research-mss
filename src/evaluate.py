"""Final evaluation on the test set (configs/eval.yaml, docs/00 section 1.3). Run from the project root:

    python src/evaluate.py --models run:lrf_liquid_s0,run:lrf_liquid_s1,run:lrf_liquid_s2,mixture
    python src/evaluate.py --models mixture,umxhq,htdemucs           # external references (group C)
    python src/evaluate.py --models run:lrf_liquid_s0 --set evaluate.limit=3

Every model gets the identical 16 kHz mono mixture from TrackDataset. Trained runs (run:<name>) are rebuilt
from runs/<name>/config.yaml and run in ONE stateful causal pass per track. Pretrained references are resampled
to their native rate (stereo) and back. Metrics per source: cSDR / SIR / SAR (BSSEval v4, 1 s windows, median
over windows then over tracks, as SiSEC18) and uSDR (global SDR, mean over tracks, as MDX21).

Output in results/<tag>/ (an existing non-empty folder is never appended to):
    <model>.csv      per track and source: cSDR, SIR, SAR, uSDR
    summary.csv      per model and source, pooled over tracks (also printed)
    models.csv       per model: params, causal, latency, MMAC/s, streaming state, RTF
    examples/        evaluate.examples excerpts: mixture / reference / every model's estimates (wav), traces (npz)
    tracks/<model>/  run:<name> models, evaluate.figures.tracks: full-track figure per track (STFT, waveforms,
                     trace such as LRF's tau vs the stems; src/evaluation/figures.py)
    report/          tables, Wilcoxon tests and figures from src/report.py (evaluate.report)

MLflow (configs/train.yaml: mlflow): one run per model, "report/<tag>" (single model) or "report/<tag>/<model>"
(tags kind=report, model), separate from the training runs: params = the flattened config, metrics
eval_<split>/<metric>/<source> and eval_<split>/<metric>/avg from summary.csv (no model name in the key, so one
chart compares every model), artifacts (first model's run) = every file of results/<tag>/ with an
mlflow.upload_ext extension (tables, csv, report, figures; no audio).
"""
import argparse, gc, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # src/

import numpy as np, soundfile as sf, torch, torchaudio  # noqa: E402
from tqdm import tqdm  # noqa: E402

from data.dataset import TrackDataset  # noqa: E402
from evaluation.complexity import model_info  # noqa: E402
from evaluation.figures import TrackFigure  # noqa: E402
from evaluation.metrics import bss_eval, sdr  # noqa: E402
from evaluation.separate import separate, traceable  # noqa: E402
from models import build  # noqa: E402
from report import build as build_report, file_name  # noqa: E402
from utils.config import load_config, load_run_config, need, project_path  # noqa: E402
from utils.runtime import RunLog, count_params, pick_device  # noqa: E402
from utils.tracking import Tracker, flatten  # noqa: E402


# every loader returns (info, run): info = model_info() fields; run(x (T,), trace) -> ((S, T) estimates, trace or None),
# trace from the same stateful pass when asked for and the model supports it (src/evaluation/separate.py)
def load_run(name, device, cfg, sr):
    """run:<name> from runs/<name>/config.yaml and its checkpoint."""
    run_dir = os.path.join(project_path(need(cfg, "run.out")), name)
    run_cfg = load_config(os.path.join(run_dir, "config.yaml"))
    assert list(need(run_cfg, "dataloader.targets")) == list(need(cfg, "evaluate.targets")), \
        f"{name} was trained on {need(run_cfg, 'dataloader.targets')}, evaluating {need(cfg, 'evaluate.targets')}"
    model = build(run_cfg).to(device).eval()
    ck = torch.load(os.path.join(run_dir, need(cfg, "evaluate.checkpoint")), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    can = traceable(model)

    def run(x, trace):
        return separate(model, x, device, trace=True) if trace and can else (separate(model, x, device), None)
    return model_info(model, sr, device), run


def offline(params):
    """info of a non-streaming reference: latency, MACs and state are not comparable (n/a in the tables)."""
    return {"params": params, "causal": False, "latency_ms": None, "mmac_per_s": None, "state_kb": None}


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
        return offline(count_params(m)), no_trace(run)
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
        return offline(count_params(m)), no_trace(run)
    raise KeyError(f"unknown model {name!r}: use mixture, umxhq, htdemucs or run:<name>")


def no_trace(run):
    return lambda x, trace: (run(x), None)


def _up(x, sr, native):
    return torchaudio.functional.resample(x, sr, native).expand(2, -1).contiguous()


def _down(y, native, sr):
    return torchaudio.functional.resample(y.mean(-2), native, sr)


def make(spec, device, cfg, sr, targets):
    if spec == "mixture":  # lower bound: the mixture as every estimate; free, causal, no latency
        info = {"params": 0, "causal": True, "latency_ms": 0.0, "mmac_per_s": 0.0, "state_kb": 0.0}
        return info, no_trace(lambda x: x.expand(len(targets), -1).clone())
    if spec.startswith("run:"):
        return load_run(spec[4:], device, cfg, sr)
    return load_pretrained(spec, device, cfg, sr, targets)


class Examples:
    """evaluate.examples: the same excerpt of a few tracks for every model, in results/<tag>/examples/<track>/."""

    def __init__(self, cfg, root, sr, targets):
        ex = need(cfg, "evaluate.examples")
        self.tracks, self.sr, self.targets = set(ex["tracks"]), sr, targets
        self.a, self.n = int(float(ex["start"]) * sr), int(float(ex["seconds"]) * sr)
        self.start, self.root = float(ex["start"]), os.path.join(root, "examples")

    def _write(self, folder, names, x):
        os.makedirs(folder, exist_ok=True)
        for name, y in zip(names, x):
            sf.write(os.path.join(folder, name + ".wav"), np.asarray(y[self.a:self.a + self.n]), self.sr)

    def save(self, track, spec, ref, est, trace):
        """trace: the full-track trace of separate(..., trace=True) or None; cropped to the excerpt."""
        if track not in self.tracks:
            return
        d = os.path.join(self.root, track)
        if not os.path.exists(os.path.join(d, "mixture.wav")):
            self._write(d, ["mixture"], ref.sum(0, keepdims=True))
            self._write(os.path.join(d, "reference"), self.targets, ref)
        self._write(os.path.join(d, file_name(spec)), self.targets, est)
        if trace is None:
            return
        for name, t in trace.items():
            fr = float(t["frame_rate"])
            v = np.asarray(t["values"])[int(self.a / self.sr * fr):int((self.a + self.n) / self.sr * fr)]
            extra = {"base": np.asarray(t["base"])} if "base" in t else {}
            np.savez(os.path.join(d, file_name(spec), f"trace_{name}.npz"), values=v, freqs=np.asarray(t["freqs"]),
                     frame_rate=fr, start=self.start, **extra)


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
    tag = a.tag or file_name(a.models).replace(",", "+")
    out = os.path.join(project_path(need(cfg, "evaluate.out")), tag)
    if os.path.isdir(out) and os.listdir(out):
        sys.exit(f"{out} already exists: pick another --tag (csv files would be appended to)")
    log = RunLog(out, int(need(cfg, "log.width")))
    examples = Examples(cfg, out, sr, targets)
    pick = need(cfg, "evaluate.figures.tracks")
    figure = TrackFigure(need(cfg, "figures"), sr)
    missing = examples.tracks - set(data.names[:n])
    if missing:
        log.info(f"  examples not in the evaluated tracks (skipped): {sorted(missing)}")

    log.rule(f"evaluate · {need(cfg, 'evaluate.split')} · {n} tracks · {device}")
    summary = []
    for spec in a.models.split(","):
        info, run = make(spec, device, cfg, sr, targets)
        n_fig = 0
        t_run = t_audio = 0.0
        rows = []
        bar = tqdm(range(n), desc=f"{spec:<24}", unit="track", dynamic_ncols=True)
        for i in bar:
            ref, track = data[i]
            mix = ref.sum(0)
            draw = spec.startswith("run:") and (pick is None or track in pick)
            t0 = time.time()
            with torch.no_grad():
                est, trace = run(mix, draw or track in examples.tracks)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_run += time.time() - t0
            t_audio += mix.shape[-1] / sr
            assert torch.isfinite(est).all(), f"{spec} produced NaN/inf on {track}"
            r, e = ref.numpy(), est.numpy()[:, :ref.shape[1]].copy()
            del est
            gc.collect()
            examples.save(track, spec, r, e, trace)
            m = bss_eval(e, r, win, hop)
            for k, t in enumerate(targets):
                rows.append({"model": spec, "track": track, "source": t, "cSDR": m["cSDR"][k], "SIR": m["SIR"][k],
                             "SAR": m["SAR"][k], "uSDR": sdr(e[k], r[k], eps)})
            if draw:
                figure.draw(os.path.join(out, "tracks", file_name(spec), track), r.sum(0), r, e, targets, trace,
                            {t: float(m["cSDR"][k]) for k, t in enumerate(targets)},
                            f"{spec} · {track} · {need(cfg, 'evaluate.split')} · stateful pass, cSDR per inference")
                n_fig += 1
            bar.set_postfix_str(f"{targets[0]} cSDR {rows[-len(targets)]['cSDR']:.2f}")
        for row in rows:
            log.csv(file_name(spec), row)
        if n_fig:
            log.info(f"  {spec}: {n_fig} track figures in {os.path.join(out, 'tracks', file_name(spec))}")
        rtf = round(t_run / t_audio, 4)
        log.csv("models", {"model": spec, **info, "RTF": rtf, "device": str(device), "tracks": n})
        for t in targets:
            sel = [r for r in rows if r["source"] == t]
            summary.append({"model": spec, "source": t, "params": info["params"], "RTF": rtf,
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
    if need(cfg, "evaluate.report"):
        build_report([out], os.path.join(out, "report"), cfg)
    log_mlflow(cfg, log, tag, a.models.split(","), summary, n, out)
    log.close()


def mlflow_metrics(rows, split):
    """summary rows of ONE model -> eval_<split>/<metric>/<source> and .../avg (mean of the sources). The model
    is not in the key: it is the MLflow run, so the chart of a key compares every model (one line/bar per run)."""
    keys = ("cSDR", "SIR", "SAR", "uSDR")
    out = {f"eval_{split}/{k}/{r['source']}": r[k] for r in rows for k in keys}
    out.update({f"eval_{split}/{k}/avg": float(np.mean([r[k] for r in rows])) for k in keys})
    return out


def log_mlflow(cfg, log, tag, specs, summary, n, out):
    """One MLflow run per model: "report/<tag>" for a single model, "report/<tag>/<model>" otherwise (tags
    kind=report, model). The files of results/<tag>/ go to the first of these runs."""
    split = need(cfg, "evaluate.split")
    for i, spec in enumerate(specs):
        track = Tracker(cfg, log)
        name = f"report/{tag}" if len(specs) == 1 else f"report/{tag}/{file_name(spec)}"
        track.start(name, {"kind": "report", "tag": tag, "model": spec, "models": ",".join(specs),
                           "split": split, "tracks": n}, flatten(cfg))
        track.metrics(mlflow_metrics([s for s in summary if s["model"] == spec], split), 0)
        if i == 0:
            track.tree(out)
        track.end("FINISHED")


if __name__ == "__main__":
    main()
