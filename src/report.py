"""Tables, statistics and figures for the paper from src/evaluate.py results (configs/eval.yaml, `report`).
evaluate.py runs it on its own folder at the end; run it by hand to combine several evaluations:

    python src/report.py results/<tag>                             # -> results/<tag>/report/
    python src/report.py results/lrf results/baselines --out results/paper

Seeds: run:<group>_s<k> (report.seed_regex) are one model; numbers are mean ± std over seeds of the per-seed
pooled value (median over tracks for cSDR / SIR / SAR, mean for uSDR: report.aggregate). "avg" = mean over sources.

Output in <out>/:
    table_<metric>.csv     one row per model: cost columns + mean / std per source and avg
    tables.md, tables.tex  every metric (markdown) and the main one (LaTeX booktabs, best per column in bold)
    wilcoxon.csv           report.reference vs every other model, per source and avg: paired Wilcoxon signed-rank
                           over tracks (seed-averaged values), Holm-corrected over all tests
    box_<main>.<fmt>       per-track distribution of the main metric, per source
    pareto.<fmt>           main metric avg vs params and vs MMAC/s (log x)
    curves.<fmt>           training loss and validation SDR of the run:<...> models (runs/<name>/*.csv)
    example_<track>.<fmt>  spectrograms of the evaluate.examples excerpt: mixture, references, every model
    trace_<track>_<model>_<name>.<fmt>   model traces (LRF: tau per band over time) under the mixture spectrogram
"""
import argparse, csv, glob, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # src/

import numpy as np  # noqa: E402

from utils.config import load_run_config, need, project_path  # noqa: E402
from utils.runtime import RunLog  # noqa: E402

AVG = "avg"


def file_name(spec):
    """Model spec -> file / folder name: run:lrf_liquid_s0 -> run_lrf_liquid_s0 (also used by evaluate.py)."""
    return spec.replace(":", "_").replace("/", "_")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    return None if v in ("", None, "None") else float(v)


# --------------------------------------------------------------------------------------------------- data
class Results:
    """models.csv + per-track csv of one or more results/<tag>/ folders, grouped by seed."""

    def __init__(self, dirs, cfg):
        r = need(cfg, "report")
        self.agg, self.ddof, regex = dict(r["aggregate"]), int(r["std_ddof"]), re.compile(r["seed_regex"])
        self.metrics = list(self.agg)
        self.info, self.rows, self.dirs = {}, {}, list(dirs)
        for d in dirs:
            for m in read_csv(os.path.join(d, "models.csv")):
                spec = m["model"]
                if spec in self.info:
                    raise ValueError(f"{spec} appears in more than one results folder")
                self.info[spec] = m
                self.rows[spec] = read_csv(os.path.join(d, file_name(spec) + ".csv"))
        self.sources = list(dict.fromkeys(row["source"] for rows in self.rows.values() for row in rows))
        self.groups = {}                                       # group -> [spec], in order of appearance
        for spec in self.info:
            m = regex.search(spec)
            self.groups.setdefault(spec[:m.start()] if m else spec, []).append(spec)

    def per_track(self, spec, metric):
        """{source: {track: value}} plus AVG (mean over sources per track)."""
        out = {s: {} for s in self.sources}
        for row in self.rows[spec]:
            out[row["source"]][row["track"]] = float(row[metric])
        common = set.intersection(*(set(v) for v in out.values()))
        out[AVG] = {t: float(np.mean([out[s][t] for s in self.sources])) for t in common}
        return out

    def group_tracks(self, group, metric):
        """Seed-averaged per-track values {source: {track: value}} over the tracks every seed has."""
        per = [self.per_track(spec, metric) for spec in self.groups[group]]
        out = {}
        for s in self.sources + [AVG]:
            common = set.intersection(*(set(p[s]) for p in per))
            out[s] = {t: float(np.mean([p[s][t] for p in per])) for t in sorted(common)}
        return out

    def score(self, group, metric):
        """{source: (mean, std or None, n_seeds)} of the per-seed pooled values; AVG = mean over sources."""
        pool = np.median if self.agg[metric] == "median" else np.mean
        seeds = []
        for spec in self.groups[group]:
            p = self.per_track(spec, metric)
            v = {s: float(pool(list(p[s].values()))) for s in self.sources}
            v[AVG] = float(np.mean([v[s] for s in self.sources]))
            seeds.append(v)
        n = len(seeds)
        return {s: (float(np.mean([v[s] for v in seeds])),
                    float(np.std([v[s] for v in seeds], ddof=self.ddof)) if n > self.ddof else None, n)
                for s in self.sources + [AVG]}

    def cost(self, group):
        """Cost columns of a group (first seed; RTF averaged over seeds)."""
        specs = self.groups[group]
        m = self.info[specs[0]]
        return {"params": int(float(m["params"])), "causal": m["causal"] == "True", "latency_ms": num(m["latency_ms"]),
                "mmac_per_s": num(m["mmac_per_s"]), "state_kb": num(m["state_kb"]),
                "RTF": float(np.mean([float(self.info[s]["RTF"]) for s in specs])), "seeds": len(specs)}


# ------------------------------------------------------------------------------------------------- tables
def fmt(v, d):
    return "n/a" if v is None else f"{v:.{d}f}"


def pm(mean, std, d):
    return fmt(mean, d) if std is None else f"{mean:.{d}f} ± {std:.{d}f}"


def name(group):
    return group[4:] if group.startswith("run:") else group


def cost_cells(c, d):
    return [f"{c['params']:,}", "yes" if c["causal"] else "no", fmt(c["latency_ms"], d), fmt(c["mmac_per_s"], d),
            fmt(c["state_kb"], d), fmt(c["RTF"], 3)]


COST_HEAD = ["params", "causal", "latency ms", "MMAC/s", "state KB", "RTF"]


def tables(res, out, cfg, log):
    d = int(need(cfg, "report.decimals"))
    main = need(cfg, "report.main")
    cols = res.sources + [AVG]
    md = []
    for metric in res.metrics:
        rows = []
        for g in res.groups:
            c, s = res.cost(g), res.score(g, metric)
            row = {"model": name(g), "seeds": c["seeds"], **{k: c[k] for k in
                   ("params", "causal", "latency_ms", "mmac_per_s", "state_kb", "RTF")}}
            for src in cols:
                row[f"{src}_mean"], row[f"{src}_std"] = round(s[src][0], 4), s[src][1] and round(s[src][1], 4)
            rows.append(row)
        with open(os.path.join(out, f"table_{metric}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        pooled = "median" if res.agg[metric] == "median" else "mean"
        md += [f"## {metric} (dB, {pooled} over tracks, mean ± std over seeds; avg = mean over sources)", "",
               "| model | seeds | " + " | ".join(COST_HEAD + cols) + " |",
               "|---" * (2 + len(COST_HEAD) + len(cols)) + "|"]
        for g in res.groups:
            s = res.score(g, metric)
            md.append(f"| {name(g)} | {res.cost(g)['seeds']} | " + " | ".join(
                cost_cells(res.cost(g), d) + [pm(s[c][0], s[c][1], d) for c in cols]) + " |")
        md.append("")
        if metric == main:
            log.rule(f"{metric} · mean ± std over seeds")
            log.info("  " + f"{'model':<22}" + "".join(f"{c:>16}" for c in cols))
            for g in res.groups:
                s = res.score(g, metric)
                log.info("  " + f"{name(g):<22}" + "".join(f"{pm(s[c][0], s[c][1], d):>16}" for c in cols))
    latex(res, out, cfg, main, d)
    return md


def latex(res, out, cfg, metric, d):
    cols = res.sources + [AVG]
    scores = {g: res.score(g, metric) for g in res.groups}
    best = {c: max(scores[g][c][0] for g in res.groups) for c in cols}
    lines = [r"\begin{tabular}{l r c r r " + "c " * len(cols) + "}", r"\toprule",
             "Model & Params & Causal & Latency (ms) & MMAC/s & " + " & ".join(c.capitalize() for c in cols)
             + r" \\", r"\midrule"]
    for g in res.groups:
        c = res.cost(g)
        cells = []
        for col in cols:
            mean, std, _ = scores[g][col]
            v = f"{mean:.{d}f}" + ("" if std is None else rf" $\pm$ {std:.{d}f}")
            cells.append(rf"\textbf{{{v}}}" if mean == best[col] else v)
        lines.append(" & ".join([name(g).replace("_", r"\_"), f"{c['params']:,}".replace(",", "{,}"),
                                 r"\checkmark" if c["causal"] else "--", fmt(c["latency_ms"], 1).replace("n/a", "--"),
                                 fmt(c["mmac_per_s"], 1).replace("n/a", "--")] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, "tables.tex"), "w") as f:
        f.write(f"% {metric} in dB, mean ± std over seeds; src/report.py\n" + "\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------- statistics
def holm(p):
    """Holm-Bonferroni adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, dtype=float)
    ok = np.flatnonzero(~np.isnan(p))
    adj = np.full_like(p, np.nan)
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * p[k]))
        adj[k] = running
    return adj


def wilcoxon(res, out, cfg, log):
    from scipy.stats import wilcoxon as test
    metric, alpha, d = need(cfg, "report.main"), float(need(cfg, "report.alpha")), int(need(cfg, "report.decimals"))
    ref = need(cfg, "report.reference")
    if ref is None:
        ref = next((g for g in res.groups if g.startswith("run:")), None)
    if ref is None or len(res.groups) < 2:
        return []
    if ref not in res.groups:
        raise KeyError(f"report.reference {ref!r} is not one of {list(res.groups)}")
    a = res.group_tracks(ref, metric)
    rows = []
    for g in res.groups:
        if g == ref:
            continue
        b = res.group_tracks(g, metric)
        for s in res.sources + [AVG]:
            tracks = sorted(set(a[s]) & set(b[s]))
            x, y = np.array([a[s][t] for t in tracks]), np.array([b[s][t] for t in tracks])
            try:
                p = float(test(x, y).pvalue)
            except ValueError:                                  # e.g. every difference is zero
                p = float("nan")
            rows.append({"reference": name(ref), "model": name(g), "source": s, "tracks": len(tracks),
                         "median_diff": round(float(np.median(x - y)), 4), "wins": int((x > y).sum()), "p": p})
    for row, q in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"], row["significant"] = q, bool(q < alpha)
    with open(os.path.join(out, "wilcoxon.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    md = [f"## Wilcoxon signed-rank: {name(ref)} vs others ({metric}, paired over tracks, seed-averaged, "
          f"Holm-corrected, alpha {alpha})", "",
          "| model | source | tracks | median diff (dB) | wins | p | p (Holm) | significant |", "|---" * 8 + "|"]
    for r in rows:
        md.append(f"| {r['model']} | {r['source']} | {r['tracks']} | {r['median_diff']:+.{d}f} | "
                  f"{r['wins']}/{r['tracks']} | {r['p']:.2g} | {r['p_holm']:.2g} | {'yes' if r['significant'] else 'no'} |")
    log.info(f"  wilcoxon: {sum(r['significant'] for r in rows)}/{len(rows)} significant vs {name(ref)}")
    return md + [""]


# ------------------------------------------------------------------------------------------------ figures
class Figures:
    def __init__(self, res, out, cfg):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f = need(cfg, "report.figures")
        self.plt, self.res, self.out, self.cfg = plt, res, out, cfg
        self.ext, self.dpi = f["format"], int(f["dpi"])
        self.width, self.row = float(f["width"]), float(f["row_height"])
        self.spec = {k: float(v) for k, v in need(cfg, "figures.spec").items()}
        self.main = need(cfg, "report.main")

    def save(self, fig, stem):
        fig.savefig(os.path.join(self.out, f"{stem}.{self.ext}"), dpi=self.dpi, bbox_inches="tight")
        self.plt.close(fig)

    def box(self):
        res, cols = self.res, self.res.sources + [AVG]
        fig, axes = self.plt.subplots(1, len(cols), figsize=(self.width, 2 * self.row), sharey=True)
        data = {g: res.group_tracks(g, self.main) for g in res.groups}
        for ax, s in zip(axes, cols):
            ax.boxplot([list(data[g][s].values()) for g in res.groups], showfliers=True)
            ax.set_xticks(range(1, len(res.groups) + 1), [name(g) for g in res.groups], rotation=60, ha="right",
                          fontsize="small")
            ax.set_title(s)
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel(f"{self.main} (dB), per track")
        self.save(fig, f"box_{self.main}")

    def pareto(self):
        res = self.res
        panels = [("params", "parameters"), ("mmac_per_s", "MMAC / s")]
        fig, axes = self.plt.subplots(1, 2, figsize=(self.width, 2 * self.row), sharey=True)
        for ax, (key, label) in zip(axes, panels):
            for g in res.groups:
                x = res.cost(g)[key]
                if not x:                                        # n/a or 0 (mixture) has no place on a log axis
                    continue
                mean, std, _ = res.score(g, self.main)[AVG]
                ax.errorbar(x, mean, yerr=std or 0, fmt="o", capsize=3)
                ax.annotate(name(g), (x, mean), textcoords="offset points", xytext=(4, 4), fontsize="small")
            ax.set_xscale("log")
            ax.set_xlabel(label)
            ax.grid(alpha=0.3, which="both")
        axes[0].set_ylabel(f"{self.main} avg (dB)")
        self.save(fig, "pareto")

    def curves(self):
        runs = project_path(need(self.cfg, "run.out"))
        found = [(g, spec[4:]) for g, specs in self.res.groups.items() for spec in specs if spec.startswith("run:")
                 and os.path.exists(os.path.join(runs, spec[4:], "valid.csv"))]
        if not found:
            return
        cols = self.res.sources
        fig, axes = self.plt.subplots(1, 1 + len(cols), figsize=(self.width, 2 * self.row), layout="constrained")
        colors = {g: f"C{i}" for i, g in enumerate(self.res.groups)}
        for g, run in found:
            kw = dict(color=colors[g], lw=1, alpha=0.8)
            tr = os.path.join(runs, run, "train.csv")
            if os.path.exists(tr):
                t = read_csv(tr)
                axes[0].plot([int(r["step"]) for r in t], [float(r["loss"]) for r in t], **kw)
            v = read_csv(os.path.join(runs, run, "valid.csv"))
            for ax, s in zip(axes[1:], cols):
                ax.plot([int(r["step"]) for r in v], [float(r[s]) for r in v], marker=".", **kw)
        axes[0].set_title("train loss", fontsize="small")
        axes[1].set_ylabel("valid SDR (dB)", fontsize="small")
        for ax, s in zip(axes[1:], cols):
            ax.set_title(s, fontsize="small")
        for ax in axes:
            ax.set_xlabel("step", fontsize="small")
            ax.tick_params(labelsize="small")
            ax.grid(alpha=0.3)
        shown = list(dict.fromkeys(g for g, _ in found))
        fig.legend([self.plt.Line2D([], [], color=colors[g]) for g in shown], [name(g) for g in shown],
                   loc="outside upper center", ncol=len(shown), fontsize="small")
        self.save(fig, "curves")

    def _stft_db(self, x, ref_max):
        import torch
        n, h = int(self.spec["n_fft"]), int(self.spec["hop"])
        X = torch.stft(torch.from_numpy(x).float(), n, h, window=torch.hann_window(n), return_complex=True).abs()
        with np.errstate(divide="ignore"):                      # log10(0) = -inf, clipped to floor_db
            return np.maximum(20 * np.log10(X.numpy() / ref_max), self.spec["floor_db"])

    def _spec(self, ax, x, sr, start, ref_max):
        S = self._stft_db(x, ref_max)
        t = start + np.arange(S.shape[1]) * self.spec["hop"] / sr
        f = np.arange(S.shape[0]) * sr / self.spec["n_fft"] / 1000
        return ax.pcolormesh(t, f, S, shading="auto", cmap="magma", vmin=self.spec["floor_db"], vmax=0,
                             rasterized=True)

    def _peak(self, x):
        import torch
        n, h = int(self.spec["n_fft"]), int(self.spec["hop"])
        return float(torch.stft(torch.from_numpy(x).float(), n, h, window=torch.hann_window(n),
                                return_complex=True).abs().max()) or 1.0     # silent excerpt: any reference

    def examples(self):
        import soundfile as sf
        ex_start = float(need(self.cfg, "evaluate.examples.start"))
        for d in self.res.dirs:
            for track_dir in sorted(glob.glob(os.path.join(d, "examples", "*"))):
                track = os.path.basename(track_dir)
                mix, sr = sf.read(os.path.join(track_dir, "mixture.wav"), dtype="float32")
                peak = self._peak(mix)
                # one column per model: its first seed with an excerpt in this folder
                models = [next(s for s in specs if os.path.isdir(os.path.join(track_dir, file_name(s))))
                          for specs in self.res.groups.values()
                          if any(os.path.isdir(os.path.join(track_dir, file_name(s))) for s in specs)]
                cols = ["reference"] + [file_name(s) for s in models]
                titles = ["reference"] + [name(s) for s in models]
                srcs = self.res.sources
                fig, axes = self.plt.subplots(1 + len(srcs), len(cols), sharex=True, sharey=True, squeeze=False,
                                              figsize=(max(self.width, 1.6 * len(cols)), self.row * (1 + len(srcs))))
                self._spec(axes[0, 0], mix, sr, ex_start, peak)
                axes[0, 0].set_title("mixture", fontsize="small")
                for ax in axes[0, 1:]:
                    ax.axis("off")
                for j, (c, title) in enumerate(zip(cols, titles)):
                    for i, s in enumerate(srcs):
                        y, _ = sf.read(os.path.join(track_dir, c, s + ".wav"), dtype="float32")
                        self._spec(axes[1 + i, j], y, sr, ex_start, peak)
                        if i == 0:
                            axes[1, j].set_title(title, fontsize="small")
                    for i, s in enumerate(srcs):
                        axes[1 + i, 0].set_ylabel(f"{s}\nkHz", fontsize="small")
                for ax in axes[-1]:
                    ax.set_xlabel("time (s)", fontsize="small")
                fig.suptitle(track, fontsize="small")
                fig.tight_layout()
                self.save(fig, f"example_{track}")
                for s in models:
                    for npz in sorted(glob.glob(os.path.join(track_dir, file_name(s), "trace_*.npz"))):
                        self._trace(np.load(npz), mix, sr, peak, track, s, os.path.basename(npz)[6:-4])

    def _trace(self, z, mix, sr, peak, track, spec, label):
        v, freqs, fr, start = z["values"], z["freqs"], float(z["frame_rate"]), float(z["start"])
        t = start + np.arange(v.shape[0]) / fr
        base = z["base"][None] if "base" in z else np.median(v, 0, keepdims=True)
        rel = np.log2(v / base)                                    # deviation from the init (else band median)
        from matplotlib.ticker import ScalarFormatter
        fig, axes = self.plt.subplots(3, 1, sharex=True, figsize=(self.width, 3 * self.row))
        a = start + np.arange(int(len(mix) / sr * fr)) / fr                   # same time axis on every panel
        fig.colorbar(self._spec(axes[0], mix, sr, start, peak), ax=axes[0], label="dB")
        axes[0].set_ylabel("mixture\nkHz")
        m = axes[1].pcolormesh(t, freqs / 1000, np.log10(v.T), shading="auto", cmap="viridis", rasterized=True)
        fig.colorbar(m, ax=axes[1], label=f"log10 {label}")
        lim = float(np.abs(rel).max()) or 1.0                                  # constant trace: any symmetric range
        m = axes[2].pcolormesh(t, freqs / 1000, rel.T, shading="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                               rasterized=True)
        fig.colorbar(m, ax=axes[2], label="log2 / init" if "base" in z else "log2 / band median")
        for ax in axes[1:]:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.set_ylabel("band (kHz)")
        axes[-1].set_xlim(a[0], a[-1] + 1 / fr)
        axes[-1].set_xlabel("time (s)")
        fig.suptitle(f"{name(spec)} · {label} · {track}", fontsize="small")
        fig.tight_layout()
        self.save(fig, f"trace_{track}_{file_name(spec)}_{label}")


# --------------------------------------------------------------------------------------------------- main
def build(dirs, out, cfg):
    os.makedirs(out, exist_ok=True)
    log = RunLog(out, int(need(cfg, "log.width")))
    res = Results(dirs, cfg)
    md = tables(res, out, cfg, log) + wilcoxon(res, out, cfg, log)
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("\n".join(md))
    fig = Figures(res, out, cfg)
    fig.box()
    fig.pareto()
    fig.curves()
    fig.examples()
    log.info(f"  report saved to {out}")
    log.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+", help="results/<tag> folders written by src/evaluate.py")
    p.add_argument("--out", help="output folder (default with one folder: <dir>/report)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key")
    a = p.parse_args(argv)
    if a.out is None and len(a.dirs) > 1:
        sys.exit("--out is required with several results folders")
    cfg = load_run_config(["musdb", "train", "eval"], a.set)
    build(a.dirs, a.out or os.path.join(a.dirs[0], "report"), cfg)


if __name__ == "__main__":
    main()
