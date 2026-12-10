"""Per-track figures: what the model heard, what it did inside (trace, e.g. LRF's tau), what it produced.
Used by the validation of src/training/trainer.py and by src/evaluate.py; settings in configs/train.yaml `figures`.

One folder per track:
    overview.png          whole track, light: mixture STFT, trace change over time, trace vs stem energy;
                          the chosen segments are boxed
    <a>-<b>s/stft.png     segment: mixture and every stem, ground truth (left) | inference (right): STFT
    <a>-<b>s/wave.png     the same layout with waveforms
    <a>-<b>s/tau.png      segment (models with a trace): mixture STFT, then the trace change per band group
                          and the energy strips of the ground-truth stems, full width
    <a>-<b>s/tau_map.png  segment: heatmaps, relative to the init and change over time
    <a>-<b>s/audio/       segment wavs: mixture, ref_<stem>, est_<stem>
Segments (figures.segments): fixed starts, plus the `auto` windows where the trace changes most.
Every panel has the same width:height ratio (figures.panel_aspect); a figure grows downwards with its panels.

Trace panels, for a trace v (frames x bands) such as tau:
    relative to init  log2(v / base): how far training moved each band from its init (mostly constant in time)
    change over time  log2(v / median of the band over the track): the content-driven part
"""
import os

import numpy as np, soundfile as sf, torch


def _plt(font_size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.size"] = font_size
    return plt


class TrackFigure:
    def __init__(self, fcfg, sr):
        """fcfg = need(cfg, "figures")."""
        self.sr, self.ext, self.dpi = sr, fcfg["format"], int(fcfg["dpi"])
        self.width, self.aspect = float(fcfg["width"]), float(fcfg["panel_aspect"])
        self.font = float(fcfg["font_size"])
        self.points = int(fcfg["wave_points"])
        self.env = {k: float(v) / 1000 for k, v in fcfg["envelope_ms"].items()}
        self.n_fft, self.hop = int(fcfg["spec"]["n_fft"]), int(fcfg["spec"]["hop"])
        self.floor = float(fcfg["spec"]["floor_db"])
        self.pct = float(fcfg["trace_percentile"])
        tc = fcfg["tau"]
        self.groups = [float(f) for f in tc["band_groups_hz"]]
        self.group_colors = list(tc["group_colors"])
        assert len(self.group_colors) >= len(self.groups) + 1, "figures.tau.group_colors: one colour per band group"
        self.smooth, self.strip = float(tc["smooth_ms"]) / 1000, float(tc["strip_height"])
        seg = fcfg["segments"]
        self.seg, self.starts, self.auto = float(seg["seconds"]), [float(s) for s in seg["starts"]], int(seg["auto"])
        self.audio = bool(seg["audio"])

    # ------------------------------------------------------------------------------------------ helpers
    def _stft(self, x):
        X = torch.stft(torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32), self.n_fft, self.hop,
                       window=torch.hann_window(self.n_fft), return_complex=True)
        return X.abs().numpy()

    def _spec(self, ax, x, peak, a):
        mag = self._stft(x)
        with np.errstate(divide="ignore"):                       # log10(0) = -inf, clipped to the floor
            db = np.maximum(20 * np.log10(mag / peak), self.floor)
        ax.imshow(db, origin="lower", aspect="auto", cmap="magma", vmin=self.floor, vmax=0,
                  extent=[a, a + len(x) / self.sr, 0, self.sr / 2000], interpolation="nearest", rasterized=True)
        ax.set_ylabel("kHz", fontsize="x-small")

    def _wave(self, ax, x, lim, color, a):
        """min / max per column: long signals drawn with `wave_points` columns."""
        n = max(1, len(x) // self.points)
        m = len(x) // n * n
        blocks = np.asarray(x[:m]).reshape(-1, n)
        t = a + (np.arange(blocks.shape[0]) * n + n / 2) / self.sr
        ax.fill_between(t, blocks.min(1), blocks.max(1), color=color, lw=0, rasterized=True)
        ax.set_ylim(-lim, lim)
        ax.set_yticks([])

    def _envelope_db(self, x, win, a):
        n = max(1, int(win * self.sr))
        m = len(x) // n * n
        rms = np.sqrt(np.mean(np.asarray(x[:m]).reshape(-1, n) ** 2, 1))
        with np.errstate(divide="ignore"):
            return a + (np.arange(len(rms)) + 0.5) * n / self.sr, np.maximum(20 * np.log10(rms), self.floor)

    def _lim(self, d):
        """Symmetric range from a percentile of |d|: the first block always runs at the init and would
        otherwise stretch the scale. Constant trace: any range."""
        return float(np.percentile(np.abs(d), self.pct)) or float(np.abs(d).max()) or 1.0

    @staticmethod
    def _band_axis(ax, freqs):
        k = np.linspace(0, len(freqs) - 1, 5).round().astype(int)
        ax.set_yticks(k, [f"{freqs[i] / 1000:.2g}" for i in k], fontsize="x-small")
        ax.set_ylabel("band kHz", fontsize="x-small")

    @staticmethod
    def _cbar(fig, ax, m, label):
        cax = ax.inset_axes([1.005, 0, 0.006, 1])              # outside the axes: panel widths stay aligned
        cb = fig.colorbar(m, cax=cax)
        cb.set_label(label, fontsize="x-small")
        cb.ax.tick_params(labelsize="x-small")

    def _heat(self, fig, ax, d, t, a, b, cmap, label, sym):
        fr = float(t["frame_rate"])
        fa, fb = int(round(a * fr)), int(round(b * fr))
        d = d[fa:fb]
        kw = dict(vmin=-self._lim(d), vmax=self._lim(d)) if sym else {}
        m = ax.imshow(d.T, origin="lower", aspect="auto", cmap=cmap, extent=[fa / fr, fb / fr, -0.5, d.shape[1] - 0.5],
                      interpolation="nearest", rasterized=True, **kw)
        self._cbar(fig, ax, m, label)
        self._band_axis(ax, np.asarray(t["freqs"]))

    @staticmethod
    def _change(t):
        v = np.asarray(t["values"])
        return np.log2(v / np.median(v, 0, keepdims=True))

    def _strip_heights(self, h, n):
        """Heights of the trace strip and n stem strips that together take one panel height h."""
        unit = h / (self.strip + n)
        return [self.strip * unit] + [unit] * n

    def _versus(self, fig, cells, name, t, ref, targets, a, b, win, sharex):
        """Strips under the mixture STFT, same time axis: the trace change per band group (smoothed), then the RMS
        envelope of every ground-truth stem. cells: 1 + len(targets) cells of the main grid (one column, so the
        strips line up with the STFT above). Returns the axes (top first)."""
        fr = float(t["frame_rate"])
        sa, sb = int(a * self.sr), int(b * self.sr)
        fa, fb = int(round(a * fr)), int(round(b * fr))
        ax = fig.add_subplot(cells[0], sharex=sharex)
        change, freqs = self._change(t), np.asarray(t["freqs"])
        n = max(1, int(round(self.smooth * fr)))
        edges = [-np.inf] + self.groups + [np.inf]
        names = [f"< {self._hz(edges[1])}"] + [f"{self._hz(lo)} - {self._hz(hi)}" for lo, hi in zip(edges[1:-2], edges[2:-1])] \
            + [f"> {self._hz(edges[-2])}"]
        lines = []
        for g, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            band = (freqs >= lo) & (freqs < hi)
            if not band.any():
                continue
            c = np.convolve(change[:, band].mean(1), np.ones(n) / n, mode="same")[fa:fb]
            ax.plot((np.arange(fa, fa + len(c)) + 0.5) / fr, c, color=self.group_colors[g], lw=1.2,
                    label=f"{names[g]} ({band.sum()} bands)")
            lines.append(c)
        ax.axhline(0, color="k", lw=0.5, ls=":")
        lim = self._lim(np.concatenate(lines)) if lines else 1.0
        ax.set_ylim(-1.1 * lim, 1.1 * lim)
        ax.set_ylabel(f"log2 {name}\n/ median", fontsize="x-small")
        ax.legend(fontsize="xx-small", ncol=len(lines), loc="upper left", framealpha=0.85)
        ax.set_title(f"{name} change per band group (smoothed {self.smooth * 1000:.0f} ms) and energy of the "
                     f"ground-truth stems", fontsize="small", loc="left")
        axes = [ax]
        env = [self._envelope_db(ref[k, sa:sb], win, a) for k in range(len(targets))]
        top = max(float(e.max()) for _, e in env)
        for k, (s, (te, e)) in enumerate(zip(targets, env)):
            ax = fig.add_subplot(cells[1 + k], sharex=sharex)
            ax.fill_between(te, self.floor, e, color=f"C{k}", lw=0, alpha=0.8)
            ax.set_ylim(top + self.floor / 2, top)                   # the top -floor/2 dB of the loudest stem
            ax.set_yticks([])
            ax.text(0.003, 0.92, s, transform=ax.transAxes, fontsize="x-small", va="top",
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
            axes.append(ax)
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
        return axes

    @staticmethod
    def _hz(f):
        return f"{f / 1000:g} kHz" if f >= 1000 else f"{f:g} Hz"

    def _save(self, fig, path, title):
        for ax in fig.axes:
            ax.tick_params(labelsize="x-small")
        fig.suptitle(title, fontsize="small")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(f"{path}.{self.ext}", dpi=self.dpi)
        _plt(self.font).close(fig)

    def _panel_height(self, widths, span):
        """Height (inches) that makes a panel panel_aspect times wider than tall: the whole width if it spans the
        columns, else the widest column."""
        return self.width * (1 if span else max(widths) / sum(widths)) / self.aspect

    def _figure(self, heights, widths):
        plt = _plt(self.font)
        fig = plt.figure(figsize=(self.width, sum(heights)), layout="constrained")
        return fig, fig.add_gridspec(len(heights), len(widths), height_ratios=heights, width_ratios=widths)

    def _grid(self, spans, cols):
        """spans: per row, True = one panel across all columns, False = one panel per column (equal widths)."""
        widths = [1.0] * cols
        return self._figure([self._panel_height(widths, span) for span in spans], widths)

    # ----------------------------------------------------------------------------------------- segments
    def segments(self, trace, dur):
        """[(a, b)] seconds: the fixed starts that fit in the track, then the `auto` windows (whole seconds, no
        overlap with earlier ones) with the largest mean |trace change| (first trace; skips block 0, run at init)."""
        L = min(self.seg, dur)
        out = [(s, s + L) for s in self.starts if s + L <= dur]
        want = len(out) + (self.auto if trace else 0)
        if self.auto and trace:
            t = next(iter(trace.values()))
            fr = float(t["frame_rate"])
            act = np.abs(self._change(t)).mean(1)
            act[0] = 0.0
            cs = np.concatenate([[0.0], np.cumsum(act)])
            w = int(L * fr)
            starts = np.arange(0, int(dur - L) + 1)                      # whole seconds
            score = np.array([cs[min(int(s * fr) + w, len(act))] - cs[min(int(s * fr), len(act))] for s in starts])
            for s in starts[np.argsort(-score, kind="stable")]:
                if len(out) >= want:
                    break
                if all(s + L <= a or s >= b for a, b in out):
                    out.append((float(s), float(s) + L))
        return out

    # ------------------------------------------------------------------------------------------- figures
    def draw(self, folder, mix, ref, est, targets, trace=None, scores=None, title=""):
        """mix (T,), ref / est (S, T) numpy; trace = separate(..., trace=True)[1] or None;
        scores {target: dB} shown in the estimate titles. Returns the list of written files."""
        dur = len(mix) / self.sr
        peak = float(self._stft(mix).max()) or 1.0                       # silent track: any reference level
        segs = self.segments(trace, dur)
        files = [self.overview(os.path.join(folder, "overview"), mix, ref, targets, trace, segs, peak, title)]
        for a, b in segs:
            sub = os.path.join(folder, f"{a:03.0f}-{b:03.0f}s")
            for kind in ("stft", "wave"):
                files.append(self.stems(os.path.join(sub, kind), kind, mix, ref, est, targets, scores, a, b, peak,
                                        title))
            if trace:
                files.append(self.tau(os.path.join(sub, "tau"), mix, ref, targets, trace, a, b, peak, title))
                files.append(self.tau_map(os.path.join(sub, "tau_map"), trace, a, b, title))
            if self.audio:
                sa, sb = int(a * self.sr), int(b * self.sr)
                os.makedirs(os.path.join(sub, "audio"), exist_ok=True)
                sf.write(os.path.join(sub, "audio", "mixture.wav"), mix[sa:sb], self.sr)
                for k, s in enumerate(targets):
                    sf.write(os.path.join(sub, "audio", f"ref_{s}.wav"), ref[k, sa:sb], self.sr)
                    sf.write(os.path.join(sub, "audio", f"est_{s}.wav"), est[k, sa:sb], self.sr)
        return files

    def overview(self, path, mix, ref, targets, trace, segs, peak, title):
        dur = len(mix) / self.sr
        traces = list((trace or {}).items())
        h, n = self._panel_height([1.0], True), len(targets)
        fig, gs = self._figure([h] + sum(([h] + self._strip_heights(h, n) for _ in traces), []), [1.0])
        ax0 = fig.add_subplot(gs[0])
        self._spec(ax0, mix, peak, 0.0)
        ax0.set_title("mixture (boxes: segments drawn in detail)", fontsize="small", loc="left")
        axes = [ax0]
        for i, (name, t) in enumerate(traces):
            r = 1 + i * (2 + n)
            ax = fig.add_subplot(gs[r], sharex=ax0)
            self._heat(fig, ax, self._change(t), t, 0.0, dur, "RdBu_r", "log2 / band median", True)
            ax.set_title(f"{name}: change over time (red = longer, blue = shorter)", fontsize="small", loc="left")
            cells = [gs[r + 1 + k] for k in range(1 + n)]
            axes += [ax] + self._versus(fig, cells, name, t, ref, targets, 0.0, dur, self.env["overview"], ax0)
        for ax in axes:
            for a, b in segs:
                ax.axvspan(a, b, fill=False, ec="cyan" if ax is ax0 else "k", lw=1.2)
        for a, b in segs:
            ax0.text(a, self.sr / 2000, f" {a:.0f}-{b:.0f}s", color="cyan", fontsize="x-small", va="top")
        axes[-1].set_xlabel("time (s)", fontsize="x-small")
        ax0.set_xlim(0, dur)
        self._save(fig, path, f"{title} · overview")
        return f"{path}.{self.ext}"

    def stems(self, path, kind, mix, ref, est, targets, scores, a, b, peak, title):
        """kind "stft" or "wave": mixture across the top, then one row per stem: ground truth | inference."""
        sa, sb = int(a * self.sr), int(b * self.sr)
        lim = float(np.abs(np.concatenate([mix[None, sa:sb], ref[:, sa:sb], est[:, sa:sb]])).max()) or 1.0
        fig, gs = self._grid([True] + [False] * len(targets), 2)

        def panel(ax, x, color):
            if kind == "stft":
                self._spec(ax, x[sa:sb], peak, a)
            else:
                self._wave(ax, x[sa:sb], lim, color, a)

        first = fig.add_subplot(gs[0, :])
        panel(first, mix, "0.3")
        first.set_title("mixture", fontsize="small", loc="left")
        for k, s in enumerate(targets):
            for j, (x, side) in enumerate([(ref[k], "ground truth"), (est[k], "inference")]):
                ax = fig.add_subplot(gs[1 + k, j], sharex=first)
                panel(ax, x, f"C{k}")
                ax.set_title(f"{s} · {side}" + (f" · {scores[s]:.2f} dB (whole track)"
                                                if side == "inference" and scores and s in scores else ""),
                             fontsize="small", loc="left")
                if k == len(targets) - 1:
                    ax.set_xlabel("time (s)", fontsize="x-small")
        first.set_xlim(a, b)
        self._save(fig, path, f"{title} · {a:.0f}-{b:.0f} s · {'STFT' if kind == 'stft' else 'waveform'}")
        return f"{path}.{self.ext}"

    def tau(self, path, mix, ref, targets, trace, a, b, peak, title):
        """The figure to read, full width, per trace: mixture STFT, then the change per band group + the energy
        strips of every ground-truth stem (that block is as tall as the STFT, both panel_aspect)."""
        sa, sb = int(a * self.sr), int(b * self.sr)
        traces = list(trace.items())
        h, n = self._panel_height([1.0], True), len(targets)
        fig, gs = self._figure(sum(([h] + self._strip_heights(h, n) for _ in traces), []), [1.0])
        first = None
        for i, (name, t) in enumerate(traces):
            r = i * (2 + n)
            spec = fig.add_subplot(gs[r], sharex=first)
            first = first or spec
            self._spec(spec, mix[sa:sb], peak, a)
            spec.set_title("mixture", fontsize="small", loc="left")
            strips = self._versus(fig, [gs[r + 1 + k] for k in range(1 + n)], name, t, ref, targets, a, b,
                                  self.env["segment"], first)
        strips[-1].set_xlabel("time (s)", fontsize="x-small")
        first.set_xlim(a, b)
        self._save(fig, path, f"{title} · {a:.0f}-{b:.0f} s · {', '.join(n for n, _ in traces)}")
        return f"{path}.{self.ext}"

    def tau_map(self, path, trace, a, b, title):
        """Heatmaps per trace, full width, one panel_aspect panel each: relative to the init (when the trace has a
        base), then the change over time against the band median."""
        traces = list(trace.items())
        rows = [(name, t, kind) for name, t in traces for kind in (("init", "change") if "base" in t else ("change",))]
        fig, gs = self._grid([True] * len(rows), 1)
        first = None
        for r, (name, t, kind) in enumerate(rows):
            ax = fig.add_subplot(gs[r], sharex=first)
            first = first or ax
            if kind == "init":
                v = np.asarray(t["values"])
                self._heat(fig, ax, np.log2(v / np.asarray(t["base"])[None]), t, a, b, "RdBu_r", "log2 / init", True)
                ax.set_title(f"{name} relative to the init (red = longer, blue = shorter)", fontsize="small",
                             loc="left")
            else:
                self._heat(fig, ax, self._change(t), t, a, b, "RdBu_r", "log2 / band median", True)
                ax.set_title(f"{name} change over time (vs the band's median over the track)", fontsize="small",
                             loc="left")
        ax.set_xlabel("time (s)", fontsize="x-small")
        first.set_xlim(a, b)
        self._save(fig, path, f"{title} · {a:.0f}-{b:.0f} s · {', '.join(n for n, _ in traces)} maps")
        return f"{path}.{self.ext}"
