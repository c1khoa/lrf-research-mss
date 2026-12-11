"""A1 "STFT-ERB+GRU", an RNNoise-style causal separator (docs/00 section 2): the STFT counterpart of A2.

Per hop of R samples (streaming, causal):
    1. analysis: the last N input samples, sqrt-Hann window, real FFT -> X (N/2 + 1 bins);
    2. features: log power in K triangular bands equally spaced on the ERB-rate scale (same scale, range and K as
       LRF), one value per band;
    3. controller: one GRU step, hidden nh; a linear head gives S x K band gains, softmax over sources;
    4. synthesis: band gains are interpolated linearly to the FFT bins (the same triangles, which sum to one at
       every bin), applied to X with the mixture phase, inverse FFT, sqrt-Hann window, overlap-add.

Window and gains both partition unity, so the sources always sum to the input delayed by `delay` (as in LRF).
Latency: the frame ending at the newest sample is complete after N - R more samples, so delay = N - R and
hop + delay = N samples (192 = 12 ms at 16 kHz, the same as LRF's 128 + 64).

Bands narrower than the bin spacing (low frequencies at N = 192: 83 Hz per bin) contain no bin; their feature
is the power interpolated at the band centre, so they repeat their neighbours. That is the STFT resolution
limit at this latency, which the comparison with A2 is about.

Every hyperparameter comes from configs/stft_erb_gru.yaml (`model`).
"""
import math

import torch, torch.nn as nn, torch.nn.functional as F

from models import register
from models.lrf import ERB
from utils.config import need


def hat_basis(centres, freqs):
    """(len(freqs), K) linear-interpolation weights of the band centres at each frequency: triangles that peak
    at their centre and reach zero at the neighbouring centres; flat beyond the first and last centre.
    Every row sums to one."""
    K = centres.shape[0]
    f = freqs.clamp(centres[0], centres[-1])
    k = torch.searchsorted(centres, f, right=True).clamp(1, K - 1) - 1          # c[k] <= f < c[k+1]
    t = (f - centres[k]) / (centres[k + 1] - centres[k])
    W = torch.zeros(freqs.shape[0], K, dtype=freqs.dtype)
    rows = torch.arange(freqs.shape[0])
    W[rows, k] = 1 - t
    W[rows, k + 1] += t
    return W


@register("stft_erb_gru")
class StftErbGru(nn.Module):
    # Frames per cuDNN GRU call. cuDNN refuses very long sequences (CUDNN_STATUS_NOT_SUPPORTED on whole tracks,
    # ~40k-70k frames); the GRU runs block by block with its state carried over, which gives the same output.
    # An implementation limit, not a hyperparameter (docs/02: it cannot change any result), so it is not in yaml
    # and old runs' configs still load.
    GRU_CHUNK = 16384

    def __init__(self, *, S, fs, win, hop, K, fmin, fmax, erb, nh, energy_div, eps):
        super().__init__()
        assert win > hop and win % hop == 0, f"win {win} must be a multiple of hop {hop} (and larger)"
        self.S, self.fs, self.win, self.hop, self.K, self.nh = S, fs, win, hop, K, nh
        self.delay = win - hop
        self.energy_div, self.eps = energy_div, eps
        nb = win // 2 + 1
        self.nb = nb

        # windows: sqrt-Hann analysis and synthesis, scaled so that overlap-add of win^2 is exactly one
        w = torch.hann_window(win, periodic=True, dtype=torch.float64).sqrt()
        ola = (w * w).view(-1, hop).sum(0)                                  # sum of win^2 over overlapping frames
        assert torch.allclose(ola, ola[0].expand_as(ola)), "window does not overlap-add to a constant"
        self.register_buffer("wa", w.float())
        self.register_buffer("ws", (w / ola[0]).float())
        self.register_buffer("pnorm", (w * w).sum().float())               # bin power -> power per sample

        # bands: K centres on the ERB-rate scale; synthesis = hat basis (bins x bands), rows sum to one
        c = torch.tensor(erb.space(fmin, fmax, K), dtype=torch.float64)
        fb = torch.arange(nb, dtype=torch.float64) * fs / win
        Wsyn = hat_basis(c, fb)
        # analysis = the same triangles per band, normalised to a weighted mean; empty bands interpolate at c_k
        A = Wsyn.T.clone()
        empty = A.sum(1) == 0
        if empty.any():
            A[empty] = hat_basis(fb, c[empty])
        A = A / A.sum(1, keepdim=True)
        self.register_buffer("A", A.float())                                 # (K, nb)
        self.register_buffer("Wsyn", Wsyn.float())                           # (nb, K)
        self.register_buffer("freqs", c.float())

        self.gru = nn.GRU(K, nh, batch_first=True)
        self.mask = nn.Linear(nh, S * K)

    @classmethod
    def from_config(cls, cfg):
        m = lambda k: need(cfg, f"model.{k}")  # noqa: E731
        return cls(S=len(need(cfg, "dataloader.targets")), fs=int(need(cfg, "loader.sample_rate")),
                   win=int(m("win")), hop=int(m("hop")), K=int(m("K")), fmin=float(m("fmin")),
                   fmax=float(m("fmax")), erb=ERB(**{k: float(v) for k, v in m("erb").items()}),
                   nh=int(m("nh")), energy_div=float(m("energy_div")), eps=float(m("eps")))

    def init_state(self, B, dev):
        return (torch.zeros(B, self.delay, device=dev),                    # last win - hop input samples
                torch.zeros(1, B, self.nh, device=dev),                     # GRU state
                torch.zeros(B, self.S, self.delay, device=dev))             # overlap-add tail per source

    def forward(self, x, state=None, trace=False):
        """x (B, T), T a multiple of hop -> y (B, S, T) delayed by `delay` samples, new state[, trace].
        trace=True also returns the band gains of every frame (vocals = source 0), see models/__init__.py."""
        B, T = x.shape
        R, N, D = self.hop, self.win, self.delay
        assert T % R == 0, f"length {T} must be a multiple of hop {R}"
        xin_tail, h, ola_tail = state if state is not None else self.init_state(B, x.device)
        xin = torch.cat([xin_tail, x], -1)                                  # (B, D + T)
        frames = xin.unfold(-1, N, R)                                       # (B, F, N), frame f ends at (f+1) R
        X = torch.fft.rfft(frames * self.wa, dim=-1)                        # (B, F, nb)

        P = X.real.square() + X.imag.square()
        e = torch.log(P @ self.A.T / self.pnorm + self.eps) / self.energy_div   # (B, F, K)
        hs = []
        for i in range(0, e.shape[1], self.GRU_CHUNK):
            o, h = self.gru(e[:, i:i + self.GRU_CHUNK].contiguous(), h)
            hs.append(o)
        hs = torch.cat(hs, 1)
        g = self.mask(hs).view(B, -1, self.S, self.K).softmax(2)            # (B, F, S, K)
        G = g @ self.Wsyn.T                                                 # (B, F, S, nb), sums to 1 over S

        Y = torch.fft.irfft(X[:, :, None] * G, n=N, dim=-1) * self.ws       # (B, F, S, N)
        Fn = Y.shape[1]
        y = F.fold(Y.permute(0, 2, 3, 1).reshape(B * self.S, N, Fn), output_size=(1, (Fn - 1) * R + N),
                   kernel_size=(1, N), stride=(1, R)).view(B, self.S, -1)  # overlap-add, length T + D
        y = torch.cat([y[..., :D] + ola_tail, y[..., D:]], -1)
        out = (y[..., :T], (xin[:, -D:], h, y[..., T:]))
        if not trace:
            return out
        return out + ({"gain_vocals": {"values": g[:, :, 0], "freqs": self.freqs, "frame_rate": self.fs / R}},)

    def macs_per_second(self):
        """Real multiply-accumulates per second of audio of the streaming form. Counted: windows, |X|^2, band
        analysis and gain interpolation (non-zero weights only), the GRU (3 gates on [x, h]), the mask head,
        gains on complex bins (2 each), and each real FFT / inverse FFT as 2 N log2 N (a usual estimate).
        Not counted: biases, additions without a product, log / softmax / sigmoid / tanh."""
        N, nb, K, S, nh = self.win, self.nb, self.K, self.S, self.nh
        fft = 2 * N * math.log2(N)
        per_frame = (N + fft                                    # analysis window + rfft
                     + 2 * nb                                   # |X|^2
                     + int((self.A != 0).sum())                 # band powers
                     + 3 * (K + nh) * nh                        # GRU
                     + nh * S * K                               # mask head
                     + S * int((self.Wsyn != 0).sum())          # band gains -> bin gains
                     + S * 2 * nb                               # gains on the mixture spectrum
                     + S * (fft + N))                           # irfft + synthesis window per source
        return self.fs / self.hop * per_frame
