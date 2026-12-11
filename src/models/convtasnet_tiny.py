"""A6 "Conv-TasNet-tiny", causal (docs/00 section 2): a learned but time-invariant filterbank (Q4 vs LRF).

Conv-TasNet (Luo & Mesgarani, 2019), causal configuration, written here (no Asteroid dependency) so that it
streams with the same contract as LRF (src/models/__init__.py):
    encoder   Conv1d(1, N, L, stride L/2, no bias) + ReLU                     -> w (B, N, F), one frame per L/2
    separator cLN, 1x1 N -> B, then R repeats of X blocks with dilation 2^x:
                  1x1 B -> H, PReLU, cLN, depthwise causal conv (P taps), PReLU, cLN, 1x1 H -> B (residual)
                  and 1x1 H -> Sc (skip); sum of skips -> PReLU -> 1x1 Sc -> S N -> mask activation
    decoder   ConvTranspose1d(N, 1, L, stride L/2, no bias) of mask * w, per source, overlap-add
cLN (cumulative layer norm) normalises each frame with the mean and variance of every channel of every frame so
far, so it is causal; its running sums are part of the streaming state.

Latency: the frame ending at the newest sample overlaps the next L - L/2 samples, so delay = L/2, hop = L/2.
Receptive field: L + L/2 * R * (P - 1) * (2^X - 1) samples.

Every hyperparameter comes from configs/convtasnet_tiny.yaml (`model`).
"""
import torch, torch.nn as nn, torch.nn.functional as F

from models import register
from utils.config import need


class CumLN(nn.Module):
    """Cumulative layer norm (Luo & Mesgarani 2019, causal Conv-TasNet). x (B, C, F); state = running sums
    (sum, sum of squares, count) over all earlier frames and channels, in float64."""

    def __init__(self, C, eps):
        super().__init__()
        self.gain, self.bias, self.eps = nn.Parameter(torch.ones(C, 1)), nn.Parameter(torch.zeros(C, 1)), eps

    def forward(self, x, state):
        B, C, Fn = x.shape
        s1 = x.sum(1, dtype=torch.float64).cumsum(-1) + state[0][:, None]
        s2 = x.square().sum(1, dtype=torch.float64).cumsum(-1) + state[1][:, None]
        n = C * torch.arange(1, Fn + 1, device=x.device, dtype=torch.float64) + state[2][:, None]
        mean = s1 / n
        var = (s2 / n - mean.square()).clamp(min=0)
        y = (x - mean[:, None].to(x.dtype)) / (var[:, None].to(x.dtype) + self.eps).sqrt()
        return self.gain * y + self.bias, (s1[:, -1], s2[:, -1], n[:, -1])


class Block(nn.Module):
    """1x1 conv -> PReLU -> cLN -> depthwise causal dilated conv -> PReLU -> cLN -> residual and skip 1x1."""

    def __init__(self, Bc, H, Sc, P, dil, eps):
        super().__init__()
        self.inp, self.act1, self.n1 = nn.Conv1d(Bc, H, 1), nn.PReLU(), CumLN(H, eps)
        self.dw = nn.Conv1d(H, H, P, dilation=dil, groups=H)
        self.act2, self.n2 = nn.PReLU(), CumLN(H, eps)
        self.res, self.skip = nn.Conv1d(H, Bc, 1), nn.Conv1d(H, Sc, 1)
        self.ctx = (P - 1) * dil                                            # past frames the depthwise conv sees

    def forward(self, x, state):
        n1, past, n2 = state
        y, n1 = self.n1(self.act1(self.inp(x)), n1)
        y = torch.cat([past, y], -1)
        past = y[..., y.shape[-1] - self.ctx:]
        y, n2 = self.n2(self.act2(self.dw(y)), n2)
        return x + self.res(y), self.skip(y), (n1, past, n2)


@register("convtasnet_tiny")
class ConvTasNetTiny(nn.Module):
    def __init__(self, *, S, fs, N, L, B, H, Sc, P, X, R, mask_act, eps):
        super().__init__()
        self.fs = fs
        assert L % 2 == 0, f"encoder length L={L} must be even (stride L/2)"
        self.S, self.N, self.L, self.H, self.eps = S, N, L, H, eps
        self.hop = L // 2
        self.delay = L - self.hop
        self.mask_act = mask_act
        if mask_act not in ("softmax", "sigmoid", "relu"):
            raise ValueError(f"model.mask_act must be softmax, sigmoid or relu, got {mask_act!r}")
        self.encoder = nn.Conv1d(1, N, L, stride=self.hop, bias=False)
        self.norm = CumLN(N, eps)
        self.bottleneck = nn.Conv1d(N, B, 1)
        self.blocks = nn.ModuleList(Block(B, H, Sc, P, 2 ** x, eps) for _ in range(R) for x in range(X))
        self.out_act = nn.PReLU()
        self.out = nn.Conv1d(Sc, S * N, 1)
        self.decoder = nn.ConvTranspose1d(N, 1, L, stride=self.hop, bias=False)

    @classmethod
    def from_config(cls, cfg):
        m = lambda k: need(cfg, f"model.{k}")  # noqa: E731
        return cls(S=len(need(cfg, "dataloader.targets")), fs=int(need(cfg, "loader.sample_rate")),
                   N=int(m("N")), L=int(m("L")), B=int(m("B")), H=int(m("H")), Sc=int(m("Sc")), P=int(m("P")), X=int(m("X")), R=int(m("R")),
                   mask_act=str(m("mask_act")), eps=float(m("eps")))

    def init_state(self, Bn, dev):
        z = lambda: torch.zeros(Bn, device=dev, dtype=torch.float64)  # noqa: E731
        ln = lambda: (z(), z(), z())  # noqa: E731
        return (torch.zeros(Bn, self.delay, device=dev),                    # encoder input tail
                ln(),                                                       # input cLN
                [(ln(), torch.zeros(Bn, self.H, b.ctx, device=dev), ln()) for b in self.blocks],
                torch.zeros(Bn, self.S, self.delay, device=dev))            # decoder overlap-add tail

    def forward(self, x, state=None):
        """x (B, T), T a multiple of hop -> y (B, S, T) delayed by `delay` samples, new state."""
        Bn, T = x.shape
        assert T % self.hop == 0, f"length {T} must be a multiple of hop {self.hop}"
        tail, ln0, blocks, ola = state if state is not None else self.init_state(Bn, x.device)
        xin = torch.cat([tail, x], -1)
        w = F.relu(self.encoder(xin[:, None]))                              # (B, N, F), F = T / hop
        y, ln0 = self.norm(w, ln0)
        y = self.bottleneck(y)
        skips, new = 0, []
        for blk, st in zip(self.blocks, blocks):
            y, s, st = blk(y, st)
            skips = skips + s
            new.append(st)
        m = self.out(self.out_act(skips)).view(Bn, self.S, self.N, -1)
        m = m.softmax(1) if self.mask_act == "softmax" else torch.sigmoid(m) if self.mask_act == "sigmoid" \
            else F.relu(m)
        Fn = w.shape[-1]
        y = self.decoder((m * w[:, None]).view(Bn * self.S, self.N, Fn)).view(Bn, self.S, -1)   # T + delay
        y = torch.cat([y[..., :self.delay] + ola, y[..., self.delay:]], -1)
        return y[..., :T], (xin[:, xin.shape[-1] - self.delay:], ln0, new, y[..., T:])

    def receptive_field(self):
        """Input samples that can influence one output sample."""
        return self.L + self.hop * sum(b.ctx for b in self.blocks)

    def macs_per_second(self):
        """Real multiply-accumulates per second of audio, streaming form (one frame per hop). Counted: every
        convolution (in x out x taps), masks on the encoder output, the decoder per source. Not counted: biases,
        PReLU, cLN, the mask activation."""
        N, L, S, H = self.N, self.L, self.S, self.H
        Bc, Sc = self.bottleneck.out_channels, self.out.in_channels
        P = self.blocks[0].dw.kernel_size[0]
        per_frame = (N * L                                                  # encoder
                     + N * Bc                                               # bottleneck
                     + len(self.blocks) * (Bc * H + H * P + H * Bc + H * Sc)
                     + Sc * S * N                                           # mask conv
                     + S * N                                                # mask * w
                     + S * N * L)                                           # decoder per source
        return self.fs / self.hop * per_frame
