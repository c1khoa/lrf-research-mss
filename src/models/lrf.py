"""LRF, Liquid Resonator Filterbank: a causal, streaming source separator (A3 / A4 / A5 of docs/00).

Fast path, per sample: K bands, each a cascade of `order` identical complex one-poles
    z_i[n] = a z_i[n-1] + (1 - r) z_{i-1}[n],   a = r e^{i w},   r = exp(-1 / (tau fs)) < 1
(order 4 = gammatone, the cochlea's filter shape). BIBO-stable for any tau > 0.
Synthesis (Hohmann 2002): each band is phase-rotated and delayed so all impulse envelopes peak at `delay` samples,
then summed with per-band gains -> a near-flat bank with `delay` samples of latency.

Slow path, once per hop: a controller (`ctrl`: CfC, or a GRU cell for A2 / AB3) reads the band log-energies
and outputs
    - per-source masks, softmax over sources (the sources always sum to the bank output);
    - with `liquid`, next block's time constants tau (A4); without it tau stays at its init (A3), which is the
      physical value or, with `learn_tau0`, a learned but static value per band (AB1).

Every hyperparameter comes from configs/lrf.yaml (`model`); the old script version with the same maths is
proposal/Newpaper/lrf/model.py (outputs match it exactly, see tests/test_lrf.py).
"""
import math

import torch, torch.nn as nn

from models import register
from utils.config import need

class ERB:
    """ERB scale of Glasberg & Moore (1990); its constants come from model.erb in configs/lrf.yaml."""

    def __init__(self, rate_scale, rate_slope, bw_min, bw_div):
        self.a, self.b, self.c, self.d = rate_scale, rate_slope, bw_min, bw_div

    def rate(self, f):
        return self.a * math.log10(1 + self.b * f)

    def rate_inv(self, e):
        return (10 ** (e / self.a) - 1) / self.b

    def bandwidth(self, f):
        return self.c + f / self.d

    def space(self, lo, hi, k):
        """k centre frequencies from lo to hi, equally spaced on the ERB-rate scale."""
        a, b = self.rate(lo), self.rate(hi)
        return [self.rate_inv(a + (b - a) * i / (k - 1)) for i in range(k)]


class CfC(nn.Module):
    """Closed-form continuous-time cell (Hasani et al., 2022), default ncps form with unit time step."""

    def __init__(self, nin, nh):
        super().__init__()
        self.bb = nn.Linear(nin + nh, nh)
        self.f1, self.f2 = nn.Linear(nh, nh), nn.Linear(nh, nh)
        self.ta, self.tb = nn.Linear(nh, nh), nn.Linear(nh, nh)

    def forward(self, x, h):
        b = torch.tanh(self.bb(torch.cat([x, h], -1)))
        t = torch.sigmoid(self.ta(b) + self.tb(b))
        return torch.tanh(self.f1(b)) * (1 - t) + t * torch.tanh(self.f2(b))


@register("lrf")
class LRF(nn.Module):
    def __init__(self, *, S, fs, K, fmin, fmax, order, bw_factor, erb, delay, synth_ir_len, hop, nh, energy_div,
                 ctrl, liquid, learn_tau0, tau_range, smooth, ifeat, eps):
        super().__init__()
        self.S, self.fs, self.K, self.order, self.delay, self.hop, self.nh = S, fs, K, order, delay, hop, nh
        self.energy_div, self.liquid, self.tau_range, self.smooth, self.ifeat, self.eps = (
            energy_div, liquid, tau_range, smooth, ifeat, eps)
        self.ctrl_type, self.learn_tau0 = ctrl, learn_tau0

        # centre frequencies and physical init of the time constants
        f = torch.tensor(erb.space(fmin, fmax, K), dtype=torch.float64)
        bw = bw_factor * erb.bandwidth(f)
        tau0 = 1 / (2 * math.pi * bw)
        self.register_buffer("omega", (2 * math.pi * f / fs).float())
        if learn_tau0:                                                  # AB1: learned, then fixed in time
            self.logtau0 = nn.Parameter(torch.log(tau0).float())
        else:
            self.register_buffer("logtau0", torch.log(tau0).float())
        self.register_buffer("bw", (2 * math.pi * erb.bandwidth(f) / fs).float())  # IF features in ERB units

        # synthesis alignment and gains from the init impulse responses h_k[j] = (1-r)^n C(j+n-1, n-1) a^j
        ph, pk, g = self._synthesis(f, tau0, synth_ir_len)
        self.register_buffer("ph", ph.to(torch.complex64))
        self.register_buffer("idx", pk[:, None] + torch.arange(hop))   # read position of band k in the delay buffer
        self.g_re = nn.Parameter(g.float())                             # complex synthesis gain per band
        self.g_im = nn.Parameter(torch.zeros(K))

        # controller
        nin = 2 * K if ifeat else K
        if ctrl == "cfc":
            self.ctrl = CfC(nin, nh)
        elif ctrl == "gru":                                             # A2 / AB3: same interface (x, h) -> h
            self.ctrl = nn.GRUCell(nin, nh)
        else:
            raise ValueError(f"model.ctrl must be cfc or gru, got {ctrl!r}")
        self.mask = nn.Linear(nh, S * K)
        self.dtau = nn.Linear(nh, K)
        nn.init.zeros_(self.dtau.weight)                                # start exactly at the physical init
        nn.init.zeros_(self.dtau.bias)

        self.register_buffer("j", torch.arange(hop, dtype=torch.float32))
        self.register_buffer("ramp", (torch.arange(hop) + 1.0) / hop, persistent=False)

    @classmethod
    def from_config(cls, cfg):
        m = lambda k: need(cfg, f"model.{k}")  # noqa: E731
        return cls(S=len(need(cfg, "dataloader.targets")), fs=int(need(cfg, "loader.sample_rate")),
                   K=int(m("K")), fmin=float(m("fmin")), fmax=float(m("fmax")), order=int(m("order")),
                   bw_factor=float(m("bw_factor")), erb=ERB(**{k: float(v) for k, v in m("erb").items()}),
                   delay=int(m("delay")), synth_ir_len=int(m("synth_ir_len")),
                   hop=int(m("hop")), nh=int(m("nh")), energy_div=float(m("energy_div")), ctrl=str(m("ctrl")),
                   liquid=bool(m("liquid")), learn_tau0=bool(m("learn_tau0")), tau_range=float(m("tau_range")),
                   smooth=bool(m("smooth")), ifeat=bool(m("ifeat")),
                   eps=float(m("eps")))

    def _synthesis(self, f, tau0, L):
        """Phase rotation, envelope peak (capped at `delay`) and least-squares gains so that the bank's impulse
        response at init is close to a delta at `delay` samples."""
        n, K = self.order, self.K
        j = torch.arange(L, dtype=torch.float64)
        r = torch.exp(-1 / (tau0 * self.fs))
        hk = torch.exp(n * torch.log(1 - r)[:, None] + torch.lgamma(j + n) - torch.lgamma(j + 1) - math.lgamma(n)
                       + torch.complex(torch.log(r), 2 * math.pi * f / self.fs)[:, None] * j)
        pk = hk.abs().argmax(1).clamp(max=self.delay)
        ph = hk[torch.arange(K), pk].conj()
        ph = ph / ph.abs()
        syn = torch.stack([nn.functional.pad((ph[k] * hk[k]).real, (self.delay - int(pk[k]), 0))[:L]
                           for k in range(K)])
        target = torch.zeros(L, 1, dtype=torch.float64)
        target[self.delay] = 1
        g = torch.linalg.lstsq(syn.T, target).solution[:, 0]
        return ph, pk, g

    def init_state(self, B, dev):
        return (torch.zeros(B, self.order, self.K, dtype=torch.complex64, device=dev),  # pole states
                torch.zeros(B, self.nh, device=dev),                                    # CfC state
                self.logtau0.expand(B, -1).clone(),                                     # current log tau
                torch.zeros(B, self.S, self.K, self.delay, device=dev),                 # synthesis delay lines
                torch.full((B, self.S, self.K), 1.0 / self.S, device=dev))              # last masks

    def _bank(self, X, z0, logtau):
        """One hop through the pole cascade, as FFT convolutions with a^j plus the decayed carried-in state.
        X (B, 2H) FFT of the block -> band signals z (B, K, H) and the new pole states."""
        inv = 1.0 / (logtau.exp() * self.fs)                            # 1 / (tau fs), (B, K)
        loga = torch.complex(-inv, self.omega.expand(inv.shape[0], -1))
        pw = torch.exp(loga[..., None] * self.j)                        # a^j, (B, K, H)
        Pw = torch.fft.fft(pw, n=2 * self.hop)
        gain = (1 - torch.exp(-inv))[..., None]
        carry = pw * torch.exp(loga)[..., None]
        U, last = X[:, None], []
        for i in range(self.order):
            z = gain * torch.fft.ifft(U * Pw)[..., :self.hop] + carry * z0[:, i, :, None]
            last.append(z[..., -1])
            U = torch.fft.fft(z, n=2 * self.hop)
        return z, torch.stack(last, 1)

    def _features(self, z):
        """Controller input: log band power, plus (ifeat) the instantaneous-frequency deviation in ERB units."""
        P = z.real.square().add(z.imag.square())
        e = torch.log(P.mean(-1) + self.eps) / self.energy_div
        if not self.ifeat:
            return e
        # detached: the h -> tau -> bank -> IF -> h loop made BPTT explode (x1.8 per frame); no angle(): finite on silence
        zd = z.detach()
        s = (zd[..., 1:] * zd[..., :-1].conj()).sum(-1) * torch.exp(-1j * self.omega) / (P.detach().sum(-1) + self.eps)
        return torch.cat([e, s.imag / self.bw], -1)

    def forward(self, x, state=None, trace=False):
        """x (B, T), T a multiple of hop -> y (B, S, T) delayed by `delay` samples, new state[, trace].
        trace=True also returns the time constants used for every block (see models/__init__.py)."""
        B, T = x.shape
        H = self.hop
        assert T % H == 0, f"length {T} must be a multiple of hop {H}"
        z0, h, logtau, buf, mp = state if state is not None else self.init_state(B, x.device)
        X = torch.fft.fft(x.view(B, -1, H), n=2 * H)                    # one FFT for all blocks
        idx = self.idx.expand(B, self.S, -1, -1)
        ys, taus = [], []
        for t in range(X.shape[1]):
            z, z0 = self._bank(X[:, t], z0, logtau)
            h = self.ctrl(self._features(z), h)
            m = self.mask(h).view(B, self.S, self.K).softmax(1)          # partition of unity over sources

            z = z * self.ph[:, None]                                     # synthesis: rotate, weight, delay, sum
            band = self.g_re[:, None] * z.real - self.g_im[:, None] * z.imag
            mm = mp[..., None] + (m - mp)[..., None] * self.ramp if self.smooth else m[..., None]
            mp = m
            buf = torch.cat([buf, mm * band[:, None]], -1)               # (B, S, K, delay + H)
            ys.append(buf.gather(-1, idx).sum(2))
            buf = buf[..., H:]

            if trace:
                taus.append(logtau)
            if self.liquid:                                              # next block's time constants
                logtau = self.logtau0 + self.tau_range * torch.tanh(self.dtau(h))
        y = torch.cat(ys, -1)
        out = (y, (z0, h, logtau, buf, mp))
        if not trace:
            return out
        return out + ({"tau_ms": {"values": torch.stack(taus, 1).exp() * 1000,          # (B, F, K)
                                  "base": self.logtau0.exp() * 1000,                    # physical init tau0
                                  "freqs": self.omega * self.fs / (2 * math.pi),
                                  "frame_rate": self.fs / self.hop}},)

    def macs_per_second(self):
        """Real multiply-accumulates per second of audio of the streaming form (per-sample recursion, as on a
        microcontroller; the FFT blocks of forward() compute the same thing). Counted: complex products as 4 MACs,
        real x complex as 2, every Linear as in x out. Not counted: additions without a product, biases, and the
        elementwise nonlinearities (exp, log, tanh, sigmoid, softmax; with `liquid` also the per-hop exp/cos/sin
        that turn tau into the pole coefficients)."""
        K, S, n, nh = self.K, self.S, self.order, self.nh
        per_sample = (K * (4 * n + 1 + 2 * (n - 1))        # cascade: a z (complex) + (1 - r) u (real in, then complex)
                      + 2 * K                              # band power |z|^2 for the controller
                      + (4 * K if self.ifeat else 0)       # z[n] conj(z[n-1]) for the IF feature
                      + 2 * K                              # synthesis: Re(c z), gain and phase folded into one complex c
                      + S * K                              # per-source masks
                      + (S * K if self.smooth else 0))     # mask ramp within the hop
        nin = 2 * K if self.ifeat else K
        rnn = (nin + nh) * nh + 4 * nh * nh if self.ctrl_type == "cfc" else 3 * (nin + nh) * nh
        per_hop = (rnn                                     # CfC: bb, f1, f2, ta, tb; GRU: 3 gates on [x, h]
                   + nh * S * K                            # mask head
                   + (nh * K if self.liquid else 0)        # tau head
                   + (K if self.ifeat else 0))             # IF normalisation by the ERB bandwidth
        return self.fs * per_sample + self.fs / self.hop * per_hop
