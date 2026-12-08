"""Training-time data augmentation for music source separation, applied per stem by RemixDataset.

All parameters come from the `augment` section of configs/musdb.yaml (no defaults in code, see
docs/02_config-rules.md); valid/test are never augmented.

    remix     each stem from its own random track and offset                         Open-Unmix, Demucs
    gain      random gain per stem, uniform in [lo, hi]                               Open-Unmix, Demucs
    downmix   p: stereo -> mono with random weights w*L + (1-w)*R instead of the mean;
              the mono counterpart of random channel swap                            Open-Unmix, Demucs
    flip      p: polarity inversion of a stem (x -> -x)                               Demucs
    speed     p: resampling speed change in `range` (pitch and tempo move together, like a tape);
              target rates snap to `snap_hz` so the resampling kernel stays small    Demucs (repitch)
    dropout   p: silence a stem (only `stems` listed), so the model also sees mixtures
              without e.g. vocals or drums

Randomness comes only from the numpy Generator passed in, so items stay deterministic in (seed, epoch, idx).
"""
from dataclasses import dataclass

import torch, torchaudio

from utils.config import need


@dataclass(frozen=True)
class Augment:
    remix: bool
    gain: tuple            # (lo, hi) or None
    downmix: float         # probability
    flip: float            # probability
    speed_p: float
    speed_range: tuple
    speed_snap_hz: int
    speed_pad: int         # samples of context on each side for the speed resampler
    dropout_p: float
    dropout_stems: tuple

    @classmethod
    def from_config(cls, cfg):
        """Full config (with `augment`) -> Augment. Every key is required."""
        g = need(cfg, "augment.gain")
        return cls(remix=bool(need(cfg, "augment.remix")),
                   gain=tuple(g) if g else None,
                   downmix=float(need(cfg, "augment.downmix")),
                   flip=float(need(cfg, "augment.flip")),
                   speed_p=float(need(cfg, "augment.speed.p")),
                   speed_range=tuple(need(cfg, "augment.speed.range")),
                   speed_snap_hz=int(need(cfg, "augment.speed.snap_hz")),
                   speed_pad=int(need(cfg, "augment.speed.pad")),
                   dropout_p=float(need(cfg, "augment.dropout.p")),
                   dropout_stems=tuple(need(cfg, "augment.dropout.stems")))

    def describe(self):
        on = []
        if self.remix: on.append("remix")
        if self.gain: on.append(f"gain{list(self.gain)}")
        if self.downmix: on.append(f"downmix(p={self.downmix})")
        if self.flip: on.append(f"flip(p={self.flip})")
        if self.speed_p: on.append(f"speed(p={self.speed_p}, {list(self.speed_range)})")
        if self.dropout_p: on.append(f"dropout(p={self.dropout_p}, {list(self.dropout_stems)})")
        return ", ".join(on) or "none"

    def draw(self, rng, stem, sr):
        """Random parameters for one stem. Always draws the same numbers in the same order,
        so switching one option on or off does not reshuffle the others."""
        u = rng.random(5)
        w = rng.random()
        g = rng.uniform(*self.gain) if self.gain else 1.0
        f = rng.uniform(*self.speed_range)
        return {
            "weights": (w, 1.0 - w) if u[0] < self.downmix else None,   # None = plain mean
            "speed_sr": self.speed_rate(sr, f) if u[1] < self.speed_p else sr,
            "gain": float(g) * (-1.0 if u[2] < self.flip else 1.0),
            "drop": stem in self.dropout_stems and u[3] < self.dropout_p,
        }

    # --- speed -------------------------------------------------------------------------------------
    def speed_rate(self, sr, factor):
        """Speed factor -> the rate to resample sr to (faster = fewer samples), snapped to speed_snap_hz."""
        return int(round(sr / factor / self.speed_snap_hz)) * self.speed_snap_hz

    def speed_input_len(self, sr, sr_to, length):
        """Samples to read at sr so that change_speed() can return `length` samples."""
        return -(-length * sr // sr_to) + 2 * self.speed_pad

    def change_speed(self, x, sr, sr_to, length):
        """x (..., n) read with speed_input_len() -> `length` samples played at sr/sr_to speed."""
        y = torchaudio.functional.resample(x, sr, sr_to)
        s = round(self.speed_pad * sr_to / sr)
        return y[..., s:s + length]


def apply_gain(x, p):
    """Gain (with polarity) and dropout for one stem; returns a new tensor."""
    if p["drop"]:
        return torch.zeros_like(x)
    return x * p["gain"]
