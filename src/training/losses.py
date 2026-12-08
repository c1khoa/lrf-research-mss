"""Training loss: L1 on the waveform + multi-resolution STFT magnitude L1 (section `loss` of train.yaml)."""
import torch, torch.nn.functional as F

from utils.config import need


class SeparationLoss(torch.nn.Module):
    """loss = wave_l1 * L1(y, s) + stft_l1 * sum_n L1(|STFT_n(y)|, |STFT_n(s)|).
    forward returns (loss, parts) with every term as a float, for logging."""

    def __init__(self, cfg):
        super().__init__()
        self.w_wave = float(need(cfg, "loss.wave_l1"))
        self.w_stft = float(need(cfg, "loss.stft_l1"))
        self.n_ffts = [int(n) for n in need(cfg, "loss.stft_n_fft")]
        self.hop_div = int(need(cfg, "loss.stft_hop_div"))
        for n in self.n_ffts:  # buffers follow .to(device)
            self.register_buffer(f"win{n}", torch.hann_window(n), persistent=False)

    def _mag(self, x, n):
        return torch.stft(x.flatten(0, -2), n, n // self.hop_div, window=getattr(self, f"win{n}"),
                          return_complex=True).abs()

    def forward(self, y, s):
        wave = F.l1_loss(y, s)
        stft = sum(F.l1_loss(self._mag(y, n), self._mag(s, n)) for n in self.n_ffts)
        loss = self.w_wave * wave + self.w_stft * stft
        return loss, {"loss": loss.item(), "wave": wave.item(), "stft": stft.item()}
