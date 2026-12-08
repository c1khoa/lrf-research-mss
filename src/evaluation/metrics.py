"""Separation metrics: global SDR (uSDR, MDX21) and BSSEval v4 cSDR / SIR / SAR (SiSEC18)."""
import importlib.util, os

import numpy as np, torch


def sdr(est, ref, eps):
    """Global SDR in dB of one signal (torch or numpy, any shape): 10 log10(|ref|^2 / (|ref - est|^2 + eps) + eps).
    eps = eval.sdr_eps of train.yaml."""
    if isinstance(est, torch.Tensor):
        est, ref = est.double().cpu().numpy(), ref.double().cpu().numpy()
    return float(10 * np.log10((ref ** 2).sum() / (((ref - est) ** 2).sum() + eps) + eps))


def _load_museval_metrics():
    """museval.metrics alone: the package __init__ imports musdb -> stempeg, which needs ffmpeg."""
    spec = importlib.util.find_spec("museval")
    if spec is None:
        raise ImportError("museval is not installed (pip install museval)")
    path = os.path.join(os.path.dirname(spec.origin), "metrics.py")
    s = importlib.util.spec_from_file_location("museval_metrics", path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


_BSS = None


def bss_eval(est, ref, window, hop):
    """est, ref (S, T) numpy -> per-source medians over windows: dict of arrays cSDR, SIR, SAR (each (S,))."""
    global _BSS
    _BSS = _BSS or _load_museval_metrics()
    sdr_, _isr, sir, sar, _ = _BSS.bss_eval(ref[..., None], est[..., None], window=window, hop=hop)
    return {"cSDR": np.nanmedian(sdr_, 1), "SIR": np.nanmedian(sir, 1), "SAR": np.nanmedian(sar, 1)}
