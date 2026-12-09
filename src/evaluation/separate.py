"""Run any registered model on a whole track, with its latency removed (contract: src/models/__init__.py)."""
import inspect

import torch, torch.nn.functional as F

from models import estimates


def traceable(model):
    """True if forward(x, trace=True) also returns internal signals (e.g. LRF's tau)."""
    return "trace" in inspect.signature(model.forward).parameters


def _numpy(trace):
    """Batch item 0 of a model trace, tensors -> numpy."""
    out = {}
    for name, t in trace.items():
        out[name] = {k: (v[0] if k == "values" else v).cpu().numpy() if isinstance(v, torch.Tensor) else v
                     for k, v in t.items()}
    return out


@torch.no_grad()
def separate(model, x, device, chunk=None, chunk_batch=None, trace=False):
    """x (T,) mixture -> (S, T) estimates aligned with x (the model's `delay` is compensated).

    chunk=None : one stateful causal pass over the whole track (the protocol for final numbers).
    chunk=C    : C-sample chunks (C a multiple of model.hop) run in parallel, `chunk_batch` at a time,
                 each from a fresh state; faster, slightly pessimistic at chunk starts (validation shortcut).
    trace=True : (estimates, trace) from the same stateful pass; trace as in models/__init__.py with the batch
                 dimension removed and numpy values, frames on the input time axis (frame f = samples f*hop...)
    """
    T, D, hop = x.shape[-1], model.delay, model.hop
    if chunk is None:
        pad = -(T + D) % hop
        xin = F.pad(x, (0, D + pad))[None].to(device)
        out = model(xin, trace=True) if trace else model(xin)
        y = estimates(out)[0, :, D:D + T].cpu()
        return (y, _numpy(out[-1])) if trace else y
    assert not trace, "trace needs one stateful pass (chunk=None)"
    assert chunk % hop == 0, f"chunk {chunk} must be a multiple of hop {hop}"
    n = -(-T // chunk)
    xs = F.pad(x, (0, n * chunk - T)).view(n, chunk)
    xs = F.pad(xs, (0, D + (-(chunk + D) % hop)))           # room for the delayed tail of each chunk
    ys = [estimates(model(xs[i:i + chunk_batch].to(device)))[..., D:D + chunk].cpu()
          for i in range(0, n, chunk_batch)]
    y = torch.cat(ys)                                        # (n, S, chunk)
    return y.permute(1, 0, 2).reshape(y.shape[1], -1)[:, :T]
