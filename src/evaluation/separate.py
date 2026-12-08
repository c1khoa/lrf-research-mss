"""Run any registered model on a whole track, with its latency removed (contract: src/models/__init__.py)."""
import torch, torch.nn.functional as F

from models import estimates


@torch.no_grad()
def separate(model, x, device, chunk=None, chunk_batch=None):
    """x (T,) mixture -> (S, T) estimates aligned with x (the model's `delay` is compensated).

    chunk=None : one stateful causal pass over the whole track (the protocol for final numbers).
    chunk=C    : C-sample chunks (C a multiple of model.hop) run in parallel, `chunk_batch` at a time,
                 each from a fresh state; faster, slightly pessimistic at chunk starts (validation shortcut).
    """
    T, D, hop = x.shape[-1], model.delay, model.hop
    if chunk is None:
        pad = -(T + D) % hop
        y = estimates(model(F.pad(x, (0, D + pad))[None].to(device)))
        return y[0, :, D:D + T].cpu()
    assert chunk % hop == 0, f"chunk {chunk} must be a multiple of hop {hop}"
    n = -(-T // chunk)
    xs = F.pad(x, (0, n * chunk - T)).view(n, chunk)
    xs = F.pad(xs, (0, D + (-(chunk + D) % hop)))           # room for the delayed tail of each chunk
    ys = [estimates(model(xs[i:i + chunk_batch].to(device)))[..., D:D + chunk].cpu()
          for i in range(0, n, chunk_batch)]
    y = torch.cat(ys)                                        # (n, S, chunk)
    return y.permute(1, 0, 2).reshape(y.shape[1], -1)[:, :T]
