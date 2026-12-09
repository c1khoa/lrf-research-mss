"""Cost of a model for the results tables: params, causality, latency, MACs per second, streaming state size.

Works on any registered model (contract: src/models/__init__.py). MACs come from the model's optional
`macs_per_second()` (an analytic count of its streaming form); models without it get None ("n/a" in tables).
"""
import torch

from utils.runtime import count_params


def _tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for o in obj:
            yield from _tensors(o)
    elif isinstance(obj, dict):
        for o in obj.values():
            yield from _tensors(o)


@torch.no_grad()
def state_bytes(model, device):
    """Bytes of the state a streaming model carries between blocks (batch 1); 0 if forward returns no state."""
    out = model(torch.zeros(1, model.hop, device=device))
    state = out[1] if isinstance(out, tuple) and len(out) > 1 else None
    return sum(t.numel() * t.element_size() for t in _tensors(state))


def model_info(model, sr, device):
    """dict for results/<tag>/models.csv. latency = hop + delay samples (one block in, aligned output out)."""
    macs = getattr(model, "macs_per_second", None)
    return {"params": count_params(model), "causal": True,
            "latency_ms": round((model.hop + model.delay) / sr * 1000, 3),
            "mmac_per_s": round(macs() / 1e6, 3) if macs else None,
            "state_kb": round(state_bytes(model, device) / 1024, 3)}
