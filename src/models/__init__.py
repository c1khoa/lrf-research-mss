"""Model registry: configs/<name>.yaml (section `model`, with `name: <name>`) <-> src/models/<name>.py.

    @register("lrf")
    class LRF(nn.Module):
        @classmethod
        def from_config(cls, cfg): ...          # read every hyperparameter with utils.config.need()

    model = build(cfg)                          # cfg["model"]["name"] -> imports models.<name> if needed

Contract every model follows, so one trainer and one evaluator serve them all:
    forward(x)   x (B, T) mixture -> y (B, S, T) estimates, or a tuple whose first item is y (e.g. (y, state));
                 S = number of targets, in the order of `dataloader.targets`; T must be a multiple of `hop`
    hop          int, block size the input length must be a multiple of (1 = any length)
    delay        int, algorithmic latency in samples: y[..., n] estimates the targets at n - delay

Optional, used by src/evaluate.py for the results tables and figures (src/evaluation/complexity.py, src/report.py):
    macs_per_second()  float, real multiply-accumulates per second of audio of the streaming form
    forward(x, state=None, trace=True)
                       returns (y, state, trace), trace = {name: {"values": (B, F, K), "freqs": (K,) Hz,
                       "frame_rate": frames per second, "base": (K,) optional reference value}}: internal signals
                       per block (F) and band (K), drawn as heatmaps; frame f covers input samples [f hop, (f+1) hop)
"""
import importlib

from utils.config import need

MODELS = {}


def register(name):
    def wrap(cls):
        if name in MODELS:
            raise KeyError(f"model {name!r} registered twice")
        MODELS[name] = cls
        return cls
    return wrap


def build(cfg):
    name = need(cfg, "model.name")
    if name not in MODELS:
        try:
            importlib.import_module(f"models.{name}")
        except ModuleNotFoundError as e:
            if e.name != f"models.{name}":
                raise
            raise KeyError(f"unknown model {name!r}: add src/models/{name}.py with @register({name!r})") from None
    model = MODELS[name].from_config(cfg)
    for attr in ("hop", "delay"):
        if not isinstance(getattr(model, attr, None), int):
            raise TypeError(f"model {name!r} must have an int attribute {attr!r} (see src/models/__init__.py)")
    return model


def estimates(out):
    """Model output -> the (B, S, T) estimates (drops a returned state)."""
    return out[0] if isinstance(out, tuple) else out
