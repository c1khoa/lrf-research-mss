"""Checks for the shared trainer / evaluator with a toy model. Needs data/musdb18hq. Run from the project root:
    python -m pytest tests -q
"""
import csv, os, sys

import pytest, torch, torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import evaluate  # noqa: E402
import train  # noqa: E402
from evaluation.separate import separate  # noqa: E402
from models import MODELS, build, register  # noqa: E402
from training.losses import SeparationLoss  # noqa: E402
from training.trainer import Trainer  # noqa: E402
from utils.config import load_config, load_run_config, need  # noqa: E402


if "toy" not in MODELS:
    @register("toy")
    class Toy(torch.nn.Module):
        """y_s[n] = w_s * x[n - delay]: one weight per target, a pure delay; enough to exercise the trainer."""

        def __init__(self, n_targets, hop, delay):
            super().__init__()
            self.hop, self.delay = hop, delay
            self.w = torch.nn.Parameter(torch.full((n_targets,), 1.0 / n_targets))

        @classmethod
        def from_config(cls, cfg):
            return cls(len(need(cfg, "dataloader.targets")), int(need(cfg, "model.hop")), int(need(cfg, "model.delay")))

        def forward(self, x):
            y = F.pad(x, (self.delay, 0))[..., :x.shape[-1]]
            return self.w[:, None] * y[:, None, :], None


@pytest.fixture
def toy_yaml(tmp_path):
    p = tmp_path / "toy.yaml"
    p.write_text("model:\n  name: toy\n  hop: 128\n  delay: 64\n")
    return str(p)


def quick(out):
    """--set overrides for a few-second run."""
    return ["--set", f"run.out={out}", "--set", "train.steps=4", "--set", "train.epoch_steps=2",
            "--set", "train.batch_size=2", "--set", "dataloader.num_workers=0", "--set", "eval.limit=1",
            "--set", "log.every=1"]


def test_set_rejects_unknown_keys(toy_yaml):
    with pytest.raises(KeyError, match="train.stepz"):
        load_run_config(["musdb", "train", toy_yaml], ["train.stepz=3"])


def test_loss_is_zero_on_perfect_estimate():
    cfg = load_config("train")
    s = torch.randn(2, 2, 16000)
    loss, parts = SeparationLoss(cfg)(s, s)
    assert loss.item() == 0 and set(parts) == {"loss", "wave", "stft"}


@pytest.mark.parametrize("chunk", [None, 1280])
def test_separate_compensates_delay(toy_yaml, chunk):
    model = build(load_run_config(["musdb", "train", toy_yaml]))
    x = torch.randn(5000)
    y = separate(model, x, torch.device("cpu"), chunk=chunk, chunk_batch=3)
    assert torch.allclose(y, model.w.detach()[:, None] * x[None], atol=1e-6)


def test_train_resume_is_exact_and_evaluate_runs(toy_yaml, tmp_path):
    out = tmp_path / "runs"
    # A: 4 steps in one go
    train.main(["--model", toy_yaml, "--name", "a"] + quick(out))
    # B: same config, stopped after the first epoch, then resumed
    cfg = load_run_config(["musdb", "train", toy_yaml], quick(out)[1::2])
    t = Trainer(cfg, str(out / "b"))
    t.epochs = 1
    from utils.config import save_config
    save_config(cfg, str(out / "b" / "config.yaml"))
    t.fit()
    train.main(["--name", "b", "--resume", "--set", f"run.out={out}"])

    a = torch.load(out / "a" / "last.pt", weights_only=False)
    b = torch.load(out / "b" / "last.pt", weights_only=False)
    assert a["step"] == b["step"] == 4
    assert torch.equal(a["model"]["w"], b["model"]["w"])              # resume == uninterrupted run
    for f in ("config.yaml", "log.txt", "train.csv", "valid.csv", "best.pt"):
        assert (out / "a" / f).exists(), f
    rows = list(csv.DictReader(open(out / "a" / "valid.csv")))
    assert len(rows) == 2 and {"vocals", "drums", "bass", "other", "mixture"} <= set(rows[0])

    with pytest.raises(SystemExit):                                     # no silent overwrite of a run
        train.main(["--model", toy_yaml, "--name", "a"] + quick(out))

    res = tmp_path / "results"
    evaluate.main(["--models", "mixture,run:a", "--tag", "t", "--set", f"run.out={out}",
                   "--set", f"evaluate.out={res}", "--set", "evaluate.limit=1", "--set", "evaluate.split=valid"])
    summary = list(csv.DictReader(open(res / "t" / "summary.csv")))
    assert [r["model"] for r in summary] == ["mixture"] * 4 + ["run:a"] * 4
