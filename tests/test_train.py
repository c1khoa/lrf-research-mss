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
            "--set", "log.every=1", "--set", f"mlflow.tracking_uri={out.parent / 'mlruns'}"]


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
    for f in ("config.yaml", "log.txt", "train.csv", "valid.csv", "best.pt", "figures/epoch_001/ANiMAL-Rockshow/overview.png",
              "figures/epoch_002/ANiMAL-Rockshow/060-070s/stft.png",
              "figures/epoch_002/ANiMAL-Rockshow/060-070s/wave.png",
              "figures/epoch_002/ANiMAL-Rockshow/060-070s/audio/est_vocals.wav",
              "figures/final_best/ANiMAL-Rockshow/overview.png"):
        assert (out / "a" / f).exists(), f
    rows = list(csv.DictReader(open(out / "a" / "valid.csv")))
    assert len(rows) == 2 and {"vocals", "drums", "bass", "other", "mixture"} <= set(rows[0])

    with pytest.raises(SystemExit):                                     # no silent overwrite of a run
        train.main(["--model", toy_yaml, "--name", "a"] + quick(out))

    res = tmp_path / "results"
    ev = ["--models", "mixture,run:a", "--tag", "t", "--set", f"run.out={out}", "--set", f"evaluate.out={res}",
          "--set", "evaluate.limit=1", "--set", "evaluate.split=valid", "--set", "report.figures.format=png",
          "--set", "evaluate.examples.tracks=[ANiMAL-Rockshow]", "--set", "evaluate.examples.seconds=2",
          "--set", f"mlflow.tracking_uri={tmp_path / 'mlruns'}"]
    evaluate.main(ev)
    summary = list(csv.DictReader(open(res / "t" / "summary.csv")))
    assert [r["model"] for r in summary] == ["mixture"] * 4 + ["run:a"] * 4
    models = {r["model"]: r for r in csv.DictReader(open(res / "t" / "models.csv"))}
    assert models["run:a"]["latency_ms"] == str((128 + 64) / 16)          # hop + delay at 16 kHz
    ex = res / "t" / "examples" / "ANiMAL-Rockshow"
    for f in ("mixture.wav", "reference/vocals.wav", "mixture/vocals.wav", "run_a/other.wav"):
        assert (ex / f).exists(), f
    assert (res / "t" / "tracks" / "run_a" / "ANiMAL-Rockshow" / "060-070s" / "stft.png").exists()  # run: only
    assert not (res / "t" / "tracks" / "run_a" / "ANiMAL-Rockshow" / "060-070s" / "tau.png").exists()  # no trace
    assert not (res / "t" / "tracks" / "mixture").exists()
    for f in ("table_cSDR.csv", "tables.md", "tables.tex", "wilcoxon.csv", "box_cSDR.png", "pareto.png",
              "curves.png", "example_ANiMAL-Rockshow.png"):
        assert (res / "t" / "report" / f).exists(), f
    with pytest.raises(SystemExit):                                     # no appending to an existing tag
        evaluate.main(ev)
    check_mlflow(tmp_path / "mlruns", out)


def check_mlflow(store, out):
    """One MLflow run per training run (resume continues it) and one report/<tag> run, without audio."""
    from mlflow.tracking import MlflowClient
    c = MlflowClient(f"file:{store}")
    runs = {r.info.run_name: r for r in c.search_runs([c.get_experiment_by_name("lrf-mss").experiment_id])}
    assert set(runs) == {"a", "b", "report/t/mixture", "report/t/run_a"}
    for name in ("a", "b"):
        r = runs[name]
        assert r.info.run_id == (out / name / "mlflow_run_id").read_text().strip()
        assert r.info.status == "FINISHED" and r.data.tags["kind"] == "train" and r.data.params["train.steps"] == "4"
        assert [m.step for m in c.get_metric_history(r.info.run_id, "valid/vocals")] == [2, 4]   # b: resumed
        files = {f.path for f in c.list_artifacts(r.info.run_id)} | \
            {f.path for f in c.list_artifacts(r.info.run_id, "checkpoints")}
        assert {"config.yaml", "log.txt", "valid.csv", "checkpoints/last.pt", "checkpoints/best.pt"} <= files
    assert c.list_artifacts(runs["a"].info.run_id, "figures/final_best/ANiMAL-Rockshow")    # final figures uploaded
    seg = "figures/epoch_002/ANiMAL-Rockshow/060-070s"
    assert {f.path for f in c.list_artifacts(runs["a"].info.run_id, seg)} == {f"{seg}/stft.png", f"{seg}/wave.png"}
    rep = runs["report/t/run_a"]                                       # one run per model, model not in the key
    assert rep.data.tags["kind"] == "report" and rep.data.tags["model"] == "run:a"
    assert {"eval_valid/cSDR/vocals", "eval_valid/cSDR/avg"} <= set(rep.data.metrics)
    assert set(rep.data.metrics) == set(runs["report/t/mixture"].data.metrics)
    assert "report/tables.md" in {f.path for f in c.list_artifacts(runs["report/t/mixture"].info.run_id, "report")}


def test_resume_with_new_select_recomputes_best(toy_yaml, tmp_path):
    """A run picked by vocals (old checkpoint: no `select` key) resumed with eval.select=avg: best becomes the
    mean over the targets from valid.csv, and best.pt is rewritten when that best is the resumed step."""
    out = tmp_path / "runs"
    sets = quick(out)[1::2] + ["eval.select=vocals"]
    cfg = load_run_config(["musdb", "train", toy_yaml], sets)
    t = Trainer(cfg, str(out / "c"))
    t.epochs = 1
    from utils.config import save_config
    save_config(cfg, str(out / "c" / "config.yaml"))
    t.fit()
    for f in ("last.pt", "best.pt"):                                   # as written before `select` was saved
        ck = torch.load(out / "c" / f, weights_only=False)
        ck.pop("select")
        torch.save(ck, out / "c" / f)
    t2 = Trainer(load_run_config(["musdb", "train", toy_yaml], sets[:-1] + ["eval.select=avg"]), str(out / "c"))
    t2.resume(str(out / "c" / "last.pt"))
    row = next(csv.DictReader(open(out / "c" / "valid.csv")))
    avg = sum(float(row[k]) for k in t2.targets) / len(t2.targets)
    assert t2.best == pytest.approx(avg)
    best = torch.load(out / "c" / "best.pt", weights_only=False)
    assert best["select"] == "avg" and best["step"] == 2 and best["best"] == pytest.approx(avg)
