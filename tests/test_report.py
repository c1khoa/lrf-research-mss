"""src/report.py on synthetic results folders (no data or training needed). Run from the project root:
    python -m pytest tests/test_report.py -q
"""
import csv, os, sys

import numpy as np, pytest, soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import report  # noqa: E402
from utils.config import load_run_config  # noqa: E402

SOURCES = ["vocals", "drums", "bass", "other"]
TRACKS = [f"t{i:02d}" for i in range(12)]


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def fake(folder, specs, base, sr=16000):
    """results/<tag>/ as evaluate.py writes it; cSDR of (spec, track, source) = base[spec] + track index / 10."""
    os.makedirs(folder)
    write(os.path.join(folder, "models.csv"),
          [{"model": s, "params": 1000, "causal": True, "latency_ms": 12.0, "mmac_per_s": 30.0, "state_kb": 4.0,
            "RTF": 0.1, "device": "cpu", "tracks": len(TRACKS)} for s in specs])
    for s in specs:
        write(os.path.join(folder, report.file_name(s) + ".csv"),
              [{"model": s, "track": t, "source": src, "cSDR": base[s] + i / 10 + k, "SIR": 1.0, "SAR": 2.0,
                "uSDR": base[s]} for i, t in enumerate(TRACKS) for k, src in enumerate(SOURCES)])
    ex = os.path.join(folder, "examples", TRACKS[0])
    noise = np.random.default_rng(0).standard_normal(sr).astype("float32") * 0.1
    for sub in ["reference"] + [report.file_name(s) for s in specs]:
        os.makedirs(os.path.join(ex, sub))
        for src in SOURCES:
            sf.write(os.path.join(ex, sub, src + ".wav"), noise, sr)
    sf.write(os.path.join(ex, "mixture.wav"), noise, sr)
    np.savez(os.path.join(ex, report.file_name(specs[0]), "trace_tau_ms.npz"),
             values=np.random.default_rng(1).uniform(1, 5, (125, 8)), freqs=np.geomspace(40, 7600, 8),
             frame_rate=125.0, start=60.0)


@pytest.fixture
def results(tmp_path):
    a = ["run:lrf_liquid_s0", "run:lrf_liquid_s1", "run:lrf_liquid_s2"]
    b = ["run:lrf_fixed_s0", "run:lrf_fixed_s1", "run:lrf_fixed_s2", "mixture"]
    base = {**dict(zip(a, [5.0, 5.2, 5.4])), **dict(zip(b, [4.0, 4.1, 4.2, -3.0]))}
    fake(str(tmp_path / "lrf"), a, base)
    fake(str(tmp_path / "other"), b, base)
    return [str(tmp_path / "lrf"), str(tmp_path / "other")]


def test_groups_seeds_and_scores(results):
    cfg = load_run_config(["musdb", "train", "eval"])
    res = report.Results(results, cfg)
    assert list(res.groups) == ["run:lrf_liquid", "run:lrf_fixed", "mixture"]
    mean, std, n = res.score("run:lrf_liquid", "cSDR")["vocals"]
    median_track = np.median([i / 10 for i in range(12)])
    assert n == 3 and mean == pytest.approx(5.2 + median_track) and std == pytest.approx(0.2)
    assert res.score("run:lrf_liquid", "cSDR")[report.AVG][0] == pytest.approx(5.2 + median_track + 1.5)
    assert res.score("mixture", "cSDR")["vocals"][1] is None              # one seed: no std
    assert res.cost("run:lrf_liquid")["seeds"] == 3


def test_holm():
    adj = report.holm([0.01, 0.04, float("nan"), 0.03])
    assert np.allclose(adj[[0, 1, 3]], [0.03, 0.06, 0.06]) and np.isnan(adj[2])


def test_build_writes_tables_tests_and_figures(results, tmp_path):
    cfg = load_run_config(["musdb", "train", "eval"], ["report.figures.format=png", f"run.out={tmp_path}/none"])
    out = str(tmp_path / "report")
    report.build(results, out, cfg)
    for f in ("table_cSDR.csv", "table_uSDR.csv", "tables.md", "tables.tex", "wilcoxon.csv", "box_cSDR.png",
              "pareto.png", f"example_{TRACKS[0]}.png", f"trace_{TRACKS[0]}_run_lrf_liquid_s0_tau_ms.png"):
        assert os.path.exists(os.path.join(out, f)), f
    w = list(csv.DictReader(open(os.path.join(out, "wilcoxon.csv"))))
    assert {r["model"] for r in w} == {"lrf_fixed", "mixture"} and len(w) == 2 * 5
    assert all(r["significant"] == "True" and r["wins"] == "12" for r in w)  # liquid better on every track
    tex = open(os.path.join(out, "tables.tex")).read()
    assert r"\textbf{" in tex.split("lrf\\_liquid")[1].split(r"\\")[0]     # best row in bold


def test_track_figure_with_lrf_trace(tmp_path):
    """Full-track figure from one stateful LRF pass: estimates and tau come back together."""
    import torch
    from evaluation.figures import TrackFigure
    from evaluation.separate import separate, traceable
    from models import build
    cfg = load_run_config(["musdb", "train", "lrf"])
    model = build(cfg).eval()
    ref = torch.randn(4, 16000 * 3) * 0.1
    est, tr = separate(model, ref.sum(0), torch.device("cpu"), trace=True)
    assert traceable(model) and est.shape == ref.shape
    assert tr["tau_ms"]["values"].shape[1] == model.K and tr["tau_ms"]["base"].shape == (model.K,)
    fig = TrackFigure({**cfg["figures"], "segments": {"seconds": 1.0, "starts": [1.0], "auto": 1, "audio": True}},
                      16000)
    files = fig.draw(str(tmp_path / "track"), ref.sum(0).numpy(), ref.numpy(), est.numpy(), SOURCES, tr,
                     {"vocals": 1.0}, "t")
    names = {os.path.relpath(f, tmp_path / "track") for f in files}
    seg = lambda d: {f"{d}/stft.png", f"{d}/wave.png", f"{d}/tau.png", f"{d}/tau_map.png"}  # noqa: E731
    auto = names - {"overview.png"} - seg("001-002s")                          # fixed segment 1-2 s
    assert len(names) == 9 and auto in (seg("000-001s"), seg("002-003s"))     # no overlap, inside the track
    assert all(os.path.getsize(f) > 0 for f in files)
    assert (tmp_path / "track" / "001-002s" / "audio" / "est_bass.wav").exists()
