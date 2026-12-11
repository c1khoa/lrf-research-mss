"""Checks for src/data (on-the-fly loading + augmentation). Needs data/musdb18hq. Run from the project root:
    python -m pytest tests -q
"""
import os, sys

import numpy as np, pytest, soundfile as sf, torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from data.dataset import RemixDataset, TrackDataset, worker_init  # noqa: E402
from utils.config import load_config, need  # noqa: E402

STEMS4 = ["vocals", "drums", "bass", "other"]
OFF = {"remix": False, "gain": None}  # no augmentation at all


def ds(**aug):
    """Small, fast dataset on the 14 valid tracks."""
    return RemixDataset(split="valid", targets=STEMS4, length=16, seed=0, augment=aug)


@pytest.fixture(scope="module")
def full():
    tr = TrackDataset(split="valid", targets=STEMS4)
    return tr, tr.load(0)


def test_splits_and_shapes():
    assert [len(RemixDataset(split=s, length=1).tracks) for s in ("train", "valid")] == [86, 14]
    assert len(TrackDataset(split="test")) == 50
    cfg = load_config("musdb")
    L = int(float(need(cfg, "loader.seg")) * int(need(cfg, "loader.sample_rate")))   # excerpt length from the config
    assert tuple(ds()[0].shape) == (4, L)
    two = RemixDataset(split="valid", targets=["vocals", "accompaniment"], length=2)
    assert tuple(two[0].shape) == (2, L)
    with pytest.raises(AssertionError):
        RemixDataset(split="valid", targets=["vocals", "drums"])


def test_default_augment_is_main_table_protocol():
    a = RemixDataset(split="valid", length=1).aug
    assert a.describe() == "remix, gain[0.25, 1.25]"


def test_params_come_from_config():
    """No defaults in code: lengths/seed come from the yaml, partial overrides are deep-merged,
    and a missing key is an error that names it (docs/02_config-rules.md)."""
    from utils.config import load_config, need
    cfg = load_config("musdb")
    d = RemixDataset(split="valid", augment={"speed": {"p": 0.3}})
    assert len(d) == need(cfg, "loader.length") and d.seed == need(cfg, "loader.seed")
    assert d.aug.speed_p == 0.3 and d.aug.speed_range == tuple(need(cfg, "augment.speed.range"))
    del cfg["augment"]["speed"]["pad"]
    with pytest.raises(KeyError, match="augment.speed.pad"):
        RemixDataset(split="valid", cfg=cfg)


def test_chunk_equals_full_track_resampling(full):
    tr, x = full
    d = ds(**OFF)
    T, L = x.shape[1], d.L
    for o in [0, 1, 159, 160, 12345, T // 2 + 77, T - L]:  # start, middle, end of the track
        for i, s in enumerate(d.stems):
            assert torch.equal(d.segment(0, s, o, L), x[i, o:o + L])


def test_no_augment_is_a_real_excerpt():
    """remix off, gain off: the 4 stems are aligned, so their sum matches the original mixture.wav."""
    d = ds(**OFF)
    y = d[0]
    rng = np.random.default_rng([0, 0, 0])
    t = int(rng.integers(len(d.tracks)))
    d.aug.draw(rng, d.stems[0], d.sr)  # same draws as __getitem__ before the offset
    o = int(rng.integers(d.frames[t] - d.L + 1))
    mix = d.segment(t, "mixture", o, d.L)
    assert float((y.sum(0) - mix).abs().max()) < 1e-3


def test_deterministic_and_epochs():
    d = ds()
    assert torch.equal(d[3], d[3])
    a = d[3]; d.set_epoch(1)
    assert not torch.equal(a, d[3])
    d.set_epoch(0)
    assert torch.equal(a, d[3])


def test_flip():
    base, flip = ds(**OFF)[0], ds(**OFF, flip=1.0)[0]
    assert torch.equal(flip, -base)


def test_gain_range():
    base, g = ds(**OFF)[0], ds(remix=False, gain=[0.5, 0.5])[0]
    assert torch.allclose(g, 0.5 * base)


def test_downmix():
    base, dm = ds(**OFF)[0], ds(**OFF, downmix=1.0)[0]
    assert dm.shape == base.shape and not torch.allclose(dm, base)


def test_speed():
    d = ds(**OFF, speed={"p": 1.0, "range": [0.94, 1.06]})
    y = d[0]
    assert y.shape == (4, d.L) and torch.isfinite(y).all()
    # 1.0 speed with p=1 is the identity
    same = ds(**OFF, speed={"p": 1.0, "range": [1.0, 1.0]})[0]
    assert torch.allclose(same, ds(**OFF)[0], atol=1e-5)


def test_dropout():
    y = ds(**OFF, dropout={"p": 1.0, "stems": ["vocals"]})[0]
    assert float(y[0].abs().max()) == 0 and float(y[1:].abs().max()) > 0


def test_persistent_workers_follow_set_epoch():
    d = ds()
    ref = {}
    for e in (0, 1):
        d.set_epoch(e); ref[e] = torch.stack([d[i] for i in range(len(d))])
    dl = DataLoader(d, batch_size=8, num_workers=2, worker_init_fn=worker_init, persistent_workers=True)
    for e in (0, 1, 0):
        d.set_epoch(e)
        assert torch.equal(torch.cat(list(dl)), ref[e])


def test_track_dataset_matches_wav_length(full):
    tr, x = full
    info = sf.info(tr.path(0, "vocals"))
    assert x.shape[1] == int(np.ceil(info.frames * 16000 / info.samplerate))
