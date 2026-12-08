"""PyTorch datasets over the npy output of prepare_musdb.py, shared by LRF and every baseline.

Stems, target groups and loader defaults come from configs/musdb.yaml (`dataset`, `loader`).
`targets` chooses what the model predicts; the mixture is always the sum of the targets:
    targets=["vocals", "drums", "bass", "other"]   -> (4, L)   4-source MSS (loader.default_targets)
    targets=["vocals", "accompaniment"]            -> (2, L)   accompaniment = drums + bass + other

    from data.dataset import RemixDataset, TrackDataset              # with src/ on sys.path
    train = RemixDataset("data/musdb16k/npy", "train", length=8 * 20000, seed=0)
    valid = TrackDataset("data/musdb16k/npy", "valid", targets=["vocals", "accompaniment"])

RemixDataset (Open-Unmix / Demucs style augmentation): each stem is cut from an independently chosen
track at a random offset and scaled by a random gain, then stems are grouped into targets.
Items are deterministic in (seed, epoch, index): reproducible and safe with any number of DataLoader
workers; call set_epoch(e) to draw new mixes each epoch.
"""
import glob, os

import numpy as np, torch
from torch.utils.data import Dataset

from utils.config import load_config


def _load(root, split):
    files = sorted(glob.glob(os.path.join(root, split, "*.npy")))
    if not files:
        raise FileNotFoundError(f"no .npy in {os.path.join(root, split)}; run src/data/prepare_musdb.py first")
    return files


class _Base(Dataset):
    def __init__(self, root, split, targets, cfg):
        self.cfg = load_config(cfg) if isinstance(cfg, str) else cfg
        self.stems = tuple(self.cfg["dataset"]["stems"])
        groups = self.cfg["dataset"]["groups"]
        self.targets = tuple(targets or self.cfg["loader"]["default_targets"])
        bad = [t for t in self.targets if t not in groups]
        assert not bad, f"unknown targets {bad}; choose from {list(groups)}"
        used = sorted(m for t in self.targets for m in groups[t])
        assert used == sorted(self.stems), \
            f"targets {self.targets} must cover each stem exactly once so they sum to the mixture"
        self.index = [[self.stems.index(m) for m in groups[t]] for t in self.targets]
        self.files = _load(root, split)

    def group(self, stems):
        """(n_stems, T) -> (n_targets, T)."""
        return np.stack([stems[i].sum(0) for i in self.index])


class RemixDataset(_Base):
    """Random-remix training excerpts. Returns targets (S, L) float32; the mixture is targets.sum(0)."""

    def __init__(self, root, split="train", targets=None, length=10000, multiple=1, seed=0, cfg="musdb",
                 seg=None, gain=None, remix=None):
        super().__init__(root, split, targets, cfg)
        lo = self.cfg["loader"]
        seg, self.gain = seg or lo["seg"], tuple(gain or lo["gain"])
        self.remix = lo["remix"] if remix is None else remix
        self.tracks = [np.load(f, mmap_mode="r") for f in self.files]
        assert all(t.shape[0] == len(self.stems) for t in self.tracks), \
            f"npy must be ({len(self.stems)}, T); re-run prepare_musdb.py"
        self.L = int(seg * lo["sample_rate"]) // multiple * multiple  # multiple=hop -> whole number of blocks
        short = [os.path.basename(f) for f, t in zip(self.files, self.tracks) if t.shape[1] < self.L]
        assert not short, f"tracks shorter than seg: {short}"
        self.length, self.seed, self.epoch = length, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        same = int(rng.integers(len(self.tracks)))
        same_o = int(rng.integers(self.tracks[same].shape[1] - self.L + 1))
        stems = np.empty((len(self.stems), self.L), np.float32)
        for s in range(len(self.stems)):
            if self.remix:  # every stem from its own random track and offset
                tr = self.tracks[int(rng.integers(len(self.tracks)))]
                o = int(rng.integers(tr.shape[1] - self.L + 1))
            else:  # a real excerpt: all stems aligned
                tr, o = self.tracks[same], same_o
            stems[s] = np.asarray(tr[s, o:o + self.L], dtype=np.float32) * rng.uniform(*self.gain)
        return torch.from_numpy(self.group(stems))


class TrackDataset(_Base):
    """Full tracks for validation / test. Returns (targets (S, T) float32, track name)."""

    def __init__(self, root, split="valid", targets=None, cfg="musdb"):
        super().__init__(root, split, targets, cfg)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = self.files[idx]
        return torch.from_numpy(self.group(np.load(f).astype(np.float32))), os.path.basename(f)[:-4]
