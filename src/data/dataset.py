"""PyTorch datasets that read MUSDB18-HQ wav directly and preprocess on the fly; shared by LRF and every baseline.

No preprocessing step is needed: __getitem__ reads only the samples it needs from <root>/<split folder>/<track>/<stem>.wav
(44.1 kHz stereo), averages L/R to mono and resamples to `loader.sample_rate` with torchaudio.functional.resample.
The result is identical (to float rounding) to resampling the whole track first, because every chunk is read on
the resampler's own grid with enough margin for its filter (see _Resampler).

Stems, target groups, split folders and loader defaults come from configs/musdb.yaml.
`targets` chooses what the model predicts; the mixture is always the sum of the targets:
    targets=["vocals", "drums", "bass", "other"]   -> (4, L)   4-source MSS (loader.default_targets)
    targets=["vocals", "accompaniment"]            -> (2, L)   accompaniment = drums + bass + other

    from data.dataset import RemixDataset, TrackDataset              # with src/ on sys.path
    train = RemixDataset(split="train")                               # length, seed, seg, augment from the yaml
    valid = TrackDataset(split="valid", cache=True)                   # targets default: the 4 stems

RemixDataset: random training excerpts with the augmentations of src/data/augment.py, chosen in the
`augment` section of the config (default: remix + random gain, the protocol of the main table).
Override per run with RemixDataset(..., augment={"flip": 0.5, "speed": {"p": 0.3}}) (deep-merged over the yaml).
Items are deterministic in (seed, epoch, index): reproducible and safe with any number of DataLoader
workers; call set_epoch(e) to draw new mixes each epoch. The epoch lives in shared memory, so set_epoch
also reaches workers kept alive with persistent_workers=True (a plain attribute would only change the
main process's copy and every epoch would repeat the same mixes).

With DataLoader workers pass worker_init_fn=worker_init (loader.worker_threads torch threads per worker):
resampling is small per item and many threads per worker only compete with each other.
    loader = DataLoader(train, batch_size=8, num_workers=4, worker_init_fn=worker_init, persistent_workers=True)
    for epoch in range(n_epochs):
        train.set_epoch(epoch)                  # before iterating; workers read it from shared memory
        for y in loader: ...
"""
import math, os

import numpy as np, soundfile as sf, torch, torchaudio
from torch.utils.data import Dataset

from data.augment import Augment, apply_gain
from data.splits import list_tracks
from utils.config import load_config, merge, need, project_path


class _Resampler:
    """Exact chunked resampling sr_in -> sr_out.

    torchaudio's resampler maps input block k*orig -> output block k*new (orig/new = sr_in/sr_out reduced).
    A chunk that starts on an input block boundary and carries `margin` extra blocks on each side therefore
    gives exactly the same output samples as resampling the full track (which zero-pads at the edges, like
    we do when the chunk runs past the start or end of the file).
    """

    def __init__(self, sr_in, sr_out, lowpass_filter_width, rolloff):
        g = math.gcd(sr_in, sr_out)
        self.sr_in, self.sr_out, self.orig, self.new = sr_in, sr_out, sr_in // g, sr_out // g
        width = math.ceil(lowpass_filter_width * self.orig / (min(self.orig, self.new) * rolloff))
        self.margin = 1 + math.ceil(width / self.orig)  # blocks of context on each side
        self.kw = dict(lowpass_filter_width=lowpass_filter_width, rolloff=rolloff)

    def out_len(self, n_in):
        return math.ceil(n_in * self.new / self.orig)

    def window(self, start, length):
        """Output samples [start, start+length) -> (input start, input length, crop offset in the output)."""
        k0 = start // self.new - self.margin
        k1 = -(-(start + length) // self.new) + self.margin
        return k0 * self.orig, (k1 - k0) * self.orig, start - k0 * self.new

    def __call__(self, x):
        if self.sr_in == self.sr_out:
            return x
        return torchaudio.functional.resample(x, self.sr_in, self.sr_out, **self.kw)


def worker_init(_):
    """DataLoader(worker_init_fn=worker_init): `loader.worker_threads` torch threads per worker.
    Module-level so it pickles under the 'spawn' start method (macOS, Windows)."""
    ds = torch.utils.data.get_worker_info().dataset
    torch.set_num_threads(int(need(ds.cfg, "loader.worker_threads")))


def _to_mono(x, weights=None):
    """(T, C) -> (T,): mean of the channels, or w0*L + w1*R for stereo when weights are given."""
    if weights is None or x.shape[1] != 2:
        return x.mean(1)
    return x[:, 0] * weights[0] + x[:, 1] * weights[1]


def _read_mono(path, start, n, total, weights=None):
    """Samples [start, start+n) of a wav as float32 mono; zeros outside [0, total)."""
    out = np.zeros(n, np.float32)
    a, b = max(start, 0), min(start + n, total)
    if b > a:
        x = sf.read(path, start=a, stop=b, dtype="float32", always_2d=True)[0]
        out[a - start:b - start] = _to_mono(x, weights)
    return out


class _Base(Dataset):
    def __init__(self, root, split, targets, cfg, override=None):
        self.cfg = load_config(cfg, override) if isinstance(cfg, str) else merge(cfg, override)
        ds, lo = self.cfg["dataset"], self.cfg["loader"]
        self.stems = tuple(ds["stems"])
        groups = ds["groups"]
        self.targets = tuple(targets or lo["default_targets"])
        bad = [t for t in self.targets if t not in groups]
        assert not bad, f"unknown targets {bad}; choose from {list(groups)}"
        used = sorted(m for t in self.targets for m in groups[t])
        assert used == sorted(self.stems), \
            f"targets {self.targets} must cover each stem exactly once so they sum to the mixture"
        self.index = [[self.stems.index(m) for m in groups[t]] for t in self.targets]

        root = project_path(root or ds["root"])
        self.tracks = [(folder, name) for s, folder, name in list_tracks(root, self.cfg) if s == split]
        if not self.tracks:
            raise FileNotFoundError(f"no tracks for split {split!r} under {root}")
        self.names = [n for _, n in self.tracks]
        self.sr = lo["sample_rate"]
        info = [sf.info(os.path.join(f, "mixture.wav")) for f, _ in self.tracks]
        rates = {i.samplerate for i in info}
        assert len(rates) == 1, f"mixed sample rates in {split}: {rates}"
        self.rs = _Resampler(rates.pop(), self.sr, int(need(self.cfg, "loader.resample.lowpass_filter_width")),
                             float(need(self.cfg, "loader.resample.rolloff")))
        self.frames_in = [i.frames for i in info]                        # per track, at the file rate
        self.frames = [self.rs.out_len(n) for n in self.frames_in]       # per track, at self.sr

    def path(self, t, stem):
        return os.path.join(self.tracks[t][0], stem + ".wav")

    def group(self, stems):
        """(n_stems, T) -> (n_targets, T)."""
        return torch.stack([stems[i].sum(0) for i in self.index])


class RemixDataset(_Base):
    """Random training excerpts with augmentation. Returns targets (S, L) float32; the mixture is targets.sum(0).

    seg      seconds per excerpt (None = loader.seg); L = seg * sample_rate, rounded down to a multiple
             of `multiple` (the model hop, passed by the trainer from the model config; 1 = no rounding)
    length   items per epoch (None = loader.length);  seed (None = loader.seed)
    augment  None = the config's `augment` section; a dict = deep-merged over it (e.g. {"speed": {"p": 0.3}});
             an Augment instance = used as is
    """

    def __init__(self, root=None, split="train", targets=None, length=None, multiple=1, seed=None, cfg="musdb",
                 seg=None, augment=None):
        # augment / seg / length / seed: None = the config value; augment may be a partial dict (deep-merged)
        super().__init__(root, split, targets, cfg, {"augment": augment} if isinstance(augment, dict) else None)
        self.aug = augment if isinstance(augment, Augment) else Augment.from_config(self.cfg)
        seg = need(self.cfg, "loader.seg") if seg is None else seg
        self.L = int(seg * self.sr) // multiple * multiple  # multiple=hop -> whole number of blocks; 1 = no rounding
        # longest read happens at the slowest speed
        slow = self.aug.speed_input_len(self.sr, self.aug.speed_rate(self.sr, min(self.aug.speed_range)), self.L)
        self.need = max(self.L, slow) if self.aug.speed_p else self.L
        short = [n for n, T in zip(self.names, self.frames) if T < self.need]
        assert not short, f"tracks shorter than one excerpt ({self.need} samples): {short}"
        self.length = int(need(self.cfg, "loader.length") if length is None else length)
        self.seed = int(need(self.cfg, "loader.seed") if seed is None else seed)
        self._epoch = torch.zeros(1, dtype=torch.int64).share_memory_()  # seen by persistent workers

    def set_epoch(self, epoch):
        self._epoch[0] = epoch

    @property
    def epoch(self):
        return int(self._epoch[0])

    def __len__(self):
        return self.length

    def segment(self, t, stem, o, n, weights=None):
        """Samples [o, o+n) of one stem of track t at self.sr (exactly as if the whole track were resampled)."""
        k0, n_in, crop = self.rs.window(o, n)
        x = _read_mono(self.path(t, stem), k0, n_in, self.frames_in[t], weights)
        return self.rs(torch.from_numpy(x)[None])[0, crop:crop + n]

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        same = int(rng.integers(len(self.tracks)))
        out, first = [], None
        for s in self.stems:
            p = self.aug.draw(rng, s, self.sr)
            if not self.aug.remix:  # a real excerpt: stems stay aligned, so they share speed and downmix
                first = first or p
                p = {**p, "weights": first["weights"], "speed_sr": first["speed_sr"]}
            fast = p["speed_sr"] == self.sr
            n = self.L if fast else self.aug.speed_input_len(self.sr, p["speed_sr"], self.L)
            if self.aug.remix:  # every stem from its own random track and offset
                t = int(rng.integers(len(self.tracks)))
                o = int(rng.integers(self.frames[t] - n + 1))
            else:
                t = same
                o = o if s != self.stems[0] else int(rng.integers(self.frames[t] - n + 1))
            x = self.segment(t, s, o, n, p["weights"])
            if not fast:
                x = self.aug.change_speed(x, self.sr, p["speed_sr"], self.L)
                assert x.shape[-1] == self.L, (x.shape, self.L)
            out.append(apply_gain(x, p))
        return self.group(torch.stack(out))


class TrackDataset(_Base):
    """Full tracks for validation / test. Returns (targets (S, T) float32, track name).

    cache=True keeps the resampled tracks in memory after the first pass (valid: ~14 tracks x 4 stems,
    ~260 MB float32); each DataLoader worker keeps its own copy, so use num_workers=0 with it.
    """

    def __init__(self, root=None, split="valid", targets=None, cfg="musdb", cache=False):
        super().__init__(root, split, targets, cfg)
        self.cache = {} if cache else None

    def __len__(self):
        return len(self.tracks)

    def load(self, t):
        """All stems of track t at self.sr: (n_stems, T) float32."""
        x = np.stack([sf.read(self.path(t, s), dtype="float32", always_2d=True)[0].mean(1) for s in self.stems])
        return self.rs(torch.from_numpy(x))

    def __getitem__(self, idx):
        if self.cache is not None and idx in self.cache:
            stems = self.cache[idx]
        else:
            stems = self.load(idx)
            if self.cache is not None:
                self.cache[idx] = stems
        return self.group(stems), self.names[idx]
