"""MUSDB18-HQ -> 16 kHz mono, split into train/valid/test like the MSS literature (86 / 14 / 50),
read from the folders data/musdb18hq/{train,val,test}.

All settings (stems, split lists, sample rate, output formats, ...) come from configs/musdb.yaml;
command-line flags only override them for one run.

Run from the project root:
    python src/data/prepare_musdb.py                                  # everything from configs/musdb.yaml
    python src/data/prepare_musdb.py --formats npy --workers 4
    python src/data/prepare_musdb.py --limit 2 --out /tmp/smoke       # quick check, first 2 tracks per split

Output (<out>/):
    npy/{train,valid,test}/<track>.npy   float16 (n_stems, T), rows in `dataset.stems` order -> data/dataset.py
    wav/{train,valid,test}/<track>/<name>.wav for each `prepare.wav_stems`        -> UMX, Conv-TasNet, tau analysis
    splits/{train,valid,test}.txt        track names, one per line (cite these in the paper)
    manifest.csv                         split, track, samples, seconds, peak
    meta.json                            the full config used + counts, for reproducibility

Processing, identical for every track and stem: stereo -> mono by averaging L/R, then
torchaudio.functional.resample (windowed sinc, its defaults). Groups such as accompaniment are sums of stems.
Existing outputs are skipped, so an interrupted run can simply be restarted (--overwrite to redo).
"""
import argparse, csv, datetime, json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np, soundfile as sf, torch, torchaudio
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from data.splits import list_tracks  # noqa: E402
from utils.config import load_config, project_path  # noqa: E402


def load_mono(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)  # (T, C)
    return torch.from_numpy(x.mean(1)), sr


def outputs(job):
    out = []
    if "npy" in job["formats"]:
        out.append(os.path.join(job["out"], "npy", job["split"], job["name"] + ".npy"))
    if "wav" in job["formats"]:
        out += [os.path.join(job["out"], "wav", job["split"], job["name"], s + ".wav") for s in job["wav_stems"]]
    return out


def process(job):
    torch.set_num_threads(1)
    files, sr_out = outputs(job), job["sr"]
    audio = {}
    for s in ("mixture",) + job["stems"]:
        x, sr = load_mono(os.path.join(job["folder"], s + ".wav"))
        audio[s] = torchaudio.functional.resample(x, sr, sr_out) if sr != sr_out else x
    for g, members in job["groups"].items():
        if g not in audio:
            audio[g] = sum(audio[m] for m in members)
    T = audio["mixture"].shape[0]
    peak = max(float(v.abs().max()) for v in audio.values())
    if not job["overwrite"] and all(os.path.exists(f) for f in files):
        return job["split"], job["name"], T, peak, "skip"
    if "npy" in job["formats"]:
        os.makedirs(os.path.dirname(files[0]), exist_ok=True)
        np.save(files[0], torch.stack([audio[s] for s in job["stems"]]).numpy().astype(np.float16))
    if "wav" in job["formats"]:
        d = os.path.join(job["out"], "wav", job["split"], job["name"])
        os.makedirs(d, exist_ok=True)
        for s in job["wav_stems"]:
            sf.write(os.path.join(d, s + ".wav"), audio[s].numpy(), sr_out, subtype=job["wav_subtype"])
    return job["split"], job["name"], T, peak, "done"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="musdb", help="name in configs/ or a path to a yaml file")
    p.add_argument("--root", help="override dataset.root")
    p.add_argument("--out", help="override prepare.out")
    p.add_argument("--sr", type=int, help="override prepare.sample_rate")
    p.add_argument("--formats", help="override prepare.formats, comma list of npy, wav")
    p.add_argument("--wav-subtype", help="override prepare.wav_subtype")
    p.add_argument("--workers", type=int, help="override prepare.workers")
    p.add_argument("--limit", type=int, default=0, help="only the first N tracks of each split (smoke test)")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    cfg = load_config(a.config)
    ds, pr, sp = cfg["dataset"], cfg["prepare"], cfg["splits"]
    if a.root: ds["root"] = a.root
    if a.out: pr["out"] = a.out
    if a.sr: pr["sample_rate"] = a.sr
    if a.formats: pr["formats"] = [f.strip() for f in a.formats.split(",") if f.strip()]
    if a.wav_subtype: pr["wav_subtype"] = a.wav_subtype
    if a.workers: pr["workers"] = a.workers
    workers = pr["workers"] or max(1, (os.cpu_count() or 2) // 2)
    root, out = project_path(ds["root"]), project_path(pr["out"])

    stems, groups = tuple(ds["stems"]), ds["groups"]
    assert set(pr["formats"]) <= {"npy", "wav"} and pr["formats"], f"bad formats {pr['formats']}"
    known = {"mixture", *stems, *groups}
    assert set(pr["wav_stems"]) <= known, f"wav_stems {set(pr['wav_stems']) - known} not a stem or group"
    assert all(set(m) <= set(stems) for m in groups.values()), "groups may only contain stems"

    tracks = list_tracks(root, cfg)
    counts = {s: sum(t[0] == s for t in tracks) for s in sp["names"]}
    print(f"found {counts} (expected {sp['expected']})")
    if counts != sp["expected"]:
        print("WARNING: split sizes differ from the expected ones in the config", file=sys.stderr)
    if a.limit:
        tracks = [t for s in sp["names"] for t in [t for t in tracks if t[0] == s][: a.limit]]

    os.makedirs(os.path.join(out, "splits"), exist_ok=True)
    for s in sp["names"]:
        with open(os.path.join(out, "splits", s + ".txt"), "w") as f:
            f.writelines(n + "\n" for sp_, _, n in tracks if sp_ == s)

    base = {"out": out, "sr": pr["sample_rate"], "formats": set(pr["formats"]), "stems": stems,
            "groups": groups, "wav_stems": pr["wav_stems"], "wav_subtype": pr["wav_subtype"],
            "overwrite": a.overwrite}
    jobs = [dict(base, split=s, folder=folder, name=n) for s, folder, n in tracks]
    rows, clipped, status = [None] * len(jobs), [], {"done": 0, "skip": 0}
    with ProcessPoolExecutor(workers) as ex, \
            tqdm(total=len(jobs), unit="track", desc="prepare", dynamic_ncols=True) as bar:
        futures = {ex.submit(process, j): i for i, j in enumerate(jobs)}  # finish in any order
        for fut in as_completed(futures):
            s, n, T, peak, st = fut.result()
            rows[futures[fut]] = {"split": s, "track": n, "samples": T,
                                  "seconds": round(T / pr["sample_rate"], 3), "peak": round(peak, 4)}
            if peak > 1.0:
                clipped.append(n)
            status[st] += 1
            bar.set_postfix(status, refresh=False)
            bar.set_description(f"{s:5s} {n[:32]:32s}")
            bar.update()

    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    hours = {s: round(sum(r["seconds"] for r in rows if r["split"] == s) / 3600, 2) for s in sp["names"]}
    done = {s: sum(r["split"] == s for r in rows) for s in sp["names"]}
    meta = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "limit": a.limit,
            "torchaudio": torchaudio.__version__, "counts": done, "hours": hours, "config": cfg}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\ndone: {done} tracks, hours {hours} -> {out}")
    if clipped and "wav" in pr["formats"] and pr["wav_subtype"].startswith("PCM"):
        print(f"WARNING: {len(clipped)} tracks peak > 1.0 and were clipped in {pr['wav_subtype']} wav "
              f"(npy is unaffected); set prepare.wav_subtype: FLOAT if this matters: {clipped}", file=sys.stderr)


if __name__ == "__main__":
    main()
