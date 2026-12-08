"""Standard MUSDB18-HQ split (86 / 14 / 50), stored by folder: <root>/{train,val,test}/<track>/.

The folder map and the official valid list live in configs/musdb.yaml; val/ must hold exactly that list.
Track folders use safe names (see safe_name and src/data/rename_tracks.py); the config keeps the official
names and they are converted here.
"""
import os, re


def safe_name(name):
    """'Johnny Lokke - Promises & Lies' -> 'Johnny_Lokke-Promises_and_Lies'. Only [A-Za-z0-9_-] remain."""
    s = name.replace(" - ", "-").replace("&", "and")
    s = re.sub(r"['’.,()]", "", s)
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_-")


def list_tracks(root, cfg):
    """[(split, folder_path, name)] for every track folder with a mixture.wav, sorted by split then name.

    `splits.folders` maps our split names to folders under root, e.g. {train: train, valid: val, test: test}.
    """
    names, folders = cfg["splits"]["names"], cfg["splits"]["folders"]
    out = []
    for split in names:
        d = os.path.join(root, folders[split])
        if not os.path.isdir(d):
            raise FileNotFoundError(f"missing {d}: expected " + ", ".join(f"<root>/{folders[s]}" for s in names))
        for name in sorted(os.listdir(d)):
            if os.path.isfile(os.path.join(d, name, "mixture.wav")):
                out.append((split, os.path.join(d, name), name))
    unsafe = [n for _, _, n in out if n != safe_name(n)]
    if unsafe:
        raise RuntimeError(f"{len(unsafe)} track folders have unsafe names (e.g. {unsafe[0]!r}); "
                           "run src/data/rename_tracks.py first")
    dup = {n for _, _, n in out if sum(n == m for _, _, m in out) > 1}
    if dup:
        raise RuntimeError(f"tracks present in more than one split folder: {sorted(dup)}")
    official = cfg["splits"].get("valid_tracks")
    if official is not None and "valid" in names:
        got, want = {n for s, _, n in out if s == "valid"}, {safe_name(n) for n in official}
        if got != want:
            raise RuntimeError(f"{root}/{folders['valid']} does not match splits.valid_tracks: "
                               f"missing {sorted(want - got)}, extra {sorted(got - want)}")
    return out
