"""Rename MUSDB18-HQ track folders to safe names: only [A-Za-z0-9_-], no spaces, '&', quotes, ...

    "Johnny Lokke - Promises & Lies"  ->  "Johnny_Lokke-Promises_and_Lies"

Run once after extracting MUSDB18-HQ (and after moving the valid tracks to val/), from the project root:
    python src/data/rename_tracks.py                      # renames data/musdb18hq/{train,val,test}/*
    python src/data/rename_tracks.py --dry-run

Writes <root>/track_names.csv (split, original, safe) so the original names can still be cited.
Already-safe names are left alone, so the script can be re-run.
"""
import argparse, csv, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
from data.splits import safe_name  # noqa: E402
from utils.config import load_config, project_path  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="musdb")
    p.add_argument("--root", default=None, help="override dataset.root")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    cfg = load_config(a.config)
    root = project_path(a.root or cfg["dataset"]["root"])
    folders = cfg["splits"]["folders"]
    mapping_file = os.path.join(root, "track_names.csv")
    known = {}  # safe -> original, kept from an earlier run
    if os.path.isfile(mapping_file):
        known = {r["safe"]: r["original"] for r in csv.DictReader(open(mapping_file))}

    rows, renamed = [], 0
    for split in cfg["splits"]["names"]:
        d = os.path.join(root, folders[split])
        for name in sorted(os.listdir(d)):
            if not os.path.isdir(os.path.join(d, name)):
                continue
            new = safe_name(name)
            if new != name:
                if os.path.exists(os.path.join(d, new)):
                    raise RuntimeError(f"cannot rename {name!r}: {new!r} already exists")
                print(f"{split:5s} {name}  ->  {new}")
                if not a.dry_run:
                    os.rename(os.path.join(d, name), os.path.join(d, new))
                renamed += 1
            rows.append({"split": split, "original": known.get(new, name), "safe": new})

    if len({r["safe"] for r in rows}) != len(rows):
        raise RuntimeError("two tracks map to the same safe name")
    if not a.dry_run:
        rows.sort(key=lambda r: (cfg["splits"]["names"].index(r["split"]), r["safe"]))
        with open(mapping_file, "w", newline="") as f:
            w = csv.DictWriter(f, ["split", "original", "safe"]); w.writeheader(); w.writerows(rows)
    print(f"{renamed} renamed, {len(rows)} tracks" + (" (dry run)" if a.dry_run else f", mapping in {mapping_file}"))


if __name__ == "__main__":
    main()
