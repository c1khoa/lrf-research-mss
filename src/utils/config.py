"""The ONLY place that loads parameters: YAML files in <project>/configs (rules: docs/02_config-rules.md).

    cfg = load_config("musdb")                       # configs/musdb.yaml (or a path to a yaml file)
    cfg = load_config("musdb", {"augment": {"flip": 0.5}})   # with per-run overrides, deep-merged
    pad = need(cfg, "augment.speed.pad")             # a required value; KeyError names the missing key
    cfg = load_run_config(["musdb", "train", "lrf"], ["train.steps=2000"])   # a run: several files + --set

Code never hard-codes a tunable number and never supplies its own default: a missing key is an error,
so every value used by a run is visible in the yaml (and can be logged with it).
"""
import copy, os

import yaml

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIGS = os.path.join(PROJECT, "configs")


def merge(base, override):
    """Deep merge: nested dicts are merged key by key, any other value in `override` replaces the base one."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(name_or_path="musdb", override=None):
    """'musdb' -> configs/musdb.yaml; an existing file path is loaded as is; `override` is deep-merged on top.
    A top-level `inherit: <name>` loads that config first and merges this file over it (variants such as
    configs/lrf_fixed.yaml only list what differs)."""
    path = name_or_path if os.path.isfile(name_or_path) else os.path.join(CONFIGS, name_or_path + ".yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("inherit", None)
    if base is not None:
        cfg = merge(load_config(base), cfg)
    return merge(cfg, override)


def parse_sets(sets):
    """['train.steps=2000', 'model.liquid=false'] -> nested override dict. Values are parsed as YAML
    (numbers, booleans, null, lists like [1, 2])."""
    out = {}
    for item in sets or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set expects key.path=value, got {item!r}")
        node = out
        *parents, leaf = key.strip().split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(value)
    return out


def load_run_config(names, sets=None):
    """Merge several configs (later files win) and apply --set overrides. Every override key must already
    exist, so a typo fails loudly instead of silently adding an unused key."""
    cfg = {}
    for name in names:
        cfg = merge(cfg, load_config(name))
    override = parse_sets(sets)
    _check_keys(cfg, override)
    return merge(cfg, override)


def _check_keys(cfg, override, prefix=""):
    for k, v in override.items():
        if not isinstance(cfg, dict) or k not in cfg:
            raise KeyError(f"--set {prefix}{k}: no such key in the loaded configs")
        if isinstance(v, dict) and isinstance(cfg[k], dict):
            _check_keys(cfg[k], v, f"{prefix}{k}.")


def save_config(cfg, path):
    """Write the full config of a run (docs/02 rule 6)."""
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def need(cfg, dotted):
    """cfg['a']['b']['c'] for 'a.b.c'; KeyError with the full key if any level is missing."""
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"config key '{dotted}' is missing (add it to configs/*.yaml)")
        node = node[part]
    return node


def project_path(p):
    """Relative paths in configs are relative to the project root, not the current directory."""
    return p if os.path.isabs(p) else os.path.join(PROJECT, p)
