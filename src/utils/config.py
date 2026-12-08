"""Load YAML configs from <project>/configs and resolve project-relative paths."""
import os

import yaml

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIGS = os.path.join(PROJECT, "configs")


def load_config(name_or_path="musdb"):
    """'musdb' -> configs/musdb.yaml; an existing file path is loaded as is."""
    path = name_or_path if os.path.isfile(name_or_path) else os.path.join(CONFIGS, name_or_path + ".yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def project_path(p):
    """Relative paths in configs are relative to the project root, not the current directory."""
    return p if os.path.isabs(p) else os.path.join(PROJECT, p)
