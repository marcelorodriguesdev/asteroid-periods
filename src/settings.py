"""Configuration loading and project paths."""

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
ACCESS_LOG = ROOT / "references" / "access_log.csv"
TARGETS_CSV = ROOT / "config" / "targets.csv"
SKIPPED_CSV = ROOT / "config" / "skipped.csv"
MANIFEST = ROOT / "state" / "manifest.json"


def load_config(path: Path = ROOT / "config" / "search.yml") -> dict[str, Any]:
    """Read the YAML configuration.

    Parameters
    ----------
    path : Path
        Location of the YAML file.

    Returns
    -------
    dict
        Analysis constants; units are documented in the file.
    """
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")
    return config
