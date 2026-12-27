"""Check ALCDEF for new observations of the selected asteroids.

Uses only the public web search form (see the README, "Data terms"). Compares
the live session list with ``state/manifest.json``. Uploads nothing.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src import settings
from src.alcdef_web import download_object, fetch_listing, listing_signature

logger = logging.getLogger(__name__)


def has_changed(signature: str, entry: dict[str, Any] | None) -> bool:
    """Compare a live listing signature with the manifest entry.

    Parameters
    ----------
    signature : str
        Full SHA-256 of the live session list.
    entry : dict or None
        Manifest entry; ``listing`` holds the processed signature prefix.

    Returns
    -------
    bool
        True when the object is new or its session list differs.
    """
    return entry is None or not signature.startswith(entry["listing"])


def check_targets(
    numbers: list[int],
    manifest: dict[str, Any],
    config: dict[str, Any],
    raw_dir: Path,
    log_path: Path,
) -> list[int]:
    """Find asteroids with a changed session list and download their data.

    Parameters
    ----------
    numbers : list of int
        Selected asteroid numbers.
    manifest : dict
        Content of ``state/manifest.json``.
    config : dict
        Full configuration.
    raw_dir : Path
        Root of the raw data directory.
    log_path : Path
        Access log CSV.

    Returns
    -------
    list of int
        Changed asteroids.
    """
    changed = []
    for number in numbers:
        session = requests.Session()
        listing = fetch_listing(session, number, config, log_path)
        if listing is None:
            raise RuntimeError(f"ALCDEF no longer lists asteroid {number}")
        if has_changed(listing_signature(listing), manifest.get(str(number))):
            download_object(session, listing, raw_dir, config, log_path)
            changed.append(number)
    return changed


def main() -> None:
    """Check all targets and write the changed numbers to a file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    changed = check_targets(
        pd.read_csv(settings.TARGETS_CSV)["number"].tolist(),
        json.loads(settings.MANIFEST.read_text()),
        settings.load_config(),
        settings.RAW_DIR,
        settings.ACCESS_LOG,
    )
    args.output.write_text(" ".join(map(str, changed)))
    logger.info("Changed asteroids: %s", changed or "none")


if __name__ == "__main__":
    main()
