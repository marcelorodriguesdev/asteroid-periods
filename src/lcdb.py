"""Download and read the public LCDB summary table."""

import logging
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.http import request

logger = logging.getLogger(__name__)

# Zero-based character slices from the LCDB readme, section 4.1.3.
_COLUMNS = {
    "number": (0, 7),
    "name": (10, 40),
    "period_flag": (143, 144),
    "period_hours": (145, 158),
    "quality": (187, 189),
    "notes": (190, 195),
    "binary": (196, 199),
}


def download_lcdb(raw_dir: Path, config: dict[str, Any], log_path: Path) -> Path:
    """Download the LCDB public release once and return the archive path.

    Parameters
    ----------
    raw_dir : Path
        Root of the raw data directory.
    config : dict
        Full configuration.
    log_path : Path
        Access log CSV.

    Returns
    -------
    Path
        Zip archive; never overwritten once present.
    """
    path = raw_dir / "lcdb" / "LCLIST_PUB_CURRENT.zip"
    if path.exists():
        return path
    url = config["sources"]["lcdb_zip_url"]
    response = request(
        requests.Session(),
        url,
        "LCDB public release archive",
        log_path,
        config["download"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


def parse_summary(text: str) -> tuple[pd.DataFrame, str]:
    """Parse the fixed-width LCDB summary table.

    Parameters
    ----------
    text : str
        Content of ``lc_summary_pub.txt``.

    Returns
    -------
    pandas.DataFrame
        Numbered asteroids with period in hours and quality code.
    str
        Release date printed in the file header.
    """
    release = re.search(r"GENERATED:\s*(.+)", text)
    if not release:
        raise ValueError("LCDB summary has no GENERATED line")
    rows = []
    for line in text.splitlines():
        if not line[:7].strip().isdigit():
            continue
        rows.append({key: line[a:b].strip() for key, (a, b) in _COLUMNS.items()})
    if not rows:
        raise ValueError("No numbered asteroids found in the LCDB summary")
    table = pd.DataFrame(rows)
    table["number"] = table["number"].astype(int)
    table["period_hours"] = pd.to_numeric(table["period_hours"].replace("", None))
    return table, release.group(1).strip()


def load_summary(archive: Path, member: str) -> tuple[pd.DataFrame, str]:
    """Read the summary table straight from the release archive.

    Parameters
    ----------
    archive : Path
        LCDB zip file.
    member : str
        Name of the summary file inside the archive.

    Returns
    -------
    tuple
        Same as :func:`parse_summary`.
    """
    with zipfile.ZipFile(archive) as bundle:
        return parse_summary(bundle.read(member).decode("latin-1"))
