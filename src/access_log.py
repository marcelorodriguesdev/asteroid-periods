"""Append-only log of every access to an external source."""

import csv
from datetime import UTC, datetime
from pathlib import Path

FIELDS = ["url", "access_date", "excerpt_used", "status"]


def log_access(path: Path, url: str, excerpt: str, status: str = "verified") -> None:
    """Append one row to the access log.

    Parameters
    ----------
    path : Path
        CSV file; created with a header when missing.
    url : str
        Address that was accessed.
    excerpt : str
        What was used from the response.
    status : str
        ``"verified"`` or ``"unverified: <reason>"``.
    """
    if status != "verified" and not status.startswith("unverified: "):
        raise ValueError(f"Invalid status {status!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(FIELDS)
        today = datetime.now(UTC).date().isoformat()
        writer.writerow([url, today, excerpt, status])
