"""Choose targets with a rule fixed before any period is computed."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.alcdef_web import ObjectListing, download_object, fetch_listing

logger = logging.getLogger(__name__)


def candidate_pool(lcdb: pd.DataFrame, selection: dict[str, Any]) -> pd.DataFrame:
    """Filter LCDB rows that satisfy the published-data part of the rule.

    Parameters
    ----------
    lcdb : pandas.DataFrame
        Output of ``parse_summary``; periods in hours.
    selection : dict
        ``selection`` section of the configuration.

    Returns
    -------
    pandas.DataFrame
        Candidates ordered by number.
    """
    keep = (
        lcdb["number"].between(selection["number_min"], selection["number_max"])
        & lcdb["quality"].isin(selection["lcdb_quality"])
        & lcdb["period_hours"].between(
            selection["period_hours_min"], selection["period_hours_max"]
        )
        & (lcdb["binary"] == "")
        & ~lcdb["notes"].str.contains("T", regex=False)
        & (lcdb["period_flag"] == "")
    )
    return lcdb[keep].sort_values("number").reset_index(drop=True)


def apparitions(days: np.ndarray, gap_days: float) -> np.ndarray:
    """Label observations separated by long gaps as different apparitions.

    Parameters
    ----------
    days : numpy.ndarray
        Times in days (JD or ordinal days).
    gap_days : float
        A gap longer than this starts a new apparition.

    Returns
    -------
    numpy.ndarray
        Integer label per input element, in input order.
    """
    order = np.argsort(days, kind="stable")
    steps = np.diff(days[order], prepend=days[order][:1]) > gap_days
    labels = np.empty(len(days), dtype=int)
    labels[order] = np.cumsum(steps)
    return labels


def is_eligible(
    listing: ObjectListing, selection: dict[str, Any], gap_days: float
) -> bool:
    """Check that one filter has enough sessions and nights in one apparition.

    Parameters
    ----------
    listing : ObjectListing
        ALCDEF session list.
    selection : dict
        ``selection`` section of the configuration.
    gap_days : float
        Apparition gap in days.

    Returns
    -------
    bool
        True when the data part of the rule is met.
    """
    table = pd.DataFrame(
        [(s.date.toordinal(), s.filter, s.magband) for s in listing.sessions],
        columns=["day", "filter", "magband"],
    )
    for _, group in table.groupby(["filter", "magband"]):
        labels = apparitions(group["day"].to_numpy(float), gap_days)
        for _, block in group.groupby(labels):
            if (
                len(block) >= selection["min_sessions_in_apparition"]
                and block["day"].nunique() >= selection["min_nights_in_apparition"]
            ):
                return True
    return False


def selection_rule(config: dict[str, Any], release: str) -> str:
    """Describe the selection rule in one sentence.

    Parameters
    ----------
    config : dict
        Full configuration.
    release : str
        LCDB release date.

    Returns
    -------
    str
        Text stored next to every target.
    """
    s = config["selection"]
    return (
        f"LCDB {release}: numbers {s['number_min']}-{s['number_max']}, "
        f"U in {'/'.join(s['lcdb_quality'])}, period "
        f"{s['period_hours_min']}-{s['period_hours_max']} h, no binary, tumbling "
        f"or period flag; shuffled with seed {config['seed']}; first "
        f"{s['n_targets']} with >= {s['min_sessions_in_apparition']} ALCDEF "
        f"sessions on >= {s['min_nights_in_apparition']} nights in one filter "
        "and apparition; a candidate whose ALCDEF download returns HTTP 500 is "
        "skipped and recorded"
    )


def select_targets(
    lcdb: pd.DataFrame,
    release: str,
    config: dict[str, Any],
    raw_dir: Path,
    log_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the rule, downloading ALCDEF files of the chosen asteroids.

    Parameters
    ----------
    lcdb : pandas.DataFrame
        LCDB summary table.
    release : str
        LCDB release date.
    config : dict
        Full configuration.
    raw_dir : Path
        Root of the raw data directory.
    log_path : Path
        Access log CSV.

    Returns
    -------
    pandas.DataFrame
        Targets: ``number``, ``name``, ``selection_rule``.
    pandas.DataFrame
        Skipped candidates: ``number``, ``name``, ``error``.
    """
    selection = config["selection"]
    pool = candidate_pool(lcdb, selection)
    order = np.random.default_rng(config["seed"]).permutation(len(pool))
    rule = selection_rule(config, release)
    session = requests.Session()
    chosen, skipped = [], []
    for row in pool.iloc[order[: selection["max_candidates"]]].itertuples():
        listing = fetch_listing(session, row.number, config, log_path)
        if listing and is_eligible(listing, selection, config["apparition_gap_days"]):
            try:
                download_object(session, listing, raw_dir, config, log_path)
            except requests.HTTPError as error:
                if error.response is None or error.response.status_code != 500:
                    raise
                logger.warning("Skipping %d %s: %s", row.number, listing.name, error)
                skipped.append((row.number, listing.name, str(error)))
                continue
            chosen.append((row.number, listing.name, rule))
            logger.info("Selected %d %s (%d)", row.number, listing.name, len(chosen))
        if len(chosen) == selection["n_targets"]:
            break
    if len(chosen) < selection["n_targets"]:
        raise RuntimeError(
            f"Only {len(chosen)} targets found within "
            f"{selection['max_candidates']} candidates"
        )
    table = pd.DataFrame(chosen, columns=["number", "name", "selection_rule"])
    failures = pd.DataFrame(skipped, columns=["number", "name", "error"])
    return table.sort_values("number").reset_index(drop=True), failures
