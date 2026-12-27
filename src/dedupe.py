"""Remove duplicate ALCDEF records."""

import pandas as pd


def remove_duplicates(
    points: pd.DataFrame, key: list[str], jd_decimals: int
) -> tuple[pd.DataFrame, int]:
    """Drop points that repeat the same key, keeping the last one read.

    Parameters
    ----------
    points : pandas.DataFrame
        Parsed points; ``jd`` in days.
    key : list of str
        Columns that identify a duplicate.
    jd_decimals : int
        Decimals of the Julian Date (days) compared.

    Returns
    -------
    pandas.DataFrame
        Points without duplicates.
    int
        Number of rows removed.
    """
    compare = points[key].copy()
    if "jd" in compare:
        compare["jd"] = compare["jd"].round(jd_decimals)
    repeated = compare.duplicated(keep="last")
    return points[~repeated].reset_index(drop=True), int(repeated.sum())
