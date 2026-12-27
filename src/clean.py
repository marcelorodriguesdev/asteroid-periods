"""Put times on one system and remove unusable points."""

from typing import Any

import numpy as np
import pandas as pd

TIME_SYSTEM = "JD (UTC), mid-exposure, observer frame (no light-time correction)"
_EXPOSURE_SHIFT = {"MID": 0.0, "START": 0.5, "END": -0.5}


def to_common_time(points: pd.DataFrame) -> pd.DataFrame:
    """Add ``jd_obs``: mid-exposure JD without light-time correction.

    The ALCDEF standard defines ``JD_asteroid = JD_earth + LTCDAYS``. For
    ``LTCAPP=POINT`` the single LTCDAYS value is an approximation.

    Parameters
    ----------
    points : pandas.DataFrame
        Parsed points with ``jd``, ``ltc_app``, ``ltc_days``, ``exp_jd`` and
        ``exposure_seconds``.

    Returns
    -------
    pandas.DataFrame
        Copy with ``jd_obs`` in days.
    """
    unknown = set(points["exp_jd"]) - set(_EXPOSURE_SHIFT)
    if unknown:
        raise ValueError(f"Unknown EXPJD values: {sorted(unknown)}")
    applied = points["ltc_app"].isin(["AVERAGE", "POINT"])
    exposure_days = points["exposure_seconds"].clip(lower=0) / 86400.0
    result = points.copy()
    result["jd_obs"] = (
        points["jd"]
        - np.where(applied, points["ltc_days"], 0.0)
        + points["exp_jd"].map(_EXPOSURE_SHIFT) * exposure_days
    )
    return result


def clean_points(
    points: pd.DataFrame, cleaning: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove invalid points, clip outliers and drop tiny sessions.

    The ALCDEF standard defines no "bad point" flag, so none is applied.

    Parameters
    ----------
    points : pandas.DataFrame
        Points with ``mag`` and ``mag_err`` in magnitudes and ``session_id``.
    cleaning : dict
        ``cleaning`` section of the configuration.

    Returns
    -------
    pandas.DataFrame
        Accepted points.
    dict
        Number of rows removed by each rule.
    """
    valid = np.isfinite(points["jd_obs"]) & points["mag"].abs().lt(90)
    result = points[valid]
    noisy = result["mag_err"].abs() > cleaning["max_mag_error"]
    result = result[~noisy]
    median = result.groupby("session_id")["mag"].transform("median")
    deviation = (result["mag"] - median).abs()
    scale = 1.4826 * deviation.groupby(result["session_id"]).transform("median")
    outlier = (scale > 0) & (deviation > cleaning["sigma_clip"] * scale)
    result = result[~outlier]
    size = result.groupby("session_id")["mag"].transform("size")
    small = size < cleaning["min_points_per_session"]
    removed = {
        "invalid_value": int((~valid).sum()),
        "large_error": int(noisy.sum()),
        "sigma_clipped": int(outlier.sum()),
        "short_session": int(small.sum()),
    }
    return result[~small].reset_index(drop=True), removed
