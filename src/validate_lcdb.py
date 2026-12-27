"""Classify measured periods against LCDB values."""

import math
from typing import Any

AGREES = "agrees"
AGREES_DOUBLE = "agrees with double-period"
DISAGREES = "disagrees"
NO_PUBLISHED = "no published period"
INSUFFICIENT = "insufficient data"


def has_enough_data(
    n_points: int, n_nights: int, coverage: float, quality: dict[str, Any]
) -> bool:
    """Apply the minimum-data rules.

    Parameters
    ----------
    n_points : int
        Accepted photometric points.
    n_nights : int
        Distinct session dates.
    coverage : float
        Fraction of rotation phase covered.
    quality : dict
        ``quality`` section of the configuration.

    Returns
    -------
    bool
        True when a comparison is meaningful.
    """
    return (
        n_points >= quality["min_points"]
        and n_nights >= quality["min_nights"]
        and coverage >= quality["min_phase_coverage"]
    )


def is_clean_fold(amplitude: float, rms: float, quality: dict[str, Any]) -> bool:
    """Test whether the folded signal stands clearly above the scatter.

    Parameters
    ----------
    amplitude : float
        Model peak-to-peak range in magnitudes.
    rms : float
        Residual RMS in magnitudes.
    quality : dict
        ``quality`` section of the configuration.

    Returns
    -------
    bool
        True when amplitude / RMS reaches the threshold.
    """
    return rms > 0 and amplitude / rms >= quality["clean_amplitude_to_rms"]


def classify(
    adopted: float,
    other: float,
    published: float,
    enough_data: bool,
    rtol: float,
) -> str:
    """Return the agreement class.

    Parameters
    ----------
    adopted : float
        Adopted period in hours.
    other : float
        The non-adopted candidate in hours.
    published : float
        LCDB period in hours; NaN when absent.
    enough_data : bool
        Result of :func:`has_enough_data`.
    rtol : float
        Relative tolerance.

    Returns
    -------
    str
        One of the five classes.
    """
    if not enough_data:
        return INSUFFICIENT
    if published is None or math.isnan(published):
        return NO_PUBLISHED

    def close(value: float) -> bool:
        return abs(value - published) / published <= rtol

    if close(adopted):
        return AGREES
    if close(other) or close(2 * adopted) or close(adopted / 2):
        return AGREES_DOUBLE
    return DISAGREES
