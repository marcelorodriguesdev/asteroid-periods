"""Period search with Lomb-Scargle and per-session zero points.

``astropy.timeseries.LombScargleMultiband`` is used with each observing session
as a "band": one shared sinusoid plus a free magnitude offset per session,
because ALCDEF sessions do not share a zero point.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargleMultiband
from scipy.signal import find_peaks

from src.select_targets import apparitions

METHOD = "Lomb-Scargle with per-session offsets (astropy LombScargleMultiband)"


@dataclass(frozen=True)
class Series:
    """Photometry of one asteroid, filter and apparition.

    Attributes
    ----------
    time : numpy.ndarray
        JD in days.
    mag, error : numpy.ndarray
        Magnitudes.
    session : numpy.ndarray
        Integer session index starting at zero.
    """

    time: np.ndarray
    mag: np.ndarray
    error: np.ndarray
    session: np.ndarray


@dataclass(frozen=True)
class FourierFit:
    """Fourier model with one zero point per session (magnitudes)."""

    frequency: float
    coefficients: np.ndarray
    offsets: np.ndarray
    rss: float
    n_parameters: int


@dataclass(frozen=True)
class PeriodResult:
    """Outcome of the period search; periods in hours."""

    peak_period: float
    double_period: float
    adopted_period: float
    uncertainty: float
    peak_power: float
    maxima_at_peak: int
    delta_bic_double: float
    amplitude: float
    rms: float
    phase_coverage: float


def build_series(
    points: pd.DataFrame, gap_days: float
) -> dict[tuple[str, str], Series]:
    """For each filter and band, keep the apparition with the most points.

    Parameters
    ----------
    points : pandas.DataFrame
        Clean points of one asteroid with ``jd_obs`` (days).
    gap_days : float
        Apparition gap in days.

    Returns
    -------
    dict
        ``(filter, magband)`` to :class:`Series`.
    """
    result = {}
    for key, group in points.groupby(["filter", "magband"]):
        labels = apparitions(group["jd_obs"].to_numpy(), gap_days)
        best = np.bincount(labels).argmax()
        block = group[labels == best].sort_values("jd_obs")
        errors = block["mag_err"].abs()
        usable = errors[errors > 0]
        fill = usable.median() if len(usable) else 0.02
        result[key] = Series(
            time=block["jd_obs"].to_numpy(),
            mag=block["mag"].to_numpy(),
            error=errors.where(errors > 0, fill).to_numpy(),
            session=pd.factorize(block["session_id"])[0],
        )
    return result


def frequency_grid(time: np.ndarray, search: dict[str, Any]) -> np.ndarray:
    """Build the trial frequencies.

    Parameters
    ----------
    time : numpy.ndarray
        Observation times in days.
    search : dict
        ``periodogram`` section of the configuration.

    Returns
    -------
    numpy.ndarray
        Frequencies in cycles per day.
    """
    span = max(np.ptp(time), 1.0)
    low = 24.0 / search["peak_period_hours_max"]
    high = 24.0 / search["peak_period_hours_min"]
    return np.arange(low, high, 1.0 / (search["oversample"] * span))


def power_spectrum(series: Series, frequency: np.ndarray) -> np.ndarray:
    """Lomb-Scargle power with a free zero point per session.

    Parameters
    ----------
    series : Series
        Photometry.
    frequency : numpy.ndarray
        Cycles per day.

    Returns
    -------
    numpy.ndarray
        Normalised power.
    """
    model = LombScargleMultiband(
        series.time - series.time.min(),
        series.mag,
        series.session,
        dy=series.error,
        nterms_base=1,
        nterms_band=0,
    )
    return np.asarray(model.power(frequency, method="flexible"))


def fit_fourier(series: Series, frequency: float, order: int) -> FourierFit:
    """Weighted least-squares Fourier fit with session zero points.

    Parameters
    ----------
    series : Series
        Photometry.
    frequency : float
        Fundamental frequency in cycles per day.
    order : int
        Number of harmonics.

    Returns
    -------
    FourierFit
        Coefficients, offsets and weighted residual sum of squares.
    """
    phase = 2 * np.pi * frequency * (series.time - series.time.min())
    harmonics = np.arange(1, order + 1)
    angles = np.outer(phase, harmonics)
    n_sessions = series.session.max() + 1
    design = np.hstack(
        [np.eye(n_sessions)[series.session], np.cos(angles), np.sin(angles)]
    )
    weight = 1.0 / series.error
    solution = np.linalg.lstsq(
        design * weight[:, None], series.mag * weight, rcond=None
    )[0]
    residual = (series.mag - design @ solution) * weight
    return FourierFit(
        frequency=frequency,
        coefficients=solution[n_sessions:],
        offsets=solution[:n_sessions],
        rss=float(residual @ residual),
        n_parameters=design.shape[1],
    )


def model_curve(coefficients: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Evaluate the Fourier model without zero points.

    Parameters
    ----------
    coefficients : numpy.ndarray
        Cosine terms followed by sine terms, in magnitudes.
    phase : numpy.ndarray
        Rotation phase in cycles.

    Returns
    -------
    numpy.ndarray
        Magnitudes about zero.
    """
    order = len(coefficients) // 2
    angles = 2 * np.pi * np.outer(phase, np.arange(1, order + 1))
    return np.cos(angles) @ coefficients[:order] + np.sin(angles) @ coefficients[order:]


def count_maxima(coefficients: np.ndarray, prominence_fraction: float) -> int:
    """Count significant extrema (brightness peaks) per cycle of the model.

    Parameters
    ----------
    coefficients : numpy.ndarray
        Fourier coefficients in magnitudes.
    prominence_fraction : float
        Minimum prominence as a fraction of the peak-to-peak range.

    Returns
    -------
    int
        Number of brightness maxima (magnitude minima).
    """
    flux = -model_curve(coefficients, np.linspace(0, 1, 360, endpoint=False))
    prominence = prominence_fraction * np.ptp(flux)
    if prominence == 0:
        return 0
    # Start the cycle at the faintest point so no peak straddles the edge.
    start = int(np.argmin(flux))
    cycle = np.append(np.roll(flux, -start), flux[start])
    return len(find_peaks(cycle, prominence=prominence)[0])


def period_uncertainty(
    series: Series, frequency: float, search: dict[str, Any], seed: int
) -> float:
    """Session block bootstrap of the periodogram peak near ``frequency``.

    Aliases outside the window are not represented. The result is never smaller
    than the quantisation error of the local frequency grid (step / sqrt(12)).

    Parameters
    ----------
    series : Series
        Photometry.
    frequency : float
        Best peak frequency in cycles per day.
    search : dict
        ``periodogram`` section of the configuration.
    seed : int
        Random seed.

    Returns
    -------
    float
        Standard deviation of the peak period in hours.
    """
    span = max(np.ptp(series.time), 1.0)
    half = search["bootstrap_half_width"] / span
    step = 1.0 / (search["oversample"] * span * 4)
    local = np.arange(max(frequency - half, step), frequency + half, step)
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(series.session == i) for i in np.unique(series.session)]
    periods = []
    for _ in range(search["bootstrap_samples"]):
        picks = rng.integers(len(members), size=len(members))
        rows = np.concatenate([members[i] for i in picks])
        labels = np.repeat(np.arange(len(picks)), [len(members[i]) for i in picks])
        sample = Series(series.time[rows], series.mag[rows], series.error[rows], labels)
        periods.append(24.0 / local[np.argmax(power_spectrum(sample, local))])
    floor = 24.0 * step / frequency**2 / np.sqrt(12)
    return float(max(np.std(periods, ddof=1), floor))


def phase_coverage(time: np.ndarray, period_hours: float, bins: int) -> float:
    """Fraction of rotation phase bins holding at least one observation.

    Parameters
    ----------
    time : numpy.ndarray
        JD in days.
    period_hours : float
        Folding period.
    bins : int
        Number of phase bins.

    Returns
    -------
    float
        Between 0 and 1.
    """
    phase = ((time - time.min()) * 24.0 / period_hours) % 1.0
    return len(np.unique((phase * bins).astype(int))) / bins


def find_period(
    series: Series, config: dict[str, Any], with_uncertainty: bool = True
) -> PeriodResult:
    """Search for the rotation period and test the double-period case.

    The candidate is the periodogram peak. If the Fourier model folded at that
    period has at least two maxima it is adopted; otherwise twice the period is
    adopted, following the usual two-maxima shape of asteroid lightcurves.

    Parameters
    ----------
    series : Series
        Photometry.
    config : dict
        Full configuration.
    with_uncertainty : bool
        Run the bootstrap; otherwise the uncertainty is NaN.

    Returns
    -------
    PeriodResult
        Periods and uncertainty in hours, amplitude and RMS in magnitudes.
    """
    search = config["periodogram"]
    order = search["fourier_order"]
    frequency = frequency_grid(series.time, search)
    power = power_spectrum(series, frequency)
    best = float(frequency[np.argmax(power)])
    single = fit_fourier(series, best, order)
    # Twice the period with twice the harmonics nests the single-period model.
    double = fit_fourier(series, best / 2, 2 * order)
    n = len(series.time)
    bic_single = n * np.log(single.rss / n) + single.n_parameters * np.log(n)
    bic_double = n * np.log(double.rss / n) + double.n_parameters * np.log(n)
    maxima = count_maxima(single.coefficients, search["min_peak_prominence_fraction"])
    factor = 1 if maxima >= 2 else 2
    chosen = single if factor == 1 else double
    period = 24.0 / chosen.frequency
    sigma = float("nan")
    if with_uncertainty:
        sigma = factor * period_uncertainty(series, best, search, config["seed"])
    curve = model_curve(chosen.coefficients, np.linspace(0, 1, 360))
    residual = (
        series.mag
        - chosen.offsets[series.session]
        - model_curve(
            chosen.coefficients,
            (series.time - series.time.min()) * chosen.frequency,
        )
    )
    return PeriodResult(
        peak_period=24.0 / best,
        double_period=48.0 / best,
        adopted_period=period,
        uncertainty=sigma,
        peak_power=float(power.max()),
        maxima_at_peak=maxima,
        delta_bic_double=float(bic_single - bic_double),
        amplitude=float(np.ptp(curve)),
        rms=float(np.sqrt(np.mean(residual**2))),
        phase_coverage=phase_coverage(
            series.time, period, config["quality"]["phase_bins"]
        ),
    )


def fold_binned(
    series: Series, period_hours: float, order: int, bins: int
) -> pd.DataFrame:
    """Phase-fold offset-corrected magnitudes and average them in bins.

    Parameters
    ----------
    series : Series
        Photometry.
    period_hours : float
        Folding period.
    order : int
        Harmonics used to estimate session zero points.
    bins : int
        Number of phase bins.

    Returns
    -------
    pandas.DataFrame
        ``phase`` (cycles), ``mag``, ``mag_std`` (magnitudes), ``n``, ``model``.
    """
    fit = fit_fourier(series, 24.0 / period_hours, order)
    phase = ((series.time - series.time.min()) * fit.frequency) % 1.0
    table = pd.DataFrame(
        {
            "bin": np.minimum((phase * bins).astype(int), bins - 1),
            "mag": series.mag - fit.offsets[series.session],
        }
    )
    result = table.groupby("bin")["mag"].agg(["mean", "std", "size"]).reset_index()
    centre = (result["bin"] + 0.5) / bins
    return pd.DataFrame(
        {
            "phase": centre,
            "mag": result["mean"],
            "mag_std": result["std"].fillna(0.0),
            "n": result["size"],
            "model": model_curve(fit.coefficients, centre.to_numpy()),
        }
    )
