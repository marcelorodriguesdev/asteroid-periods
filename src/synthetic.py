"""Synthetic recovery test using the sampling of real series."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.periodogram import Series, find_period

logger = logging.getLogger(__name__)


def make_synthetic(
    template: Series,
    period_hours: float,
    noise: float,
    recovery: dict[str, Any],
    rng: np.random.Generator,
) -> Series:
    """Replace magnitudes by a double-peaked signal with a known period.

    Parameters
    ----------
    template : Series
        Supplies times (days) and session labels.
    period_hours : float
        Injected rotation period.
    noise : float
        Gaussian noise in magnitudes.
    recovery : dict
        ``recovery`` section of the configuration.
    rng : numpy.random.Generator
        Seeded generator.

    Returns
    -------
    Series
        Synthetic photometry.
    """
    phase = 2 * np.pi * (template.time - template.time.min()) * 24.0 / period_hours
    shift = rng.uniform(0, 2 * np.pi, size=2)
    signal = recovery["amplitude_mag"] * np.cos(2 * phase + shift[0]) + recovery[
        "first_harmonic_mag"
    ] * np.cos(phase + shift[1])
    offsets = rng.normal(0, recovery["offset_scatter_mag"], template.session.max() + 1)
    mag = signal + offsets[template.session] + rng.normal(0, noise, len(phase))
    return Series(template.time, mag, np.full(len(mag), noise), template.session)


def run_recovery(templates: list[Series], config: dict[str, Any]) -> pd.DataFrame:
    """Inject and recover periods over a grid of periods and noise levels.

    Parameters
    ----------
    templates : list of Series
        Real sampling patterns, chosen at random per trial.
    config : dict
        Full configuration.

    Returns
    -------
    pandas.DataFrame
        One row per trial: injected and recovered periods (hours), noise
        (magnitudes) and whether they agree within ``validation.period_rtol``.
    """
    if not templates:
        raise ValueError("Recovery test needs at least one sampling template")
    recovery = config["recovery"]
    rtol = config["validation"]["period_rtol"]
    rng = np.random.default_rng(config["seed"])
    rows = []
    for period in recovery["periods_hours"]:
        for noise in recovery["noise_mag"]:
            for trial in range(recovery["trials"]):
                template = templates[rng.integers(len(templates))]
                series = make_synthetic(template, period, noise, recovery, rng)
                found = find_period(series, config, with_uncertainty=False)
                error = abs(found.adopted_period - period) / period
                rows.append(
                    {
                        "period_hours": period,
                        "noise_mag": noise,
                        "trial": trial,
                        "recovered_hours": found.adopted_period,
                        "success": bool(error <= rtol),
                    }
                )
            logger.info("Recovery P=%s h noise=%s done", period, noise)
    return pd.DataFrame(rows)
