import numpy as np
import pytest

from src import periodogram as pg
from src import synthetic
from src import validate_lcdb as validate
from src.alcdef_parser import parse_files
from src.clean import to_common_time
from tests.conftest import FIXTURE


def test_build_series():
    points = to_common_time(parse_files([FIXTURE]))
    result = pg.build_series(points, 90.0)
    assert list(result) == [("C", "V")]
    assert len(result[("C", "V")].mag) == 5


def test_frequency_grid(config):
    grid = pg.frequency_grid(np.array([0.0, 10.0]), config["periodogram"])
    assert grid[0] == pytest.approx(1.0)
    assert grid[1] - grid[0] == pytest.approx(1 / 50)


def test_power_spectrum(series):
    frequency = np.array([3.0, 8.0])
    power = pg.power_spectrum(series, frequency)
    assert power[1] > power[0]


def test_fit_model_and_maxima(series):
    fit = pg.fit_fourier(series, 4.0, 4)
    assert len(fit.offsets) == 6
    assert pg.count_maxima(fit.coefficients, 0.15) == 2
    curve = pg.model_curve(fit.coefficients, np.linspace(0, 1, 100))
    assert np.ptp(curve) == pytest.approx(0.4, abs=0.05)
    assert pg.count_maxima(np.zeros(2), 0.15) == 0


def test_phase_coverage():
    assert pg.phase_coverage(np.array([0.0, 0.5 / 24]), 1.0, 2) == 1.0
    assert pg.phase_coverage(np.array([0.0]), 1.0, 4) == 0.25


def test_recovery_of_known_period(series, config):
    result = pg.find_period(series, config)
    assert result.adopted_period == pytest.approx(6.0, rel=0.01)
    assert result.peak_period == pytest.approx(3.0, rel=0.01)
    assert result.double_period == pytest.approx(6.0, rel=0.01)
    assert result.uncertainty < 0.1


def test_period_uncertainty_is_reproducible(series, config):
    search = config["periodogram"]
    first = pg.period_uncertainty(series, 8.0, search, seed=3)
    assert first == pg.period_uncertainty(series, 8.0, search, seed=3)
    assert first > 0


def test_fold_binned(series):
    fold = pg.fold_binned(series, 6.0, 4, 20)
    assert len(fold) == 20
    assert fold["n"].sum() == len(series.mag)


def test_has_enough_data(config):
    assert validate.has_enough_data(200, 4, 1.0, config["quality"])
    assert not validate.has_enough_data(200, 1, 1.0, config["quality"])


def test_is_clean_fold(config):
    assert validate.is_clean_fold(0.3, 0.05, config["quality"])
    assert not validate.is_clean_fold(0.05, 0.05, config["quality"])


@pytest.mark.parametrize(
    ("adopted", "other", "published", "enough", "expected"),
    [
        (6.0, 3.0, 6.01, True, validate.AGREES),
        (6.0, 3.0, 3.0, True, validate.AGREES_DOUBLE),
        (6.0, 3.0, 12.0, True, validate.AGREES_DOUBLE),
        (6.0, 3.0, 7.0, True, validate.DISAGREES),
        (6.0, 3.0, float("nan"), True, validate.NO_PUBLISHED),
        (6.0, 3.0, 6.0, False, validate.INSUFFICIENT),
    ],
)
def test_classify(adopted, other, published, enough, expected):
    assert validate.classify(adopted, other, published, enough, 0.01) == expected


def test_make_synthetic(series, config):
    rng = np.random.default_rng(0)
    fake = synthetic.make_synthetic(series, 5.0, 0.01, config["recovery"], rng)
    assert np.array_equal(fake.time, series.time)
    assert not np.array_equal(fake.mag, series.mag)


def test_run_recovery(series, config):
    config["recovery"] |= {"periods_hours": [6.0], "noise_mag": [0.01], "trials": 2}
    table = synthetic.run_recovery([series], config)
    assert table["success"].all()
    with pytest.raises(ValueError):
        synthetic.run_recovery([], config)
