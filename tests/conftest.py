import copy
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.periodogram import Series
from src.settings import load_config

FIXTURE = Path(__file__).parent / "fixtures" / "sample.txt"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def config():
    result = copy.deepcopy(load_config())
    result["download"]["request_delay_seconds"] = 0
    result["periodogram"]["bootstrap_samples"] = 10
    result["periodogram"]["peak_period_hours_min"] = 2.0
    result["periodogram"]["peak_period_hours_max"] = 24.0
    return result


@pytest.fixture
def series():
    """Synthetic double-peaked curve, P = 6 h, unequal session spacing."""
    rng = np.random.default_rng(1)
    starts = np.array([0.0, 1.13, 2.91, 5.27, 8.62, 9.04])
    time = np.concatenate([s + np.linspace(0, 0.22, 60) for s in starts])
    session = np.repeat(np.arange(len(starts)), 60)
    mag = 0.2 * np.cos(2 * 2 * np.pi * time * 4) + 0.03 * np.cos(
        2 * np.pi * time * 4 + 1
    )
    mag += rng.normal(0, 0.3, len(starts))[session] + rng.normal(0, 0.01, len(time))
    return Series(time, mag, np.full(len(time), 0.01), session)


@pytest.fixture
def validation_table():
    return pd.DataFrame(
        {
            "number": [1],
            "name": ["Fixture"],
            "filter": ["C"],
            "period_hours": [6.0],
            "lcdb_period_hours": [6.0],
            "class": ["agrees"],
        }
    )


@pytest.fixture
def folded_table():
    phase = np.linspace(0.05, 0.95, 10)
    return pd.DataFrame(
        {
            "number": 1,
            "phase": phase,
            "mag": np.sin(2 * np.pi * phase),
            "mag_std": 0.01,
            "n": 5,
            "model": np.sin(2 * np.pi * phase),
        }
    )
