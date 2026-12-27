import zipfile

import numpy as np
import pytest

from src import clean, lcdb
from src.alcdef_parser import parse_files, parse_text
from src.dedupe import remove_duplicates
from tests.conftest import FIXTURE


def lcdb_line(number, period, quality):
    line = list(" " * 217)
    for start, text in ((0, f"{number:7d}"), (10, "Fixture"), (145, period)):
        line[start : start + len(text)] = text
    line[187 : 187 + len(quality)] = quality
    return "".join(line)


def summary_text():
    return "GENERATED: Jan 01, 2000\n\n" + lcdb_line(7, "6.0", "3") + "\n"


def test_parse_text():
    table = parse_text(FIXTURE.read_text(), "sample.txt")
    assert len(table) == 5
    assert table.loc[0, "jd"] == 2458437.787825
    assert table.loc[0, "mag_err"] == 0.055
    assert table.loc[0, "observer_code"] == "U82"
    assert table.loc[0, "source_file"] == "sample.txt"
    assert table.loc[0, "session_jd"] == pytest.approx(2458437.91528, abs=1e-4)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("FILTER=C", "NEWKEY=1"),
        ("ENDDATA", ""),
        ("DELIMITER=PIPE", "DELIMITER=COMMA"),
        ("|+18.318|", "|x|"),
    ],
)
def test_parse_text_fails_loudly(old, new):
    with pytest.raises(ValueError):
        parse_text(FIXTURE.read_text().replace(old, new), "bad.txt")


def test_parse_files():
    assert len(parse_files([FIXTURE, FIXTURE])) == 10
    with pytest.raises(ValueError):
        parse_files([])


def test_remove_duplicates(config):
    table = parse_files([FIXTURE, FIXTURE])
    result, removed = remove_duplicates(table, **config["dedupe"])
    assert (len(result), removed) == (5, 5)


def test_to_common_time():
    table = parse_text(FIXTURE.read_text(), "s")
    table["ltc_app"], table["ltc_days"], table["exp_jd"] = "AVERAGE", -0.01, "START"
    shifted = clean.to_common_time(table)
    assert shifted["jd_obs"][0] - table["jd"][0] == pytest.approx(
        0.01 + 120 / 86400, abs=1e-8
    )
    table["exp_jd"] = "LATE"
    with pytest.raises(ValueError):
        clean.to_common_time(table)


def test_clean_points(config):
    table = clean.to_common_time(parse_text(FIXTURE.read_text(), "s"))
    table.loc[0, "mag"] = 25.0
    table.loc[1, "mag_err"] = 2.0
    table.loc[2, "mag"] = np.nan
    cleaning = config["cleaning"] | {"min_points_per_session": 2}
    result, removed = clean.clean_points(table, cleaning)
    assert len(result) == 2
    assert removed == {
        "invalid_value": 1,
        "large_error": 1,
        "sigma_clipped": 1,
        "short_session": 0,
    }


def test_parse_summary():
    table, release = lcdb.parse_summary(summary_text())
    assert release == "Jan 01, 2000"
    assert table.loc[0, "period_hours"] == 6.0
    assert table.loc[0, "quality"] == "3"
    with pytest.raises(ValueError):
        lcdb.parse_summary("nothing")


def test_load_summary(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("s.txt", summary_text())
    assert lcdb.load_summary(path, "s.txt")[0].loc[0, "number"] == 7
