import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import requests
from matplotlib.backends.backend_agg import FigureCanvasAgg

from src import monitor, report, run_all, select_targets, settings
from tests import fakes
from tests.conftest import FIXTURE


def lcdb_table():
    return pd.DataFrame(
        {
            "number": [7, 8],
            "name": ["Fixture", "Binary"],
            "period_flag": ["", ""],
            "period_hours": [6.0, 6.0],
            "quality": ["3", "3"],
            "notes": ["", ""],
            "binary": ["", "B"],
        }
    )


def test_candidate_pool(config):
    pool = select_targets.candidate_pool(lcdb_table(), config["selection"])
    assert pool["number"].tolist() == [7]


def test_apparitions():
    days = pd.Series([500.0, 1.0, 2.0]).to_numpy()
    assert select_targets.apparitions(days, 90).tolist() == [1, 0, 0]


def test_is_eligible(config):
    selection = config["selection"]
    assert select_targets.is_eligible(fakes.listing(6), selection, 90)
    assert not select_targets.is_eligible(fakes.listing(2), selection, 90)


def test_selection_rule(config):
    assert "seed" in select_targets.selection_rule(config, "x")


def test_select_targets(config, tmp_path, monkeypatch):
    monkeypatch.setattr(select_targets, "fetch_listing", lambda *a: fakes.listing())
    monkeypatch.setattr(select_targets, "download_object", lambda *a: [])
    config["selection"]["n_targets"] = 1
    log = tmp_path / "log.csv"
    table, skipped = select_targets.select_targets(
        lcdb_table(), "x", config, tmp_path, log
    )
    assert skipped.empty
    assert table["number"].tolist() == [7]
    config["selection"]["n_targets"] = 2
    with pytest.raises(RuntimeError):
        select_targets.select_targets(lcdb_table(), "x", config, tmp_path, log)


@pytest.mark.parametrize("status", [500, 503])
def test_select_targets_download_error(config, tmp_path, monkeypatch, status):
    table = lcdb_table().assign(number=[7, 9], binary=["", ""])

    def listing(session, number, *args):
        return dataclasses.replace(fakes.listing(), number=number)

    def download(session, found, *args):
        if found.number == 7:
            response = requests.Response()
            response.status_code = status
            raise requests.HTTPError("failed", response=response)

    monkeypatch.setattr(select_targets, "fetch_listing", listing)
    monkeypatch.setattr(select_targets, "download_object", download)
    config["selection"]["n_targets"] = 1
    args = (table, "x", config, tmp_path, tmp_path / "log.csv")
    if status != 500:
        # Only HTTP 500 is skipped; seed order may reach 9 first.
        config["selection"]["n_targets"] = 2
        with pytest.raises(requests.HTTPError):
            select_targets.select_targets(*args)
        return
    config["selection"]["n_targets"] = 2
    config["selection"]["max_candidates"] = 2
    with pytest.raises(RuntimeError):
        select_targets.select_targets(*args)
    config["selection"]["n_targets"] = 1
    targets, skipped = select_targets.select_targets(*args)
    assert targets["number"].tolist() == [9]
    assert set(skipped["number"]) <= {7}


def test_sortable_table():
    text = report.sortable_table(pd.DataFrame({"a<": [1]}))
    assert "a&lt;" in text and "<script>" in text


def test_figures(validation_table, folded_table, tmp_path):
    assert report.agreement_summary(validation_table)["asteroids"].sum() == 1
    assert len(report.fold_figure(folded_table, validation_table, "src").data) == 2
    assert len(report.comparison_figure(validation_table, "src").data) == 4
    report.save_fold_grid(folded_table, validation_table, "src", tmp_path / "f.png")
    recovery = pd.DataFrame(
        {"period_hours": [6.0], "noise_mag": [0.1], "success": [True]}
    )
    report.save_recovery_plot(recovery, "src", tmp_path / "r.png")
    assert (tmp_path / "f.png").stat().st_size > 0
    assert (tmp_path / "r.png").stat().st_size > 0


def test_period_diff(validation_table):
    assert report.period_diff(validation_table, validation_table).startswith("No ")
    changed = validation_table.assign(period_hours=7.0)
    assert "7" in report.period_diff(validation_table, changed)


def test_merge_results(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"number": [1, 2], "v": [1, 2]}).to_csv(path, index=False)
    merged = run_all.merge_results(path, pd.DataFrame({"number": [2], "v": [9]}), [2])
    assert merged["v"].tolist() == [1, 9]


def test_raw_files_uses_local_copy(tmp_path, config):
    folder = tmp_path / "alcdef" / "7" / "abc"
    folder.mkdir(parents=True)
    (folder / "a.txt").write_text("x")
    assert run_all.raw_files(7, config, tmp_path) == [folder / "a.txt"]


def test_analyse_object(config, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path)
    rows, stats, fold, templates = run_all.analyse_object(
        18736, "1998 NU", [FIXTURE], 6.0, config
    )
    assert rows[0]["class"] == "insufficient data"
    assert stats["points_used"] == 5
    assert fold.empty and not templates


def test_run_and_main(config, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path / "p")
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path / "res")
    monkeypatch.setattr(settings, "MANIFEST", tmp_path / "m.json")
    monkeypatch.setattr(settings, "TARGETS_CSV", tmp_path / "t.csv")
    (tmp_path / "t.csv").write_text("number,name,selection_rule\n18736,1998 NU,x\n")
    summary = lcdb_table().assign(number=[18736, 8])
    monkeypatch.setattr(run_all.lcdb, "download_lcdb", lambda *a: None)
    monkeypatch.setattr(run_all.lcdb, "load_summary", lambda *a: (summary, "x"))
    copy = tmp_path / "a.txt"
    copy.write_text(FIXTURE.read_text())
    monkeypatch.setattr(run_all, "raw_files", lambda *a: [copy])
    monkeypatch.setattr(run_all, "run_recovery", lambda *a: pytest.fail("skipped"))
    monkeypatch.setattr(run_all.report, "save_fold_grid", lambda *a: None)
    monkeypatch.setattr("sys.argv", ["run_all", "--skip-recovery"])
    run_all.main()
    assert json.loads((tmp_path / "m.json").read_text())["18736"]
    assert (tmp_path / "res" / "validation.csv").exists()


def test_monitor(config, tmp_path, monkeypatch):
    assert monitor.has_changed("abcd", None)
    assert not monitor.has_changed("abcd", {"listing": "ab"})
    monkeypatch.setattr(monitor, "fetch_listing", lambda *a: fakes.listing())
    monkeypatch.setattr(monitor, "download_object", lambda *a: [])
    log = tmp_path / "log.csv"
    assert monitor.check_targets([7], {}, config, tmp_path, log) == [7]
    monkeypatch.setattr(settings, "TARGETS_CSV", tmp_path / "t.csv")
    monkeypatch.setattr(settings, "MANIFEST", tmp_path / "m.json")
    (tmp_path / "t.csv").write_text("number\n7\n")
    (tmp_path / "m.json").write_text("{}")
    out = tmp_path / "changed.txt"
    monkeypatch.setattr("sys.argv", ["monitor", "--output", str(out)])
    monitor.main()
    assert out.read_text() == "7"


def test_load_results_and_periods_table(tmp_path):
    row = {
        "number": 1,
        "name": "Fixture",
        "filter": "C",
        "magband": "V",
        "primary": True,
        "n_points": 5,
        "n_nights": 1,
        "clean_fold": None,
        "class": "insufficient data",
    }
    for column in (
        "period_hours",
        "uncertainty_hours",
        "peak_period_hours",
        "double_period_hours",
        "lcdb_period_hours",
        "amplitude_mag",
    ):
        row[column] = float("nan")
    for name in ("periods", "validation", "folded", "cleaning", "recovery"):
        pd.DataFrame([row]).to_csv(tmp_path / f"{name}.csv", index=False)
    (tmp_path / "run_info.json").write_text("{}")
    data = report.load_results(tmp_path)
    assert report.periods_table(data["periods"]).loc[0, "Period (h)"] == ""


def test_report_main(validation_table, tmp_path, monkeypatch, capsys):
    path = tmp_path / "v.csv"
    validation_table.to_csv(path, index=False)
    monkeypatch.setattr("sys.argv", ["report", str(path), str(path)])
    report.main()
    assert "No period" in capsys.readouterr().out


def test_fold_model_line_breaks_at_gaps(validation_table, folded_table):
    full = report.fold_figure(folded_table, validation_table, "src").data[1]
    assert not np.isnan(np.asarray(full.y, float)).any()
    gapped = folded_table.drop(index=[4, 5])
    line = report.fold_figure(gapped, validation_table, "src").data[1]
    assert np.isnan(np.asarray(line.y, float)).sum() == 1


def test_source_line_and_grid_legend_outside_panels(validation_table, folded_table):
    info = {"run_date": "2000-01-01", "lcdb_release": "x"}
    assert "2000-01-01" in report.source_line(info)
    figure = report.fold_grid(folded_table, validation_table, "src")
    FigureCanvasAgg(figure).draw()
    legend = figure.legends[0].get_window_extent()
    assert legend.y1 <= figure._suptitle.get_window_extent().y0
    assert all(
        legend.y0 >= axes.get_window_extent().y1
        for axes in figure.axes
        if axes.get_visible()
    )
