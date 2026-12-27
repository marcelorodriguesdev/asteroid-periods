"""Rerun the analysis: ``python -m src.run_all``."""

import argparse
import hashlib
import json
import logging
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src import clean, lcdb, periodogram, report, settings
from src import validate_lcdb as validate
from src.alcdef_parser import parse_files
from src.alcdef_web import download_object, fetch_listing
from src.dedupe import remove_duplicates
from src.select_targets import select_targets
from src.synthetic import run_recovery

logger = logging.getLogger(__name__)

PACKAGES = ["astropy", "numpy", "pandas", "scipy", "matplotlib", "plotly"]


def raw_files(number: int, config: dict[str, Any], raw_dir: Path) -> list[Path]:
    """Return the newest local ALCDEF files of an asteroid, downloading if none.

    Parameters
    ----------
    number : int
        Asteroid number.
    config : dict
        Full configuration.
    raw_dir : Path
        Root of the raw data directory.

    Returns
    -------
    list of Path
        Files of one listing version.
    """
    root = raw_dir / "alcdef" / str(number)
    versions = sorted(root.glob("*/"), key=lambda p: p.stat().st_mtime)
    if versions:
        return sorted(versions[-1].glob("*.txt"))
    session = requests.Session()
    listing = fetch_listing(session, number, config, settings.ACCESS_LOG)
    if listing is None:
        raise RuntimeError(f"ALCDEF no longer lists asteroid {number}")
    return download_object(session, listing, raw_dir, config, settings.ACCESS_LOG)


def analyse_object(
    number: int,
    name: str,
    paths: list[Path],
    published: float,
    config: dict[str, Any],
) -> tuple[list[dict], dict, pd.DataFrame, list]:
    """Run parsing to classification for one asteroid.

    Parameters
    ----------
    number : int
        Asteroid number.
    name : str
        Asteroid name.
    paths : list of Path
        ALCDEF files.
    published : float
        LCDB period in hours, NaN when absent.
    config : dict
        Full configuration.

    Returns
    -------
    tuple
        Period rows (one per filter), cleaning statistics, binned fold of the
        primary series and the series used as recovery templates.
    """
    points = parse_files(paths)
    if set(points["object_number"]) != {number}:
        raise ValueError(f"Files of {number} contain other objects")
    stats = {"number": number, "points_parsed": len(points)}
    dedupe = config["dedupe"]
    points, stats["duplicates"] = remove_duplicates(
        points, dedupe["key"], dedupe["jd_decimals"]
    )
    points, removed = clean.clean_points(
        clean.to_common_time(points), config["cleaning"]
    )
    stats |= removed | {"points_used": len(points)}
    processed = settings.PROCESSED_DIR / f"points_{number}.csv"
    processed.parent.mkdir(parents=True, exist_ok=True)
    points.to_csv(processed, index=False)

    quality = config["quality"]
    series_map = periodogram.build_series(points, config["apparition_gap_days"])
    ordered = sorted(series_map.items(), key=lambda item: -len(item[1].mag))
    rows, templates = [], []
    fold = pd.DataFrame(columns=["number", "phase", "mag", "mag_std", "n", "model"])
    for index, ((filt, band), series) in enumerate(ordered):
        nights = len(np.unique(np.floor(series.time)))
        row = {
            "number": number,
            "name": name,
            "filter": filt,
            "magband": band,
            "primary": index == 0,
            "n_points": len(series.mag),
            "n_sessions": int(series.session.max()) + 1,
            "n_nights": nights,
            "first_jd": round(float(series.time.min()), 5),
            "last_jd": round(float(series.time.max()), 5),
            "method": periodogram.METHOD,
            "lcdb_period_hours": published,
        }
        searchable = (
            len(series.mag) >= quality["min_points"] and nights >= quality["min_nights"]
        )
        if not searchable:
            if index == 0:
                rows.append(row | {"class": validate.INSUFFICIENT})
            continue
        found = periodogram.find_period(series, config)
        enough = validate.has_enough_data(
            len(series.mag), nights, found.phase_coverage, quality
        )
        values = asdict(found)
        other = (
            values["peak_period"]
            if np.isclose(found.adopted_period, found.double_period)
            else values["double_period"]
        )
        row |= {
            "period_hours": found.adopted_period,
            "uncertainty_hours": found.uncertainty,
            "peak_period_hours": found.peak_period,
            "double_period_hours": found.double_period,
            "peak_power": found.peak_power,
            "maxima_at_peak": found.maxima_at_peak,
            "delta_bic_double": found.delta_bic_double,
            "amplitude_mag": found.amplitude,
            "rms_mag": found.rms,
            "phase_coverage": found.phase_coverage,
            "clean_fold": validate.is_clean_fold(found.amplitude, found.rms, quality),
            "class": validate.classify(
                found.adopted_period,
                other,
                published,
                enough,
                config["validation"]["period_rtol"],
            ),
        }
        rows.append(row)
        templates.append(series)
        if index == 0:
            fold = periodogram.fold_binned(
                series,
                found.adopted_period,
                config["periodogram"]["fourier_order"],
                config["figures"]["fold_bins"],
            )
            fold.insert(0, "number", number)
    return rows, stats, fold, templates


def merge_results(path: Path, new: pd.DataFrame, numbers: list[int]) -> pd.DataFrame:
    """Replace the rows of the reprocessed asteroids in an existing CSV.

    Parameters
    ----------
    path : Path
        Existing result file, possibly absent.
    new : pandas.DataFrame
        Fresh rows with a ``number`` column.
    numbers : list of int
        Asteroids that were reprocessed.

    Returns
    -------
    pandas.DataFrame
        Combined table ordered by number.
    """
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["number"].isin(numbers)], new], ignore_index=True)
    return new.sort_values("number", kind="stable").reset_index(drop=True)


def run(only: list[int] | None = None, skip_recovery: bool = False) -> None:
    """Execute the pipeline and write ``results/``.

    Parameters
    ----------
    only : list of int, optional
        Reprocess just these asteroid numbers and keep the other rows.
    skip_recovery : bool
        Do not repeat the synthetic recovery test.
    """
    config = settings.load_config()
    np.random.seed(config["seed"])
    archive = lcdb.download_lcdb(settings.RAW_DIR, config, settings.ACCESS_LOG)
    summary, release = lcdb.load_summary(
        archive, config["sources"]["lcdb_summary_member"]
    )
    if settings.TARGETS_CSV.exists():
        targets = pd.read_csv(settings.TARGETS_CSV)
    else:
        targets, skipped = select_targets(
            summary, release, config, settings.RAW_DIR, settings.ACCESS_LOG
        )
        targets.to_csv(settings.TARGETS_CSV, index=False)
        skipped.to_csv(settings.SKIPPED_CSV, index=False)
    if only is not None:
        unknown = set(only) - set(targets["number"])
        if unknown:
            raise ValueError(f"Not in targets.csv: {sorted(unknown)}")
        targets = targets[targets["number"].isin(only)]
    published = summary.set_index("number")["period_hours"]

    rows, stats, folds, templates = [], [], [], []
    manifest = (
        json.loads(settings.MANIFEST.read_text()) if settings.MANIFEST.exists() else {}
    )
    for target in targets.itertuples():
        logger.info("Analysing %d %s", target.number, target.name)
        paths = raw_files(target.number, config, settings.RAW_DIR)
        value = float(published.get(target.number, np.nan))
        object_rows, object_stats, fold, series = analyse_object(
            target.number, target.name, paths, value, config
        )
        rows += object_rows
        stats.append(object_stats)
        folds.append(fold)
        templates += series[:1]
        manifest[str(target.number)] = {
            "listing": paths[0].parent.name,
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
            },
        }

    numbers = targets["number"].tolist()
    out = settings.RESULTS_DIR
    (out / "figures").mkdir(parents=True, exist_ok=True)
    periods = merge_results(out / "periods.csv", pd.DataFrame(rows), numbers)
    validation = periods[periods["primary"]]
    stats_table = merge_results(out / "cleaning.csv", pd.DataFrame(stats), numbers)
    folded = merge_results(out / "folded.csv", pd.concat(folds), numbers)
    periods.to_csv(out / "periods.csv", index=False, float_format="%.6f")
    validation.to_csv(out / "validation.csv", index=False, float_format="%.6f")
    stats_table.to_csv(out / "cleaning.csv", index=False)
    folded.to_csv(out / "folded.csv", index=False, float_format="%.5f")
    info = {
        "run_date": datetime.now(UTC).date().isoformat(),
        "seed": config["seed"],
        "time_system": clean.TIME_SYSTEM,
        "period_method": periodogram.METHOD,
        "lcdb_release": release,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
    }
    source = report.source_line(info)
    report.save_fold_grid(folded, validation, source, out / "figures" / "folded.png")
    if not skip_recovery and only is None:
        trials = run_recovery(templates, config)
        trials.to_csv(out / "recovery.csv", index=False, float_format="%.6f")
        report.save_recovery_plot(trials, source, out / "recovery.png")

    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    settings.MANIFEST.parent.mkdir(exist_ok=True)
    settings.MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main() -> None:
    """Parse command-line arguments and run the pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, nargs="+", help="asteroid numbers")
    parser.add_argument("--skip-recovery", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.only, args.skip_recovery)


if __name__ == "__main__":
    main()
