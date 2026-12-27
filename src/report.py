"""Figures and tables built from the files in ``results/``."""

import argparse
import html
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

_SORT_SCRIPT = """<script>
document.querySelectorAll("table.sortable th").forEach(function (th) {
  th.style.cursor = "pointer";
  th.addEventListener("click", function () {
    var body = th.closest("table").tBodies[0], i = th.cellIndex;
    var up = th.dataset.up !== "1";
    th.dataset.up = up ? "1" : "0";
    Array.from(body.rows).sort(function (a, b) {
      var x = a.cells[i].textContent, y = b.cells[i].textContent;
      var c = x.localeCompare(y, undefined, {numeric: true});
      return up ? c : -c;
    }).forEach(function (row) { body.appendChild(row); });
  });
});
</script>"""


def load_results(results_dir: Path) -> dict:
    """Read every result file that the site and notebook display.

    Parameters
    ----------
    results_dir : Path
        The ``results/`` directory.

    Returns
    -------
    dict
        Data frames ``periods``, ``validation``, ``folded``, ``cleaning``,
        ``recovery`` and the ``info`` dictionary. Periods are in hours.
    """
    names = ["periods", "validation", "folded", "cleaning", "recovery"]
    data = {name: pd.read_csv(results_dir / f"{name}.csv") for name in names}
    data["info"] = json.loads((results_dir / "run_info.json").read_text())
    return data


def periods_table(periods: pd.DataFrame) -> pd.DataFrame:
    """Format the period table for display.

    Parameters
    ----------
    periods : pandas.DataFrame
        Content of ``results/periods.csv``; periods in hours.

    Returns
    -------
    pandas.DataFrame
        Readable columns, values as strings or integers.
    """

    def fmt(column: str, digits: int) -> pd.Series:
        return periods[column].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")

    return pd.DataFrame(
        {
            "Number": periods["number"],
            "Name": periods["name"],
            "Filter": periods["filter"] + "/" + periods["magband"],
            "Primary": periods["primary"].map({True: "yes", False: ""}),
            "Points": periods["n_points"],
            "Nights": periods["n_nights"],
            "Period (h)": fmt("period_hours", 4),
            "± (h)": fmt("uncertainty_hours", 4),
            "Peak P (h)": fmt("peak_period_hours", 4),
            "2 × peak (h)": fmt("double_period_hours", 4),
            "LCDB (h)": fmt("lcdb_period_hours", 4),
            "Amplitude (mag)": fmt("amplitude_mag", 2),
            "Clean fold": periods["clean_fold"].map({True: "yes", False: "no"}),
            "Class": periods["class"],
        }
    )


def sortable_table(table: pd.DataFrame) -> str:
    """Render a table whose columns sort on click.

    Parameters
    ----------
    table : pandas.DataFrame
        Values already formatted as they should appear.

    Returns
    -------
    str
        HTML fragment with its sorting script.
    """
    head = "".join(f"<th>{html.escape(str(c))} ↕</th>" for c in table.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
        for row in table.fillna("").itertuples(index=False)
    )
    return (
        '<table class="table table-striped table-sm sortable">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>{_SORT_SCRIPT}"
    )


def agreement_summary(validation: pd.DataFrame) -> pd.DataFrame:
    """Count asteroids per agreement class.

    Parameters
    ----------
    validation : pandas.DataFrame
        Content of ``results/validation.csv``.

    Returns
    -------
    pandas.DataFrame
        Columns ``class`` and ``asteroids``.
    """
    counts = validation["class"].value_counts()
    return counts.rename_axis("class").reset_index(name="asteroids")


def _model_line(part: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Phase and model arrays with NaN wherever phase bins are missing."""
    phase = part["phase"].to_numpy(float)
    model = part["model"].to_numpy(float)
    steps = np.diff(phase)
    if len(steps) == 0:
        return phase, model
    # Neighbouring bin centres are one bin width apart, the smallest step.
    gaps = np.flatnonzero(steps > 1.5 * steps.min()) + 1
    return (
        np.insert(phase, gaps, (phase[gaps - 1] + phase[gaps]) / 2),
        np.insert(model, gaps, np.nan),
    )


def fold_figure(folded: pd.DataFrame, validation: pd.DataFrame) -> go.Figure:
    """Interactive phase-folded light curve with an asteroid selector.

    Parameters
    ----------
    folded : pandas.DataFrame
        Content of ``results/folded.csv``; phase in cycles, magnitudes.
    validation : pandas.DataFrame
        Content of ``results/validation.csv``; periods in hours.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with zoom and hover.
    """
    figure = go.Figure()
    buttons = []
    numbers = list(folded["number"].unique())
    info = validation.set_index("number")
    for index, number in enumerate(numbers):
        part = folded[folded["number"] == number]
        row = info.loc[number]
        label = (
            f"({number}) {row['name']}: P = {row['period_hours']:.4f} h "
            f"[{row['filter']}], {row['class']}"
        )
        figure.add_trace(
            go.Scatter(
                x=part["phase"],
                y=part["mag"],
                error_y={"array": part["mag_std"], "thickness": 0.8},
                mode="markers",
                name="binned data",
                customdata=part["n"],
                hovertemplate="phase %{x:.3f}<br>%{y:.3f} mag<br>n=%{customdata}",
                visible=index == 0,
            )
        )
        line_phase, line_model = _model_line(part)
        figure.add_trace(
            go.Scatter(
                x=line_phase,
                y=line_model,
                mode="lines",
                name="Fourier model",
                visible=index == 0,
            )
        )
        shown = [i // 2 == index for i in range(2 * len(numbers))]
        buttons.append(
            {
                "label": label,
                "method": "update",
                "args": [{"visible": shown}],
            }
        )
    figure.update_layout(
        title=None if buttons else "No light curves",
        updatemenus=[{"buttons": buttons, "x": 0, "y": 1.2, "xanchor": "left"}],
        xaxis_title="Rotation phase (cycles)",
        yaxis_title="Magnitude, session offsets removed",
        yaxis_autorange="reversed",
        margin={"t": 90},
    )
    return figure


def comparison_figure(validation: pd.DataFrame) -> go.Figure:
    """Measured against published periods, with 1:1, 2:1 and 1:2 lines.

    Parameters
    ----------
    validation : pandas.DataFrame
        Content of ``results/validation.csv``; periods in hours.

    Returns
    -------
    plotly.graph_objects.Figure
        Log-log scatter plot.
    """
    data = validation.dropna(subset=["period_hours", "lcdb_period_hours"])
    figure = go.Figure()
    for name, part in data.groupby("class"):
        figure.add_trace(
            go.Scatter(
                x=part["lcdb_period_hours"],
                y=part["period_hours"],
                mode="markers",
                name=name,
                text=part["name"],
                hovertemplate="%{text}<br>LCDB %{x:.4f} h<br>here %{y:.4f} h",
            )
        )
    limits = np.array([1.0, 60.0])
    for factor, dash in ((1, "solid"), (2, "dot"), (0.5, "dot")):
        figure.add_trace(
            go.Scatter(
                x=limits,
                y=factor * limits,
                mode="lines",
                name=f"{factor}:1",
                line={"dash": dash, "width": 1, "color": "gray"},
            )
        )
    figure.update_layout(
        xaxis={"title": "LCDB period (h)", "type": "log"},
        yaxis={"title": "This work (h)", "type": "log"},
    )
    return figure


def save_fold_grid(folded: pd.DataFrame, validation: pd.DataFrame, path: Path) -> None:
    """Save the main figure: one binned fold per asteroid.

    Parameters
    ----------
    folded : pandas.DataFrame
        Binned folds (phase in cycles, magnitudes).
    validation : pandas.DataFrame
        Validation table (periods in hours).
    path : Path
        PNG output.
    """
    numbers = list(folded["number"].unique())
    columns = 3
    rows = max(1, int(np.ceil(len(numbers) / columns)))
    figure, axes = plt.subplots(rows, columns, figsize=(12, 2.6 * rows), squeeze=False)
    info = validation.set_index("number")
    for axis in axes.flat:
        axis.set_visible(False)
    for axis, number in zip(axes.flat, numbers, strict=False):
        part = folded[folded["number"] == number]
        row = info.loc[number]
        axis.set_visible(True)
        axis.plot(part["phase"], part["mag"], ".", color="black", markersize=3)
        axis.plot(*_model_line(part), color="tab:red", linewidth=1)
        axis.invert_yaxis()
        axis.set_title(
            f"({number}) {row['name']}  {row['period_hours']:.3f} h\n{row['class']}",
            fontsize=9,
        )
        axis.set_xlabel("phase (cycles)", fontsize=8)
        axis.set_ylabel("mag", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def save_recovery_plot(recovery: pd.DataFrame, path: Path) -> None:
    """Save the recovery rate as a function of period and noise.

    Parameters
    ----------
    recovery : pandas.DataFrame
        Trial table with ``period_hours``, ``noise_mag`` and ``success``.
    path : Path
        PNG output.
    """
    rate = recovery.pivot_table(
        index="noise_mag", columns="period_hours", values="success", aggfunc="mean"
    )
    figure, axis = plt.subplots(figsize=(7, 4))
    image = axis.imshow(rate.to_numpy(float), vmin=0, vmax=1, origin="lower")
    axis.set_xticks(range(len(rate.columns)), [f"{v:g}" for v in rate.columns])
    axis.set_yticks(range(len(rate.index)), [f"{v:g}" for v in rate.index])
    axis.set_xlabel("Injected period (h)")
    axis.set_ylabel("Noise (mag)")
    for (i, j), value in np.ndenumerate(rate.to_numpy(float)):
        axis.text(
            j,
            i,
            f"{value:.0%}",
            ha="center",
            va="center",
            color="black" if value > 0.6 else "white",
        )
    figure.colorbar(image, label="Recovery rate")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def period_diff(old: pd.DataFrame, new: pd.DataFrame) -> str:
    """Describe changed periods as a Markdown table for a pull request.

    Parameters
    ----------
    old, new : pandas.DataFrame
        Versions of ``results/validation.csv``; periods in hours.

    Returns
    -------
    str
        Markdown; a short sentence when nothing changed.
    """
    columns = ["number", "period_hours", "class"]
    both = old[columns].merge(
        new[columns], on="number", how="outer", suffixes=("_old", "_new")
    )
    same_period = np.isclose(
        both["period_hours_old"], both["period_hours_new"], equal_nan=True
    )
    changed = both[~(same_period & (both["class_old"] == both["class_new"]))]
    if changed.empty:
        return "No period or class changed."
    return changed.to_markdown(index=False)


def main() -> None:
    """Print the period differences between two validation files."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    sys.stdout.write(period_diff(pd.read_csv(args.old), pd.read_csv(args.new)) + "\n")


if __name__ == "__main__":
    main()
