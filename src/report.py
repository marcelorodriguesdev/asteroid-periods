"""Figures and tables built from the files in ``results/``."""

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.figure import Figure

from src import chart_style
from src import validate_lcdb as validate

MODEL_COLOR = "#c1272d"
PERIOD_TICKS = (2, 3, 5, 10, 20, 30, 50)
CLASS_STYLES = {
    validate.AGREES: ("#1f5fa8", "circle"),
    validate.AGREES_DOUBLE: ("#d9822b", "square"),
    validate.DISAGREES: ("#c1272d", "diamond"),
    validate.INSUFFICIENT: ("#7a7a7a", "triangle-up"),
    validate.NO_PUBLISHED: ("#5b8c2a", "x"),
}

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


def source_line(info: dict) -> str:
    """Name the data sources and dates shown under every chart.

    Parameters
    ----------
    info : dict
        Content of ``results/run_info.json``.

    Returns
    -------
    str
        One line of text.
    """
    return (
        f"Data: ALCDEF (retrieved {info['run_date']}); "
        f"LCDB release {info['lcdb_release']}"
    )


def _wrapped(source: str) -> str:
    """Break the source line so that it fits on a phone screen."""
    return source.replace("; ", ";<br>")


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


def fold_figure(
    folded: pd.DataFrame, validation: pd.DataFrame, source: str
) -> go.Figure:
    """Interactive phase-folded light curve with an asteroid selector.

    Parameters
    ----------
    folded : pandas.DataFrame
        Content of ``results/folded.csv``; phase in cycles, magnitudes.
    validation : pandas.DataFrame
        Content of ``results/validation.csv``; periods in hours.
    source : str
        Data source and date.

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
        label = f"({number}) {row['name']}: {row['period_hours']:.3f} h"
        figure.add_trace(
            go.Scatter(
                x=part["phase"],
                y=part["mag"],
                error_y={"array": part["mag_std"], "thickness": 0.8},
                mode="markers",
                name="Data",
                marker={"color": chart_style.INK, "size": 5},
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
                name="Model",
                line={"color": MODEL_COLOR},
                visible=index == 0,
            )
        )
        shown = [i // 2 == index for i in range(2 * len(numbers))]
        buttons.append(
            {"label": label, "method": "update", "args": [{"visible": shown}]}
        )
    chart_style.style_plotly(figure, 600, _wrapped(source))
    # Two source lines hang below the axis title instead of covering it.
    figure.update_annotations(yanchor="top", yshift=-68)
    figure.update_layout(
        title={"text": "Magnitude vs Rotation Phase", "y": 0.92},
        updatemenus=[
            {
                "buttons": buttons,
                "x": 0,
                "xanchor": "left",
                "y": 1.12,
                "yanchor": "bottom",
            }
        ],
        xaxis_title="Rotation phase [cycles]",
        yaxis_title="Relative magnitude [mag]",
        yaxis_autorange="reversed",
        margin={"t": 170, "b": 110},
    )
    return figure


def comparison_figure(validation: pd.DataFrame, source: str) -> go.Figure:
    """Measured against published periods, with 1:1, 2:1 and 1:2 lines.

    Parameters
    ----------
    validation : pandas.DataFrame
        Content of ``results/validation.csv``; periods in hours.
    source : str
        Data source and date.

    Returns
    -------
    plotly.graph_objects.Figure
        Log-log scatter plot.
    """
    data = validation.dropna(subset=["period_hours", "lcdb_period_hours"])
    figure = go.Figure()
    for name, (color, symbol) in CLASS_STYLES.items():
        part = data[data["class"] == name]
        if part.empty:
            continue
        named = name != validate.AGREES
        figure.add_trace(
            go.Scatter(
                x=part["lcdb_period_hours"],
                y=part["period_hours"],
                mode="markers+text" if named else "markers",
                name=f"{name.capitalize()} ({len(part)})",
                text=part["name"],
                textposition="middle right",
                marker={
                    "color": color,
                    "symbol": symbol,
                    "size": 11,
                    "line": {"color": "white", "width": 1},
                },
                hovertemplate="%{text}<br>LCDB %{x:.4f} h<br>here %{y:.4f} h",
            )
        )
    values = data[["period_hours", "lcdb_period_hours"]].to_numpy()
    low, high = (values.min(), values.max()) if len(values) else (3.0, 30.0)
    limits = np.array([low / 1.3, high * 1.3])
    lines = (
        (1.0, "solid", "Equal periods", True),
        (2.0, "dot", "Factor of two", True),
        (0.5, "dot", "Factor of two", False),
    )
    for factor, dash, name, listed in lines:
        figure.add_trace(
            go.Scatter(
                x=limits,
                y=factor * limits,
                mode="lines",
                name=name,
                showlegend=listed,
                line={"dash": dash, "width": 1, "color": "gray"},
                hoverinfo="skip",
            )
        )
    chart_style.style_plotly(figure, 700, _wrapped(source))
    # Two source lines hang below the axis title instead of covering it.
    figure.update_annotations(yanchor="top", yshift=-68)
    for axis in ("x", "y"):
        chart_style.set_plotly_log_axis(figure, axis, PERIOD_TICKS)
    figure.update_layout(
        title={"text": "Measured vs Published Period", "y": 0.93},
        legend={"title": {"text": "Agreement with the LCDB", "side": "top"}},
        xaxis_title="LCDB period [hours]",
        yaxis_title="Period, this work [hours]",
        margin={"t": 230, "b": 110},
    )
    return figure


def fold_grid(folded: pd.DataFrame, validation: pd.DataFrame, source: str) -> Figure:
    """Build the main figure: one binned fold per asteroid.

    Parameters
    ----------
    folded : pandas.DataFrame
        Binned folds (phase in cycles, magnitudes).
    validation : pandas.DataFrame
        Validation table (periods in hours).
    source : str
        Data source and date.

    Returns
    -------
    matplotlib.figure.Figure
        Grid with the legend above the panels.
    """
    numbers = list(folded["number"].unique())
    columns = 3
    rows = max(1, int(np.ceil(len(numbers) / columns)))
    height = 2.6 * rows + 1.2
    figure, panels = chart_style.new_static_grid(rows, columns, 12, height)
    info = validation.set_index("number")
    for axes in panels[len(numbers) :]:
        axes.set_visible(False)
    for axes, number in zip(panels, numbers, strict=False):
        part = folded[folded["number"] == number]
        row = info.loc[number]
        axes.plot(
            part["phase"],
            part["mag"],
            "o",
            color=chart_style.INK,
            markersize=2.5,
            label="Binned data",
        )
        axes.plot(*_model_line(part), color=MODEL_COLOR, label="Fourier model")
        axes.invert_yaxis()
        axes.set_title(
            f"({number}) {row['name']}  {row['period_hours']:.3f} h\n{row['class']}",
            fontsize=chart_style.TICK_SIZE,
        )
    figure.suptitle(
        "Magnitude vs Rotation Phase",
        fontsize=chart_style.TITLE_SIZE,
        color=chart_style.INK,
    )
    figure.supylabel("Relative magnitude [mag]", fontsize=chart_style.LABEL_SIZE)
    figure.supxlabel("Rotation phase [cycles]", fontsize=chart_style.LABEL_SIZE)
    if numbers:
        figure.legend(
            *panels[0].get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.5, 1 - 0.4 / height),
            ncols=2,
            frameon=False,
            fontsize=chart_style.TICK_SIZE,
        )
    figure.text(
        0.99,
        0.002,
        source,
        ha="right",
        va="bottom",
        style="italic",
        fontsize=chart_style.NOTE_SIZE,
        color=chart_style.INK,
    )
    # Keep two bands free: title and legend above, source line below.
    top = 1 - 0.75 / height
    figure.get_layout_engine().set(rect=(0, 0.012, 1, top - 0.012))
    return figure


def save_fold_grid(
    folded: pd.DataFrame, validation: pd.DataFrame, source: str, path: Path
) -> None:
    """Save the figure of :func:`fold_grid` as PNG.

    Parameters
    ----------
    folded, validation : pandas.DataFrame
        Result tables.
    source : str
        Data source and date.
    path : Path
        PNG output.
    """
    fold_grid(folded, validation, source).savefig(path)


def save_recovery_plot(recovery: pd.DataFrame, source: str, path: Path) -> None:
    """Save the recovery rate as a function of period and noise.

    Parameters
    ----------
    recovery : pandas.DataFrame
        Trial table with ``period_hours``, ``noise_mag`` and ``success``.
    source : str
        Data source and date.
    path : Path
        PNG output.
    """
    rate = recovery.pivot_table(
        index="noise_mag", columns="period_hours", values="success", aggfunc="mean"
    )
    figure, axes = chart_style.new_static_figure(8, 5)
    image = axes.imshow(
        rate.to_numpy(float),
        vmin=0,
        vmax=1,
        origin="lower",
        cmap="Blues",
        aspect="auto",
    )
    axes.set_xticks(range(len(rate.columns)), [f"{v:g}" for v in rate.columns])
    axes.set_yticks(range(len(rate.index)), [f"{v:g}" for v in rate.index])
    axes.tick_params(which="both", length=0)
    for (i, j), value in np.ndenumerate(rate.to_numpy(float)):
        axes.text(
            j,
            i,
            f"{value:.0%}",
            ha="center",
            va="center",
            color="white" if value > 0.6 else chart_style.INK,
        )
    figure.colorbar(image, label="Recovery rate [fraction]")
    chart_style.label_static(
        axes,
        "Recovery Rate by Injected Period and Noise",
        "Injected period [hours]",
        "Noise [mag]",
    )
    chart_style.add_static_source(
        figure, "Synthetic signals on real observation times. " + source
    )
    figure.savefig(path)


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
