"""!
@file src/pipeline/figures.py
@brief Static, documentation-grade figures (Matplotlib + GeoPandas) in the product's dark theme.

Matplotlib is switched to the non-interactive `Agg` backend at import time so figures can be
rendered headless. Each public function draws one PNG, saves it and returns its path.

@author nitya
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BG, GRID, TEXT, MUTED = "#0b1220", "#1c2740", "#e6edf7", "#8a97b0"
CYAN, AMBER, ROSE, VIOLET = "#2dd4bf", "#fbbf24", "#fb7185", "#a78bfa"
CLUSTER_COLORS = [
    "#2dd4bf",
    "#60a5fa",
    "#fbbf24",
    "#f472b6",
    "#a78bfa",
    "#34d399",
    "#fb923c",
    "#e879f9",
    "#22d3ee",
    "#facc15",
]


def _style(fig, axes):
    """!
    @brief Apply the dark theme (background, tick, spine, grid and label colours) to a figure.
    @param fig Matplotlib figure whose background is recoloured.
    @param axes A single axes object or an array of axes to style.
    @return None.
    @throws None.
    """
    fig.patch.set_facecolor(BG)
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(BG)
        ax.tick_params(colors=MUTED, labelsize=9)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.grid(color=GRID, linewidth=0.6, alpha=0.8)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)


def _save(fig, path: Path) -> str:
    """!
    @brief Save a figure as a 160 dpi image with a tight bounding box, then close it.
    @param fig Matplotlib figure to write.
    @param path Output file path (the extension selects the format, PNG in this project).
    @return The output path as a string.
    @throws OSError If the file cannot be written.
    """
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return str(path)


def model_comparison(rows: list[dict], out: Path) -> str:
    """!
    @brief Horizontal bar chart of validation RMSLE for every model and stage of the comparison.

    Bars are labelled `model · first word of stage`, annotated with their RMSLE and listed in
    input order; rows whose stage starts with `final` are highlighted in cyan.
    @param rows Comparison rows with at least the keys `model`, `stage` and `val_rmsle`.
    @param out Output PNG path.
    @return The saved figure path as a string.
    @throws KeyError If a required key is missing from the rows.
    """
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [CYAN if s.startswith("final") else "#3b4a6b" for s in df["stage"]]
    ax.barh(df["model"] + "  ·  " + df["stage"].str.split(" ").str[0], df["val_rmsle"], color=colors)
    for i, v in enumerate(df["val_rmsle"]):
        ax.text(v + 0.003, i, f"{v:.4f}", va="center", color=TEXT, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Validation RMSLE (May 2016) — lower is better")
    ax.set_title("Model progression")
    _style(fig, ax)
    return _save(fig, out)


def reliability_by_hour(by_hour: pd.DataFrame, out: Path) -> str:
    """!
    @brief Line chart of predicted P50, predicted P90 and observed median trip time by pickup hour.

    The band between the median P50 and median P90 is shaded; all values are shown in minutes
    for the June 2016 holdout.
    @param by_hour Hourly segment report with `pickup_hour`, `q50_median_s`, `q90_median_s` and
           `actual_median_s` (seconds).
    @param out Output PNG path.
    @return The saved figure path as a string.
    @throws KeyError If a required column is missing.
    """
    fig, ax = plt.subplots(figsize=(9, 4.2))
    h = by_hour["pickup_hour"]
    ax.fill_between(
        h,
        by_hour["q50_median_s"] / 60,
        by_hour["q90_median_s"] / 60,
        color=CYAN,
        alpha=0.18,
        label="P50 → P90 (median trip)",
    )
    ax.plot(h, by_hour["q50_median_s"] / 60, color=CYAN, lw=2, label="Predicted P50")
    ax.plot(h, by_hour["q90_median_s"] / 60, color=AMBER, lw=1.6, ls="--", label="Predicted P90")
    ax.plot(h, by_hour["actual_median_s"] / 60, color=TEXT, lw=1.2, marker="o", ms=3, label="Observed median")
    ax.set_xlabel("Pickup hour")
    ax.set_ylabel("Minutes")
    ax.set_title("Travel-time reliability by hour — June 2016 holdout")
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    _style(fig, ax)
    return _save(fig, out)


def cluster_map(zones: gpd.GeoDataFrame, taxi_zones: gpd.GeoDataFrame | None, names: dict, out: Path) -> str:
    """!
    @brief Map of H3 zones coloured by their K-Means mobility cluster.

    Taxi-zone boundaries (if available) are drawn underneath, unclustered zones (`cluster` < 0)
    are drawn in a neutral colour, and the view is cropped to central NYC.
    @param zones Zone polygons with a `cluster` column (-1 for unclustered).
    @param taxi_zones NYC TLC taxi-zone polygons for the background outline, or `None` to omit them.
    @param names Mapping of cluster id to display name, used for the legend.
    @param out Output PNG path.
    @return The saved figure path as a string.
    @throws None.
    """
    fig, ax = plt.subplots(figsize=(8, 8.5))
    if taxi_zones is not None:
        taxi_zones.to_crs("EPSG:4326").boundary.plot(ax=ax, color="#24324d", linewidth=0.4)
    other = zones[zones["cluster"] < 0]
    if len(other):
        other.plot(ax=ax, color="#1e293b", edgecolor="none")
    for c, name in sorted(names.items()):
        zones[zones["cluster"] == c].plot(
            ax=ax, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)], edgecolor=BG, linewidth=0.2, label=name
        )
    ax.set_xlim(-74.05, -73.75)
    ax.set_ylim(40.60, 40.88)
    ax.set_title("Discovered mobility regimes (K-Means on zone behaviour)")
    ax.legend(loc="upper left", facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    _style(fig, ax)
    ax.grid(False)
    return _save(fig, out)


def residuals(test_pred: pd.DataFrame, out: Path) -> str:
    """!
    @brief Two-panel error figure: log-ratio error histogram and calibration of point predictions.

    The left panel histograms `log(pred / y)` clipped to [-2, 2]; the right panel plots the
    median actual against the median predicted duration within up to 20 prediction quantile
    bins (ventiles), with the identity line for reference.
    @param test_pred Holdout prediction frame with `pred` and `y` columns (seconds).
    @param out Output PNG path.
    @return The saved figure path as a string.
    @throws KeyError If `pred` or `y` is missing.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    log_ratio = np.log(test_pred["pred"] / test_pred["y"])
    axes[0].hist(np.clip(log_ratio, -2, 2), bins=80, color=CYAN, alpha=0.85)
    axes[0].axvline(0, color=AMBER, lw=1)
    axes[0].set_xlabel("log(predicted / actual)  (positive = over-prediction)")
    axes[0].set_title("Error distribution")
    bins = pd.qcut(test_pred["pred"], 20, duplicates="drop")
    g = test_pred.groupby(bins, observed=True).agg(pred=("pred", "median"), actual=("y", "median"))
    axes[1].plot(g["pred"] / 60, g["actual"] / 60, marker="o", color=CYAN, label="Observed median")
    lim = [0, float(max(g["pred"].max(), g["actual"].max()) / 60) * 1.05]
    axes[1].plot(lim, lim, color=MUTED, ls="--", lw=1, label="Perfect calibration")
    axes[1].set_xlabel("Predicted duration (min, ventile median)")
    axes[1].set_ylabel("Actual duration (min)")
    axes[1].set_title("Calibration of point predictions")
    axes[1].legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    _style(fig, axes)
    return _save(fig, out)
