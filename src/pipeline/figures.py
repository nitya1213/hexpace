"""Static, documentation-grade figures (Matplotlib + GeoPandas) in the product's dark theme."""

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
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return str(path)


def model_comparison(rows: list[dict], out: Path) -> str:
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
