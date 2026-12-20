"""Regression and interval metrics. All inputs are in seconds unless stated."""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1.0, None)
    err = y_pred - y_true
    log_err = np.log1p(y_pred) - np.log1p(y_true)
    ape = np.abs(err) / y_true
    return {
        "n": int(len(y_true)),
        "mae_s": float(np.mean(np.abs(err))),
        "rmse_s": float(np.sqrt(np.mean(err**2))),
        "medae_s": float(np.median(np.abs(err))),
        "rmsle": float(np.sqrt(np.mean(log_err**2))),
        "mape_pct": float(np.mean(ape) * 100),
        "median_ape_pct": float(np.median(ape) * 100),
        "bias_s": float(np.mean(err)),
        # Share of trips whose prediction lands within ±20% of the actual duration.
        "within_20pct": float(np.mean(ape <= 0.20)),
    }


def pinball_loss(y_true, y_q, alpha: float) -> float:
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_q, dtype=float)
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def interval_metrics(y_true, quantile_preds: dict[float, np.ndarray]) -> dict:
    """Empirical coverage and pinball loss per quantile, plus 80% central interval width."""
    y_true = np.asarray(y_true, dtype=float)
    out = {"quantiles": {}}
    for alpha, pred in sorted(quantile_preds.items()):
        out["quantiles"][str(alpha)] = {
            "target_coverage": alpha,
            "empirical_coverage": float(np.mean(y_true <= pred)),
            "pinball_loss_s": pinball_loss(y_true, pred, alpha),
        }
    if 0.1 in quantile_preds and 0.9 in quantile_preds:
        lo, hi = quantile_preds[0.1], quantile_preds[0.9]
        out["central_80"] = {
            "coverage": float(np.mean((y_true >= lo) & (y_true <= hi))),
            "mean_width_s": float(np.mean(hi - lo)),
            "median_width_s": float(np.median(hi - lo)),
        }
    return out


def error_distribution(y_true, y_pred, bins: int = 60) -> dict:
    """Histogram of log-ratio errors (positive = over-prediction)."""
    log_ratio = np.log(np.clip(np.asarray(y_pred, float), 1, None) / np.asarray(y_true, float))
    clipped = np.clip(log_ratio, -2, 2)
    counts, edges = np.histogram(clipped, bins=bins, range=(-2, 2))
    return {
        "edges": edges.tolist(),
        "counts": counts.tolist(),
        "share_over": float(np.mean(log_ratio > 0)),
        "share_under": float(np.mean(log_ratio < 0)),
        "p05": float(np.quantile(log_ratio, 0.05)),
        "p95": float(np.quantile(log_ratio, 0.95)),
    }


def segment_table(df: pd.DataFrame, by: str | list[str], min_n: int = 1) -> pd.DataFrame:
    """Per-segment error and uncertainty table.

    Expects columns ``y``, ``pred`` and optionally ``q10``, ``q50``, ``q80``, ``q90``.
    ``bias_log`` > 0 means systematic over-prediction.
    """
    d = df.assign(
        abs_err=(df["pred"] - df["y"]).abs(),
        ape=(df["pred"] - df["y"]).abs() / df["y"],
        log_err=np.log1p(df["pred"]) - np.log1p(df["y"]),
    )
    agg = dict(
        n=("y", "size"),
        actual_median_s=("y", "median"),
        actual_p90_s=("y", lambda s: s.quantile(0.9)),
        pred_median_s=("pred", "median"),
        mae_s=("abs_err", "mean"),
        median_ape_pct=("ape", lambda s: s.median() * 100),
        bias_log=("log_err", "mean"),
        rmsle=("log_err", lambda s: float(np.sqrt(np.mean(s**2)))),
    )
    if {"q10", "q50", "q90"} <= set(df.columns):
        d["width"] = d["q90"] - d["q10"]
        d["ratio_90_50"] = d["q90"] / d["q50"]
        d["cov90"] = (d["y"] <= d["q90"]).astype(float)
        agg.update(
            q50_median_s=("q50", "median"),
            q90_median_s=("q90", "median"),
            interval_width_s=("width", "mean"),
            uncertainty_ratio=("ratio_90_50", "mean"),
            coverage_90=("cov90", "mean"),
        )
    table = d.groupby(by, observed=True).agg(**agg).reset_index()
    return table[table["n"] >= min_n].reset_index(drop=True)
