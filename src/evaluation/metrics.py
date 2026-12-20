"""!
@file src/evaluation/metrics.py
@brief Regression and interval metrics.

All inputs are in seconds unless stated.

@author nitya
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict:
    """!
    @brief Point-prediction error metrics in seconds and log space.

    Predictions are clipped to at least 1 second before scoring.

    @param y_true Observed durations in seconds (must be positive for the percentage metrics).
    @param y_pred Predicted durations in seconds.
    @return Dict with `n`, `mae_s`, `rmse_s`, `medae_s`, `rmsle`, `mape_pct`, `median_ape_pct`,
            `bias_s` (mean of prediction minus actual) and `within_20pct` (share with absolute
            percentage error `<= 20%`).
    @throws ValueError If the arrays cannot be broadcast together.
    """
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
    """!
    @brief Mean pinball (quantile) loss of a quantile prediction.
    @param y_true Observed values.
    @param y_q Predicted `alpha` quantile.
    @param alpha Quantile level in `(0, 1)`.
    @return Mean of `max(alpha * d, (alpha - 1) * d)` with `d = y_true - y_q`.
    @throws ValueError If the arrays cannot be broadcast together.
    """
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_q, dtype=float)
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def interval_metrics(y_true, quantile_preds: dict[float, np.ndarray]) -> dict:
    """!
    @brief Empirical coverage and pinball loss per quantile, plus the 80% central interval.
    @param y_true Observed durations in seconds.
    @param quantile_preds Quantile level -> predicted quantile in seconds.
    @return Dict with `quantiles` (keyed by `str(alpha)`: `target_coverage`, `empirical_coverage`,
            `pinball_loss_s`) and, when levels 0.1 and 0.9 are present, `central_80` with
            `coverage`, `mean_width_s` and `median_width_s`.
    @throws ValueError If the arrays cannot be broadcast together.
    """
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
    """!
    @brief Histogram of log-ratio errors `log(pred / actual)` (positive = over-prediction).

    Predictions are clipped to at least 1 second. The histogram covers `[-2, 2]` with values
    outside clipped into the end bins; shares and percentiles use the unclipped ratios.

    @param y_true Observed durations in seconds.
    @param y_pred Predicted durations in seconds.
    @param bins Number of histogram bins.
    @return Dict with `edges`, `counts`, `share_over`, `share_under`, `p05` and `p95`.
    @throws ValueError If the arrays cannot be broadcast together or are empty.
    """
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
    """!
    @brief Per-segment error and uncertainty table.

    Expects columns `y` and `pred`. When `q10`, `q50` and `q90` are all present, quantile
    columns (`q50_median_s`, `q90_median_s`, `interval_width_s`, `uncertainty_ratio` = mean of
    `q90 / q50`, `coverage_90`) are added. `bias_log` > 0 means systematic over-prediction.

    @param df Prediction frame (one row per trip).
    @param by Column or columns to group by (unobserved categories are dropped).
    @param min_n Minimum number of trips for a segment to be kept.
    @return One row per segment with `n`, `actual_median_s`, `actual_p90_s`, `pred_median_s`,
            `mae_s`, `median_ape_pct`, `bias_log`, `rmsle` and optional quantile columns.
    @throws KeyError If `y`, `pred` or a grouping column is missing.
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
