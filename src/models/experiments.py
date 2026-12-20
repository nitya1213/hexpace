"""Validation design and modeling experiments.

Temporal design (by pickup date):

    warm-up | ---------- train ---------- | -- validation -- | -- holdout test --
    Jan 1-28 | Jan 29 ........ Apr 30      |      May         |      June
                        [last 14 days = early-stopping slice]

* warm-up rows are excluded from training because their 28-day history is immature;
* the early-stopping slice lets boosted models choose tree counts *without* touching May;
* May is used for model selection, tuning, and conformal calibration;
* June is evaluated exactly once, after every decision has been frozen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_metrics
from src.models import regression as R
from src.utils.logging import get_logger, log_duration

logger = get_logger(__name__)

ES_DAYS = 14


@dataclass
class Splits:
    fit: np.ndarray
    early_stop: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    test_input_valid: np.ndarray

    def summary(self, frame: pd.DataFrame) -> dict:
        def window(idx):
            d = frame.loc[idx, "pickup_datetime"]
            return {"rows": int(len(idx)), "start": str(d.min().date()), "end": str(d.max().date())}

        return {k: window(getattr(self, k)) for k in ["fit", "early_stop", "train", "val", "test", "test_input_valid"]}


def make_splits(frame: pd.DataFrame, config: dict) -> Splits:
    s = config["split"]
    date = frame["pickup_datetime"].dt.normalize()
    clean = frame["is_clean"].to_numpy()
    warm, train_end, val_end = (pd.Timestamp(s[k]) for k in ("warmup_end", "train_end", "validation_end"))
    es_start = train_end - pd.Timedelta(days=ES_DAYS - 1)

    in_train = (date > warm) & (date <= train_end) & clean
    idx = lambda m: np.flatnonzero(np.asarray(m))  # noqa: E731
    return Splits(
        fit=idx(in_train & (date < es_start)),
        early_stop=idx(in_train & (date >= es_start)),
        train=idx(in_train),
        val=idx((date > train_end) & (date <= val_end) & clean),
        test=idx((date > val_end) & clean),
        test_input_valid=idx(date > val_end),
    )


def sample_idx(idx: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    if n is None or len(idx) <= n:
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, size=n, replace=False))


def _y(frame: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    return frame["trip_duration"].to_numpy()[idx].astype(float)


def evaluate(model: R.TrainedModel, frame: pd.DataFrame, idx: np.ndarray) -> dict:
    X = frame.iloc[idx]
    return regression_metrics(_y(frame, idx), model.predict(X))


def lgbm_params(config: dict, **overrides) -> dict:
    return {**config["models"]["lightgbm_base"], **overrides}


def xgb_params(config: dict, **overrides) -> dict:
    return {**config["models"]["xgboost_base"], **overrides}


# --------------------------------------------------------------------------- experiments
def resolution_experiment(build_fn, resolutions: list[int], config: dict, seed: int) -> dict:
    """Compare H3 resolutions for the history features with a fixed LightGBM recipe.

    ``build_fn(res)`` returns (frame, feature_cols, splits).
    """
    n = config["models"]["comparison_train_sample"]
    rows = []
    for res in resolutions:
        with log_duration(logger, f"H3 resolution r{res}"):
            frame, cols, sp = build_fn(res)
            fit = sample_idx(sp.fit, n, seed)
            m = R.fit_lightgbm(
                frame.iloc[fit],
                _y(frame, fit),
                cols,
                lgbm_params(config, learning_rate=0.1),
                seed,
                frame.iloc[sp.early_stop],
                _y(frame, sp.early_stop),
            )
            metrics = evaluate(m, frame, sp.val)
            val = frame.iloc[sp.val]
            pick_col = f"pickup_h3_r{res}"
            rows.append(
                {
                    "resolution": res,
                    "route_resolution": res - config["features"]["h3"]["route_resolution_offset"],
                    "val_rmsle": metrics["rmsle"],
                    "val_mae_s": metrics["mae_s"],
                    "n_pickup_cells": int(frame[pick_col].nunique()),
                    "median_trips_per_cell": float(frame.groupby(pick_col).size().median()),
                    "val_route_history_coverage": float((val["hist_route_log_n"] >= np.log1p(10)).mean()),
                    "val_pickup_history_coverage": float((val["hist_pickup_zone_log_n"] >= np.log1p(30)).mean()),
                }
            )
    table = pd.DataFrame(rows)
    best = table.loc[table["val_rmsle"].idxmin()]
    # Prefer a coarser resolution when it is within 0.001 RMSLE of the best (simpler, denser zones).
    near = table[table["val_rmsle"] <= best["val_rmsle"] + 0.001]
    chosen = int(near["resolution"].min())
    return {
        "table": table,
        "chosen_resolution": chosen,
        "rule": "lowest validation RMSLE; ties within 0.001 resolved toward the coarser grid",
    }


def model_comparison(frame: pd.DataFrame, cols: list[str], sp: Splits, config: dict, seed: int) -> list[dict]:
    """All candidate families on an equal-sized training sample, judged on May."""
    mc = config["models"]
    fit = sample_idx(sp.fit, mc["comparison_train_sample"], seed)
    rf_fit = sample_idx(sp.fit, mc["random_forest_train_sample"], seed)
    Xf, yf = frame.iloc[fit], _y(frame, fit)
    Xes, yes = frame.iloc[sp.early_stop], _y(frame, sp.early_stop)

    runs = [
        ("dummy", lambda: R.fit_dummy(Xf, yf, cols), len(fit)),
        ("linear", lambda: R.fit_linear(Xf, yf, cols), len(fit)),
        (
            "random_forest",
            lambda: R.fit_random_forest(frame.iloc[rf_fit], _y(frame, rf_fit), cols, mc["random_forest"], seed),
            len(rf_fit),
        ),
        (
            "xgboost",
            lambda: R.fit_xgboost(Xf, yf, cols, xgb_params(config, learning_rate=0.1), seed, Xes, yes),
            len(fit),
        ),
        (
            "lightgbm",
            lambda: R.fit_lightgbm(Xf, yf, cols, lgbm_params(config, learning_rate=0.1), seed, Xes, yes),
            len(fit),
        ),
    ]
    results = []
    for key, fn, n_train in runs:
        with log_duration(logger, f"comparison: {key}"):
            model = fn()
        metrics = evaluate(model, frame, sp.val)
        results.append(
            {
                "key": key,
                "model": model.name,
                "stage": "comparison (equal sample, base params)",
                "train_rows": n_train,
                "fit_seconds": model.fit_seconds,
                "best_iteration": model.best_iteration,
                **{f"val_{k}": v for k, v in metrics.items()},
            }
        )
        logger.info("  %-14s val RMSLE=%.4f MAE=%.1fs", key, metrics["rmsle"], metrics["mae_s"])
    return results


def target_transform_experiment(frame, cols, sp: Splits, config, seed) -> list[dict]:
    """Does modelling log1p(duration) beat modelling raw seconds?"""
    fit = sample_idx(sp.fit, config["models"]["comparison_train_sample"], seed)
    out = []
    for how in ("none", "log1p"):
        m = R.fit_lightgbm(
            frame.iloc[fit],
            _y(frame, fit),
            cols,
            lgbm_params(config, learning_rate=0.1),
            seed,
            frame.iloc[sp.early_stop],
            _y(frame, sp.early_stop),
            how=how,
        )
        metrics = evaluate(m, frame, sp.val)
        out.append(
            {
                "target": "raw seconds (L2)" if how == "none" else "log1p(seconds) (L2)",
                **{f"val_{k}": v for k, v in metrics.items()},
            }
        )
    return out


def split_strategy_experiment(frame, cols, sp: Splits, config, seed) -> list[dict]:
    """Random vs temporal split with an identical recipe and training size."""
    n = config["models"]["comparison_train_sample"]
    pool = np.concatenate([sp.train, sp.val])
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(pool)
    cut = int(len(shuffled) * 0.8)
    rand_train, rand_hold = np.sort(shuffled[:cut]), np.sort(shuffled[cut:])
    rand_es = sample_idx(rand_train, min(100_000, int(0.15 * len(rand_train))), seed + 1)
    rand_fit = sample_idx(np.setdiff1d(rand_train, rand_es), n, seed)

    def run(fit, es, hold):
        m = R.fit_lightgbm(
            frame.iloc[fit],
            _y(frame, fit),
            cols,
            lgbm_params(config, learning_rate=0.1),
            seed,
            frame.iloc[es],
            _y(frame, es),
        )
        return m, evaluate(m, frame, hold)

    m_rand, rand_metrics = run(rand_fit, rand_es, rand_hold)
    m_temp, temp_metrics = run(sample_idx(sp.fit, n, seed), sp.early_stop, sp.val)
    return [
        {
            "strategy": "random 80/20 (Jan 29 - May 31 shuffled)",
            "evaluated_on": "random 20% holdout",
            "estimate_rmsle": rand_metrics["rmsle"],
            "estimate_mae_s": rand_metrics["mae_s"],
            "future_june_rmsle": evaluate(m_rand, frame, sp.test)["rmsle"],
        },
        {
            "strategy": "temporal (train <= Apr 30)",
            "evaluated_on": "May (future month)",
            "estimate_rmsle": temp_metrics["rmsle"],
            "estimate_mae_s": temp_metrics["mae_s"],
            "future_june_rmsle": evaluate(m_temp, frame, sp.test)["rmsle"],
        },
    ]


LGBM_SPACE = {
    "num_leaves": [63, 127, 255, 511],
    "min_child_samples": [20, 50, 100, 200],
    "colsample_bytree": [0.5, 0.7, 0.9],
    "subsample": [0.7, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 10.0],
}
XGB_SPACE = {
    "max_depth": [6, 8, 10, 12],
    "min_child_weight": [1, 10, 50],
    "colsample_bytree": [0.5, 0.7, 0.9],
    "subsample": [0.7, 0.8, 1.0],
    "reg_lambda": [1.0, 5.0, 10.0],
}


def random_search(frame, cols, sp: Splits, config, seed, family: str, n_iter: int) -> dict:
    """Random search at learning_rate=0.1 on a sample; candidates scored on May."""
    space = LGBM_SPACE if family == "lightgbm" else XGB_SPACE
    base = lgbm_params(config) if family == "lightgbm" else xgb_params(config)
    fit = sample_idx(sp.fit, config["models"]["tuning"]["train_sample"], seed)
    rng = np.random.default_rng(seed)
    trials = []
    for i in range(n_iter):
        cand = {k: v[rng.integers(len(v))] for k, v in space.items()}
        cand = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in cand.items()}
        params = {**base, **cand, "learning_rate": 0.1}
        fit_fn = R.fit_lightgbm if family == "lightgbm" else R.fit_xgboost
        m = fit_fn(
            frame.iloc[fit], _y(frame, fit), cols, params, seed, frame.iloc[sp.early_stop], _y(frame, sp.early_stop)
        )
        metrics = evaluate(m, frame, sp.val)
        trials.append(
            {
                "trial": i,
                **cand,
                "best_iteration": m.best_iteration,
                "val_rmsle": metrics["rmsle"],
                "val_mae_s": metrics["mae_s"],
            }
        )
        logger.info("  %s trial %d: RMSLE=%.4f %s", family, i, metrics["rmsle"], cand)
    table = pd.DataFrame(trials).sort_values("val_rmsle").reset_index(drop=True)
    best = {k: table.iloc[0][k] for k in space}
    best = {
        k: (int(v) if float(v).is_integer() and k not in ("colsample_bytree", "subsample", "reg_lambda") else float(v))
        for k, v in best.items()
    }
    return {"family": family, "trials": table, "best_params": best}


def rolling_backtest(
    frame, cols, params: dict, family: str, config, seed, n_estimators: int, max_rows: int = 500_000
) -> list[dict]:
    """Rolling-origin time-series CV: train on all months before M, evaluate on month M."""
    warm = pd.Timestamp(config["split"]["warmup_end"])
    val_end = pd.Timestamp(config["split"]["validation_end"])
    date = frame["pickup_datetime"].dt.normalize()
    clean = frame["is_clean"].to_numpy()
    p = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    p["n_estimators"] = n_estimators
    folds = []
    for month_start in pd.date_range("2016-03-01", val_end, freq="MS"):
        month_end = month_start + pd.offsets.MonthEnd(0)
        tr = sample_idx(np.flatnonzero((date > warm) & (date < month_start) & clean), max_rows, seed)
        ev = np.flatnonzero((date >= month_start) & (date <= month_end) & clean)
        fit_fn = R.fit_lightgbm if family == "lightgbm" else R.fit_xgboost
        m = fit_fn(frame.iloc[tr], _y(frame, tr), cols, p, seed)
        metrics = evaluate(m, frame, ev)
        folds.append(
            {
                "eval_month": month_start.strftime("%Y-%m"),
                "train_rows": int(len(tr)),
                "eval_rows": int(len(ev)),
                "rmsle": metrics["rmsle"],
                "mae_s": metrics["mae_s"],
                "medae_s": metrics["medae_s"],
            }
        )
        logger.info("  backtest %s: RMSLE=%.4f", folds[-1]["eval_month"], metrics["rmsle"])
    return folds
