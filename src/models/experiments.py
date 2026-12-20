"""!
@file src/models/experiments.py
@brief Validation design and modeling experiments.

Temporal design (by pickup date):

    warm-up | ---------- train ---------- | -- validation -- | -- holdout test --
    Jan 1-28 | Jan 29 ........ Apr 30      |      May         |      June
                        [last 14 days = early-stopping slice]

- warm-up rows are excluded from training because their 28-day history is immature;
- the early-stopping slice lets boosted models choose tree counts *without* touching May;
- May is used for model selection, tuning, and conformal calibration;
- June is evaluated exactly once, after every decision has been frozen.

@author nitya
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
    """!
    @brief Positional row indices (into the modeling frame) of every temporal split.
    @par Fields
    - `fit`: clean training rows before the early-stopping slice.
    - `early_stop`: clean training rows in the last `ES_DAYS` days up to `train_end`.
    - `train`: all clean training rows (`fit` + `early_stop`), after the warm-up.
    - `val`: clean validation rows (after `train_end`, up to `validation_end`; May).
    - `test`: clean holdout rows after `validation_end` (June).
    - `test_input_valid`: every holdout row after `validation_end`, clean or not.
    """

    fit: np.ndarray
    early_stop: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    test_input_valid: np.ndarray

    def summary(self, frame: pd.DataFrame) -> dict:
        """!
        @brief Describe the size and date range of every split.
        @param frame Modeling frame the indices refer to (needs `pickup_datetime`).
        @return Dict keyed by split name with `rows`, `start` and `end` (ISO dates; `NaT` for an empty split).
        @throws KeyError If `pickup_datetime` is missing or an index is not a label of `frame`.
        """

        def window(idx):
            """!
            @brief Row count and first/last pickup date of one split.
            @param idx Index labels of the split rows (looked up with `frame.loc`).
            @return Dict with `rows`, `start` and `end`.
            @throws KeyError If an index is not a label of `frame`.
            """
            d = frame.loc[idx, "pickup_datetime"]
            return {"rows": int(len(idx)), "start": str(d.min().date()), "end": str(d.max().date())}

        return {k: window(getattr(self, k)) for k in ["fit", "early_stop", "train", "val", "test", "test_input_valid"]}


def make_splits(frame: pd.DataFrame, config: dict) -> Splits:
    """!
    @brief Build the temporal splits from the `split` section of the configuration.

    Dates are compared on the normalized pickup day. Training covers
    `(warmup_end, train_end]`, its last `ES_DAYS` days form the early-stopping slice, validation
    is `(train_end, validation_end]` and the test set is everything after `validation_end`.
    Only rows with `is_clean` are used, except in `test_input_valid`.

    @param frame Modeling frame with `pickup_datetime` and `is_clean`.
    @param config Configuration dict with `split.warmup_end`, `split.train_end` and `split.validation_end`.
    @return `Splits` with positional indices into `frame`.
    @throws KeyError If a required column or configuration key is missing.
    """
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
    """!
    @brief Draw a sorted random subsample of indices without replacement.
    @param idx Candidate indices.
    @param n Sample size, or `None` to keep everything.
    @param seed Seed for `numpy.random.default_rng`.
    @return `idx` unchanged when `n` is `None` or not smaller than `len(idx)`, otherwise `n`
            sorted indices.
    @throws None.
    """
    if n is None or len(idx) <= n:
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, size=n, replace=False))


def _y(frame: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    """!
    @brief Target durations (seconds, float) of the given rows.
    @param frame Modeling frame with `trip_duration`.
    @param idx Positional row indices.
    @return Float array of trip durations.
    @throws KeyError If `trip_duration` is missing.
    """
    return frame["trip_duration"].to_numpy()[idx].astype(float)


def evaluate(model: R.TrainedModel, frame: pd.DataFrame, idx: np.ndarray) -> dict:
    """!
    @brief Score a model on a subset of rows with `regression_metrics`.
    @param model Fitted model.
    @param frame Modeling frame.
    @param idx Positional row indices to evaluate on.
    @return Metrics dict (`rmsle`, `mae_s`, `medae_s`, ...).
    @throws FloatingPointError If the model produces non-finite predictions.
    @throws KeyError If feature columns or `trip_duration` are missing.
    """
    X = frame.iloc[idx]
    return regression_metrics(_y(frame, idx), model.predict(X))


def lgbm_params(config: dict, **overrides) -> dict:
    """!
    @brief Base LightGBM parameters from `models.lightgbm_base`, with overrides applied.
    @param config Configuration dict.
    @param overrides Parameters that replace or extend the base values.
    @return New parameter dict.
    @throws KeyError If `models.lightgbm_base` is missing.
    """
    return {**config["models"]["lightgbm_base"], **overrides}


def xgb_params(config: dict, **overrides) -> dict:
    """!
    @brief Base XGBoost parameters from `models.xgboost_base`, with overrides applied.
    @param config Configuration dict.
    @param overrides Parameters that replace or extend the base values.
    @return New parameter dict.
    @throws KeyError If `models.xgboost_base` is missing.
    """
    return {**config["models"]["xgboost_base"], **overrides}


# --------------------------------------------------------------------------- experiments
def resolution_experiment(build_fn, resolutions: list[int], config: dict, seed: int) -> dict:
    """!
    @brief Compare H3 resolutions for the history features with a fixed LightGBM recipe.

    For each resolution a LightGBM model (learning rate 0.1, early stopping) is trained on a
    sample of the `fit` rows and scored on May, together with zone density and history-coverage
    statistics. The coarsest resolution within 0.001 RMSLE of the best is chosen.

    @param build_fn Callable; `build_fn(res)` returns `(frame, feature_cols, splits)`.
    @param resolutions H3 resolutions to try.
    @param config Configuration dict (`models.comparison_train_sample`,
                  `features.h3.route_resolution_offset`, LightGBM base params).
    @param seed Random seed for sampling and models.
    @return Dict with `table` (one row per resolution), `chosen_resolution` and the `rule` text.
    @throws KeyError If configuration keys or expected columns are missing.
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
    """!
    @brief Train all candidate families on an equal-sized training sample and judge them on May.

    Families: mean baseline, linear regression, random forest (on its own, usually smaller,
    sample), XGBoost and LightGBM (both with learning rate 0.1 and early stopping).

    @param frame Modeling frame.
    @param cols Feature columns.
    @param sp Temporal splits.
    @param config Configuration dict (`models.comparison_train_sample`,
                  `models.random_forest_train_sample`, `models.random_forest`, base params).
    @param seed Random seed for sampling and models.
    @return One dict per family with `key`, `model`, `stage`, `train_rows`, `fit_seconds`,
            `best_iteration` and every validation metric prefixed with `val_`.
    @throws KeyError If configuration keys or columns are missing.
    """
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
    """!
    @brief Test whether modelling `log1p(duration)` beats modelling raw seconds.

    The same LightGBM recipe (L2 loss, learning rate 0.1, early stopping) is trained on both
    target scales and scored on May in seconds.

    @param frame Modeling frame.
    @param cols Feature columns.
    @param sp Temporal splits.
    @param config Configuration dict.
    @param seed Random seed for sampling and models.
    @return Two dicts (raw, then log1p) with `target` and `val_`-prefixed metrics.
    @throws KeyError If configuration keys or columns are missing.
    """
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
    """!
    @brief Compare a random split with the temporal split using an identical recipe and training size.

    The random strategy shuffles train + validation rows 80/20 (with an early-stopping slice taken
    from the 80%); the temporal strategy trains before May and evaluates on May. Both models are
    also scored on June to show which in-sample estimate predicts future error better.

    @param frame Modeling frame.
    @param cols Feature columns.
    @param sp Temporal splits.
    @param config Configuration dict.
    @param seed Random seed for shuffling, sampling and models.
    @return Two dicts with `strategy`, `evaluated_on`, `estimate_rmsle`, `estimate_mae_s` and
            `future_june_rmsle`.
    @throws KeyError If configuration keys or columns are missing.
    """
    n = config["models"]["comparison_train_sample"]
    pool = np.concatenate([sp.train, sp.val])
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(pool)
    cut = int(len(shuffled) * 0.8)
    rand_train, rand_hold = np.sort(shuffled[:cut]), np.sort(shuffled[cut:])
    rand_es = sample_idx(rand_train, min(100_000, int(0.15 * len(rand_train))), seed + 1)
    rand_fit = sample_idx(np.setdiff1d(rand_train, rand_es), n, seed)

    def run(fit, es, hold):
        """!
        @brief Fit the shared LightGBM recipe and score it on a holdout.
        @param fit Training row indices.
        @param es Early-stopping row indices.
        @param hold Evaluation row indices.
        @return Tuple `(model, metrics)`.
        @throws KeyError If columns are missing.
        """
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
    """!
    @brief Random hyper-parameter search at `learning_rate=0.1` on a sample; candidates scored on May.

    Each trial draws one value per parameter from `LGBM_SPACE` or `XGB_SPACE`, trains with early
    stopping on the `fit` sample and records the validation RMSLE and MAE.

    @param frame Modeling frame.
    @param cols Feature columns.
    @param sp Temporal splits.
    @param config Configuration dict (`models.tuning.train_sample` and base params).
    @param seed Random seed for sampling, candidate draws and models.
    @param family `lightgbm`; any other value searches XGBoost.
    @param n_iter Number of trials.
    @return Dict with `family`, `trials` (sorted by `val_rmsle`) and `best_params` of the best trial
            (integers for integer-valued parameters, floats for fractions and `reg_lambda`).
    @throws KeyError If configuration keys or columns are missing.
    """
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
    """!
    @brief Rolling-origin time-series CV: train on all months before M, evaluate on month M.

    Evaluation months run from March 2016 up to `validation_end`. Each fold trains on clean rows
    after the warm-up and before the month (sampled to `max_rows`) with a fixed tree count and no
    early stopping.

    @param frame Modeling frame.
    @param cols Feature columns.
    @param params Model hyper-parameters (`early_stopping_rounds` is dropped).
    @param family `lightgbm`; any other value uses XGBoost.
    @param config Configuration dict (`split.warmup_end`, `split.validation_end`).
    @param seed Random seed for sampling and models.
    @param n_estimators Number of trees for every fold.
    @param max_rows Maximum training rows per fold.
    @return One dict per fold with `eval_month`, `train_rows`, `eval_rows`, `rmsle`, `mae_s` and `medae_s`.
    @throws KeyError If configuration keys or columns are missing.
    """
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
