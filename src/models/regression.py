"""!
@file src/models/regression.py
@brief Regression model factories with a uniform fit/predict interface.

All models predict trip duration in seconds through `TrainedModel`, regardless of
whether they were trained on the raw or the log-transformed target.

@author nitya
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TrainedModel:
    """!
    @brief A fitted estimator plus the metadata needed to predict seconds and to refit it.
    @par Fields
    - `name`: display name (e.g. `LightGBM`, `XGBoost`).
    - `estimator`: fitted scikit-learn compatible estimator.
    - `feature_cols`: feature columns, in the order the estimator was trained on.
    - `target_transform`: `log1p` (trained on `log1p(seconds)`) or anything else for the raw target.
    - `params`: hyper-parameters used for fitting (without `early_stopping_rounds`).
    - `best_iteration`: number of trees selected by early stopping, else `n_estimators` (boosted models only).
    - `fit_seconds`: wall-clock fitting time.
    - `objective`: LightGBM objective (`regression` or `quantile`).
    - `alpha`: quantile level when `objective` is `quantile`, else `None`.
    """

    name: str
    estimator: Any
    feature_cols: list[str]
    target_transform: str = "log1p"
    params: dict = field(default_factory=dict)
    best_iteration: int | None = None
    fit_seconds: float = 0.0
    objective: str = "regression"
    alpha: float | None = None

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        """!
        @brief Prediction on the model's own target scale (log space for `log1p` models).
        @param X Feature frame containing `feature_cols`.
        @return Raw predictions as a 1-D array.
        @throws FloatingPointError If any prediction is NaN or infinite.
        @throws KeyError If feature columns are missing from `X`.
        """
        # Apple Accelerate BLAS raises spurious FP warnings inside float32 matmul.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            pred = self.estimator.predict(_matrix(X, self.feature_cols))
        if not np.all(np.isfinite(pred)):
            raise FloatingPointError(f"{self.name} produced non-finite predictions")
        return pred

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """!
        @brief Predict trip duration in seconds.

        `log1p` models are back-transformed with `expm1`; raw-target models are clipped to at
        least 1 second.

        @param X Feature frame containing `feature_cols`.
        @return Predicted durations in seconds.
        @throws FloatingPointError If any raw prediction is non-finite.
        @throws KeyError If feature columns are missing from `X`.
        """
        raw = self.predict_raw(X)
        if self.target_transform == "log1p":
            return np.expm1(raw)
        return np.clip(raw, 1.0, None)


def _matrix(X: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """!
    @brief Select columns and convert them to a `float32` matrix.
    @param X Feature frame.
    @param cols Columns to select, in order.
    @return `float32` NumPy array of shape `(len(X), len(cols))`.
    @throws KeyError If a column is missing; `ValueError` if a column cannot be cast to float.
    """
    return X[cols].to_numpy(dtype=np.float32)


def transform_target(y_seconds: np.ndarray, how: str) -> np.ndarray:
    """!
    @brief Map durations in seconds to the training target scale.
    @param y_seconds Durations in seconds.
    @param how `log1p` for `log1p(y)`; any other value keeps the raw seconds as floats.
    @return Transformed target array.
    @throws None.
    """
    return np.log1p(y_seconds) if how == "log1p" else np.asarray(y_seconds, dtype=float)


def _timed_fit(model_name: str, estimator, X, y, cols, how, params, fit_kwargs=None) -> TrainedModel:
    """!
    @brief Fit an estimator on the transformed target and wrap it in a timed `TrainedModel`.
    @param model_name Display name stored on the result.
    @param estimator Unfitted estimator with a `fit(X, y, **kwargs)` method.
    @param X Training feature frame.
    @param y Training durations in seconds.
    @param cols Feature columns to use.
    @param how Target transform (`log1p` or raw).
    @param params Hyper-parameters recorded on the result.
    @param fit_kwargs Extra keyword arguments for `estimator.fit` (eval sets, callbacks, ...).
    @return `TrainedModel` with `fit_seconds` set to the wall-clock fitting time.
    @throws KeyError If feature columns are missing; estimator fitting errors propagate.
    """
    start = time.perf_counter()
    estimator.fit(_matrix(X, cols), transform_target(y, how), **(fit_kwargs or {}))
    return TrainedModel(model_name, estimator, cols, how, params, fit_seconds=time.perf_counter() - start)


def fit_dummy(X, y, cols, how="log1p") -> TrainedModel:
    """!
    @brief Fit the mean-predicting baseline (`DummyRegressor`).
    @param X Training feature frame.
    @param y Training durations in seconds.
    @param cols Feature columns (unused by the estimator but recorded).
    @param how Target transform (`log1p` or raw).
    @return Fitted `TrainedModel` named `DummyRegressor (mean)`.
    @throws KeyError If feature columns are missing from `X`.
    """
    return _timed_fit("DummyRegressor (mean)", DummyRegressor(strategy="mean"), X, y, cols, how, {})


def fit_linear(X, y, cols, how="log1p") -> TrainedModel:
    """!
    @brief Fit ordinary least squares on standardized features.
    @param X Training feature frame.
    @param y Training durations in seconds.
    @param cols Feature columns.
    @param how Target transform (`log1p` or raw).
    @return Fitted `TrainedModel` named `Linear Regression` (a `StandardScaler` + `LinearRegression` pipeline).
    @throws KeyError If feature columns are missing; scikit-learn fitting errors propagate.
    """
    est = make_pipeline(StandardScaler(), LinearRegression())
    return _timed_fit("Linear Regression", est, X, y, cols, how, {})


def fit_random_forest(X, y, cols, params: dict, seed: int, how="log1p") -> TrainedModel:
    """!
    @brief Fit a random forest using all CPU cores.
    @param X Training feature frame.
    @param y Training durations in seconds.
    @param cols Feature columns.
    @param params Keyword arguments for `RandomForestRegressor`.
    @param seed Random state.
    @param how Target transform (`log1p` or raw).
    @return Fitted `TrainedModel` named `Random Forest`.
    @throws KeyError If feature columns are missing; scikit-learn fitting errors propagate.
    """
    est = RandomForestRegressor(**params, n_jobs=-1, random_state=seed)
    return _timed_fit("Random Forest", est, X, y, cols, how, params)


def fit_lightgbm(
    X,
    y,
    cols,
    params: dict,
    seed: int,
    X_es=None,
    y_es=None,
    how="log1p",
    objective: str = "regression",
    alpha: float | None = None,
    name: str = "LightGBM",
) -> TrainedModel:
    """!
    @brief Fit a LightGBM regressor, optionally with early stopping and the quantile objective.

    `early_stopping_rounds` is removed from `params`; early stopping is used only when both an
    early-stopping set and that value are given. `best_iteration` is the early-stopped tree count
    when available, otherwise `params["n_estimators"]`.

    @param X Training feature frame.
    @param y Training durations in seconds.
    @param cols Feature columns.
    @param params LightGBM hyper-parameters (may contain `early_stopping_rounds`; not modified).
    @param seed Random state.
    @param X_es Early-stopping feature frame, or `None`.
    @param y_es Early-stopping durations in seconds, or `None`.
    @param how Target transform (`log1p` or raw).
    @param objective LightGBM objective, `regression` or `quantile`.
    @param alpha Quantile level, passed to LightGBM only when `objective` is `quantile`.
    @param name Display name of the model.
    @return Fitted `TrainedModel` with `objective`, `alpha` and `best_iteration` set.
    @throws KeyError If feature columns are missing; LightGBM fitting errors propagate.
    """
    params = dict(params)
    es_rounds = params.pop("early_stopping_rounds", None)
    extra = {"alpha": alpha} if objective == "quantile" else {}
    est = lgb.LGBMRegressor(objective=objective, random_state=seed, n_jobs=-1, verbose=-1, **extra, **params)
    fit_kwargs, callbacks = {}, []
    if X_es is not None and es_rounds:
        fit_kwargs["eval_X"] = (_matrix(X_es, cols),)
        fit_kwargs["eval_y"] = (transform_target(y_es, how),)
        callbacks.append(lgb.early_stopping(es_rounds, verbose=False))
    fit_kwargs["callbacks"] = callbacks
    model = _timed_fit(name, est, X, y, cols, how, params, fit_kwargs)
    model.objective, model.alpha = objective, alpha
    model.best_iteration = int(est.best_iteration_) if callbacks and est.best_iteration_ else params.get("n_estimators")
    return model


def fit_xgboost(X, y, cols, params: dict, seed: int, X_es=None, y_es=None, how="log1p") -> TrainedModel:
    """!
    @brief Fit an XGBoost regressor (`hist` tree method), optionally with early stopping.

    `early_stopping_rounds` is removed from `params` and used only when an early-stopping set is
    given. `best_iteration` is XGBoost's zero-based best iteration plus one (a tree count) when
    early stopping is used, otherwise `params["n_estimators"]`.

    @param X Training feature frame.
    @param y Training durations in seconds.
    @param cols Feature columns.
    @param params XGBoost hyper-parameters (may contain `early_stopping_rounds`; not modified).
    @param seed Random state.
    @param X_es Early-stopping feature frame, or `None`.
    @param y_es Early-stopping durations in seconds, or `None`.
    @param how Target transform (`log1p` or raw).
    @return Fitted `TrainedModel` named `XGBoost` with `best_iteration` set.
    @throws KeyError If feature columns are missing; XGBoost fitting errors propagate.
    """
    params = dict(params)
    es_rounds = params.pop("early_stopping_rounds", None)
    use_es = X_es is not None and es_rounds
    est = xgb.XGBRegressor(
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
        early_stopping_rounds=es_rounds if use_es else None,
        **params,
    )
    fit_kwargs = {"verbose": False}
    if use_es:
        fit_kwargs["eval_set"] = [(_matrix(X_es, cols), transform_target(y_es, how))]
    model = _timed_fit("XGBoost", est, X, y, cols, how, params, fit_kwargs)
    model.best_iteration = int(est.best_iteration) + 1 if use_es else params.get("n_estimators")
    return model


def refit_with_iterations(model: TrainedModel, X, y, seed: int) -> TrainedModel:
    """!
    @brief Refit a boosted model on more data using the early-stopped number of trees.

    The new model keeps the original name, features, target transform and (for LightGBM)
    objective and quantile level; `n_estimators` is set to `model.best_iteration` and no early
    stopping is used.

    @param model Previously fitted LightGBM or XGBoost `TrainedModel` with `best_iteration` set.
    @param X Training feature frame (typically fit + validation rows).
    @param y Training durations in seconds.
    @param seed Random state.
    @return Newly fitted `TrainedModel` with `best_iteration` equal to the tree count used.
    @throws TypeError If the estimator is neither `LGBMRegressor` nor `XGBRegressor`.
    @throws KeyError If feature columns are missing from `X`.
    """
    params = {k: v for k, v in model.params.items() if k != "early_stopping_rounds"}
    params["n_estimators"] = int(model.best_iteration)
    if isinstance(model.estimator, lgb.LGBMRegressor):
        refit = fit_lightgbm(
            X,
            y,
            model.feature_cols,
            params,
            seed,
            how=model.target_transform,
            objective=model.objective,
            alpha=model.alpha,
            name=model.name,
        )
    elif isinstance(model.estimator, xgb.XGBRegressor):
        refit = fit_xgboost(X, y, model.feature_cols, params, seed, how=model.target_transform)
    else:
        raise TypeError(f"Refit not supported for {type(model.estimator).__name__}")
    refit.best_iteration = params["n_estimators"]
    return refit
