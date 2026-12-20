"""Regression model factories with a uniform fit/predict interface.

All models predict trip duration in seconds through :class:`TrainedModel`, regardless of
whether they were trained on the raw or the log-transformed target.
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
        """Prediction on the model's own target scale."""
        # Apple Accelerate BLAS raises spurious FP warnings inside float32 matmul.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            pred = self.estimator.predict(_matrix(X, self.feature_cols))
        if not np.all(np.isfinite(pred)):
            raise FloatingPointError(f"{self.name} produced non-finite predictions")
        return pred

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw(X)
        if self.target_transform == "log1p":
            return np.expm1(raw)
        return np.clip(raw, 1.0, None)


def _matrix(X: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return X[cols].to_numpy(dtype=np.float32)


def transform_target(y_seconds: np.ndarray, how: str) -> np.ndarray:
    return np.log1p(y_seconds) if how == "log1p" else np.asarray(y_seconds, dtype=float)


def _timed_fit(model_name: str, estimator, X, y, cols, how, params, fit_kwargs=None) -> TrainedModel:
    start = time.perf_counter()
    estimator.fit(_matrix(X, cols), transform_target(y, how), **(fit_kwargs or {}))
    return TrainedModel(model_name, estimator, cols, how, params, fit_seconds=time.perf_counter() - start)


def fit_dummy(X, y, cols, how="log1p") -> TrainedModel:
    return _timed_fit("DummyRegressor (mean)", DummyRegressor(strategy="mean"), X, y, cols, how, {})


def fit_linear(X, y, cols, how="log1p") -> TrainedModel:
    est = make_pipeline(StandardScaler(), LinearRegression())
    return _timed_fit("Linear Regression", est, X, y, cols, how, {})


def fit_random_forest(X, y, cols, params: dict, seed: int, how="log1p") -> TrainedModel:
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
    """Refit a boosted model on more data using the early-stopped number of trees."""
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
