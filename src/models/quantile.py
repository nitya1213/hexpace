"""Quantile regression with split-conformal calibration (CQR-style, one-sided).

Each quantile model is a LightGBM regressor with the pinball (quantile) objective trained on
log1p(duration). Quantiles are invariant to monotone transforms, so exponentiating a log-space
quantile gives the quantile in seconds.

Raw quantile models are often mis-calibrated out of time. For each level ``alpha`` we compute
on the validation month the residuals ``r = log1p(y) - q_alpha`` and shift the model by the
finite-sample ``alpha`` quantile of ``r``. Under exchangeability between May and June this
gives marginal coverage close to ``alpha``; we verify it empirically on the June holdout.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.models.regression import TrainedModel


@dataclass
class QuantileEnsemble:
    models: dict[float, TrainedModel]
    offsets: dict[float, float] = field(default_factory=dict)

    @property
    def alphas(self) -> list[float]:
        return sorted(self.models)

    def predict_log(self, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        preds = np.column_stack([
            self.models[a].predict_raw(X) + (self.offsets.get(a, 0.0) if calibrated else 0.0)
            for a in self.alphas
        ])
        # Rearrangement: enforce non-crossing quantiles row by row.
        return np.sort(preds, axis=1)

    def predict(self, X: pd.DataFrame, calibrated: bool = True) -> dict[float, np.ndarray]:
        logq = self.predict_log(X, calibrated)
        return {a: np.expm1(logq[:, i]) for i, a in enumerate(self.alphas)}

    def calibrate(self, X_cal: pd.DataFrame, y_cal_seconds: np.ndarray) -> dict:
        y_log = np.log1p(np.asarray(y_cal_seconds, dtype=float))
        raw = self.predict_log(X_cal, calibrated=False)
        n = len(y_log)
        report = {}
        for i, a in enumerate(self.alphas):
            resid = y_log - raw[:, i]
            level = min(1.0, np.ceil((n + 1) * a) / n)
            self.offsets[a] = float(np.quantile(resid, level, method="higher"))
            report[str(a)] = {
                "offset_log": self.offsets[a],
                "multiplicative_adjustment": float(np.exp(self.offsets[a])),
                "raw_coverage_on_calibration": float(np.mean(resid <= 0)),
            }
        return report
