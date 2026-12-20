"""!
@file tests/test_quantile.py
@brief Conformal calibration and non-crossing on a stub model (SYNTHETIC test data).

@author nitya
"""

import numpy as np
import pandas as pd
import pytest

from src.models.quantile import QuantileEnsemble
from src.models.regression import TrainedModel


class _Const:
    """!
    @brief Stub regressor that predicts the same value (log seconds) for every row.
    @par Fields
    - `value`: the constant prediction.
    """

    def __init__(self, value):
        """!
        @brief Store the constant prediction.
        @param value Value returned for every row.
        @throws None.
        """
        self.value = value

    def predict(self, X):
        """!
        @brief Predict the constant value for each row.
        @param X Feature frame (only its length is used).
        @return Array of length `len(X)` filled with `value`.
        @throws None.
        """
        return np.full(len(X), self.value)


def _ensemble(values):
    """!
    @brief Build a `QuantileEnsemble` of constant stub models.
    @param values Dict mapping each quantile level alpha to the constant log-scale prediction.
    @return The ensemble (uncalibrated), using the single feature `x`.
    @throws None.
    """
    return QuantileEnsemble({a: TrainedModel(f"q{a}", _Const(v), ["x"]) for a, v in values.items()})


def test_calibration_hits_target_coverage():
    """!
    @brief Conformal calibration fixes badly placed raw quantiles: coverage on new data hits the target.

    After calibrating on 5000 log-normal durations, the 0.5 and 0.9 quantiles must cover about 50%
    (within 3 points) and 90% (within 2 points) of a fresh sample.
    @return None.
    @throws AssertionError If the empirical coverage is off by more than the tolerance.
    """
    rng = np.random.default_rng(0)
    y = np.expm1(rng.normal(6.5, 0.4, 5000))
    X = pd.DataFrame({"x": np.zeros(5000)})
    ens = _ensemble({0.5: 6.0, 0.9: 6.2})  # badly mis-calibrated raw models
    ens.calibrate(X, y)
    y_new = np.expm1(rng.normal(6.5, 0.4, 5000))
    q = ens.predict(X)
    assert np.mean(y_new <= q[0.5]) == pytest.approx(0.5, abs=0.03)
    assert np.mean(y_new <= q[0.9]) == pytest.approx(0.9, abs=0.02)


def test_rearrangement_prevents_crossing():
    """!
    @brief Rearrangement keeps quantiles ordered even when the raw models cross (q10 above q90).
    @return None.
    @throws AssertionError If any predicted q10 exceeds q90.
    """
    ens = _ensemble({0.1: 7.0, 0.9: 6.0})  # crossed on purpose
    q = ens.predict(pd.DataFrame({"x": [0.0, 0.0]}), calibrated=False)
    assert np.all(q[0.1] <= q[0.9])
