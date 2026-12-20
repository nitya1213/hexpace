"""Conformal calibration and non-crossing on a stub model (SYNTHETIC test data)."""
import numpy as np
import pandas as pd
import pytest

from src.models.quantile import QuantileEnsemble
from src.models.regression import TrainedModel


class _Const:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def _ensemble(values):
    return QuantileEnsemble({a: TrainedModel(f"q{a}", _Const(v), ["x"]) for a, v in values.items()})


def test_calibration_hits_target_coverage():
    rng = np.random.default_rng(0)
    y = np.expm1(rng.normal(6.5, 0.4, 5000))
    X = pd.DataFrame({"x": np.zeros(5000)})
    ens = _ensemble({0.5: 6.0, 0.9: 6.2})          # badly mis-calibrated raw models
    ens.calibrate(X, y)
    y_new = np.expm1(rng.normal(6.5, 0.4, 5000))
    q = ens.predict(X)
    assert np.mean(y_new <= q[0.5]) == pytest.approx(0.5, abs=0.03)
    assert np.mean(y_new <= q[0.9]) == pytest.approx(0.9, abs=0.02)


def test_rearrangement_prevents_crossing():
    ens = _ensemble({0.1: 7.0, 0.9: 6.0})          # crossed on purpose
    q = ens.predict(pd.DataFrame({"x": [0.0, 0.0]}), calibrated=False)
    assert np.all(q[0.1] <= q[0.9])
