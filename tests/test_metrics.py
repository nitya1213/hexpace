import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import interval_metrics, pinball_loss, regression_metrics, segment_table


def test_perfect_predictions():
    y = np.array([100.0, 600.0, 1200.0])
    m = regression_metrics(y, y)
    assert m["mae_s"] == 0 and m["rmsle"] == 0 and m["within_20pct"] == 1.0


def test_rmsle_known_value():
    y, p = np.array([100.0]), np.array([200.0])
    assert regression_metrics(y, p)["rmsle"] == pytest.approx(abs(np.log(201 / 101)))
    assert regression_metrics(y, p)["bias_s"] == 100.0


def test_pinball_loss_asymmetry():
    # Under-prediction costs alpha per unit; over-prediction costs (1 - alpha).
    assert pinball_loss([10.0], [0.0], 0.9) == pytest.approx(9.0)
    assert pinball_loss([0.0], [10.0], 0.9) == pytest.approx(1.0)


def test_interval_coverage():
    y = np.arange(1, 101, dtype=float)
    res = interval_metrics(y, {0.1: np.full(100, 10.0), 0.9: np.full(100, 90.0)})
    assert res["quantiles"]["0.1"]["empirical_coverage"] == pytest.approx(0.10)
    assert res["quantiles"]["0.9"]["empirical_coverage"] == pytest.approx(0.90)
    assert res["central_80"]["coverage"] == pytest.approx(0.81)
    assert res["central_80"]["median_width_s"] == 80.0


def test_segment_table_min_n_and_uncertainty_columns():
    df = pd.DataFrame(
        {
            "seg": ["a"] * 5 + ["b"],
            "y": [100.0] * 6,
            "pred": [110.0] * 6,
            "q10": [80.0] * 6,
            "q50": [100.0] * 6,
            "q90": [150.0] * 6,
        }
    )
    t = segment_table(df, "seg", min_n=2)
    assert t["seg"].tolist() == ["a"]
    assert t.loc[0, "uncertainty_ratio"] == pytest.approx(1.5)
    assert t.loc[0, "coverage_90"] == 1.0
    assert t.loc[0, "bias_log"] > 0
