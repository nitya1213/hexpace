"""Travel-time reliability analytics on out-of-sample predictions.

Three quantities are kept deliberately separate:

* **prediction uncertainty** — the spread the quantile models expect (q90 / q50, q90 - q10)
  *before* the trip happens;
* **observed prediction error** — how far the point prediction was from what happened;
* **traffic congestion** — *not observed in this dataset*. Slow, variable zones correlate with
  congestion but uncertainty also reflects sparse data, mixed trip types, and unmodelled
  factors such as weather or incidents.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import segment_table

DISTANCE_BINS = [0, 1, 2, 3, 5, 8, 12, 20, 60]
DISTANCE_LABELS = ["0-1 km", "1-2 km", "2-3 km", "3-5 km", "5-8 km", "8-12 km", "12-20 km", "20+ km"]
DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def prediction_frame(
    frame: pd.DataFrame,
    idx: np.ndarray,
    point_pred: np.ndarray,
    quantiles: dict[float, np.ndarray],
    zone_res: int,
    route_res: int,
) -> pd.DataFrame:
    rows = frame.iloc[idx]
    df = pd.DataFrame(
        {
            "y": rows["trip_duration"].to_numpy(float),
            "pred": point_pred,
            "pickup_datetime": rows["pickup_datetime"].to_numpy(),
            "pickup_hour": rows["pickup_hour"].to_numpy(),
            "pickup_dow": rows["pickup_dow"].to_numpy(),
            "haversine_km": rows["haversine_km"].to_numpy(),
            "pickup_zone": rows[f"pickup_h3_r{zone_res}"].to_numpy(),
            "dropoff_zone": rows[f"dropoff_h3_r{zone_res}"].to_numpy(),
            "route_from": rows[f"pickup_h3_r{route_res}"].to_numpy(),
            "route_to": rows[f"dropoff_h3_r{route_res}"].to_numpy(),
        }
    )
    for a, q in quantiles.items():
        df[f"q{int(round(a * 100))}"] = q
    df["distance_band"] = pd.cut(df["haversine_km"], DISTANCE_BINS, labels=DISTANCE_LABELS, right=False)
    df["weekday"] = pd.Categorical.from_codes(df["pickup_dow"], DOW_LABELS)
    return df


def segment_reports(pred_df: pd.DataFrame, min_zone_trips: int) -> dict[str, pd.DataFrame]:
    return {
        "by_hour": segment_table(pred_df, "pickup_hour"),
        "by_weekday": segment_table(pred_df, "weekday"),
        "by_distance": segment_table(pred_df, "distance_band"),
        "by_hour_weekday": segment_table(pred_df, ["pickup_dow", "pickup_hour"]),
        "by_pickup_zone": segment_table(pred_df, "pickup_zone", min_n=min_zone_trips),
        "by_dropoff_zone": segment_table(pred_df, "dropoff_zone", min_n=min_zone_trips),
    }


def route_uncertainty(pred_df: pd.DataFrame, min_trips: int) -> pd.DataFrame:
    table = segment_table(pred_df, ["route_from", "route_to"], min_n=min_trips)
    table = table[table["route_from"] != table["route_to"]].copy()
    table["buffer_p90_minus_p50_s"] = table["q90_median_s"] - table["q50_median_s"]
    return table.sort_values("uncertainty_ratio", ascending=False).reset_index(drop=True)


def _policy_metrics(y: np.ndarray, quote: np.ndarray, base: np.ndarray) -> dict:
    late = y > quote
    return {
        "on_time_rate": float(np.mean(~late)),
        "mean_quoted_min": float(np.mean(quote) / 60),
        "mean_buffer_over_point_min": float(np.mean(quote - base) / 60),
        "mean_slack_when_early_min": float(np.mean((quote - y)[~late]) / 60) if (~late).any() else 0.0,
        "mean_lateness_when_late_min": float(np.mean((y - quote)[late]) / 60) if late.any() else 0.0,
        "p95_lateness_min": float(np.quantile(np.maximum(y - quote, 0), 0.95) / 60),
    }


def eta_buffer_simulation(val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """SIMULATION: which ETA-quoting policy reaches a target on-time rate with the least padding?

    Uniform multiplicative buffers are fitted on the validation month so they hit the same
    target on-time rates as the calibrated quantiles; every policy is then scored on June.
    """
    ratio_val = val_df["y"] / val_df["pred"]
    buffers = {0.8: float(np.quantile(ratio_val, 0.8)), 0.9: float(np.quantile(ratio_val, 0.9))}
    y, base = test_df["y"].to_numpy(), test_df["pred"].to_numpy()
    policies = {
        "Point ETA (no buffer)": base,
        f"Uniform buffer x{buffers[0.8]:.2f} (targets 80%)": base * buffers[0.8],
        "Quantile P80 (calibrated)": test_df["q80"].to_numpy(),
        f"Uniform buffer x{buffers[0.9]:.2f} (targets 90%)": base * buffers[0.9],
        "Quantile P90 (calibrated)": test_df["q90"].to_numpy(),
    }
    rows = [{"policy": k, **_policy_metrics(y, v, base)} for k, v in policies.items()]

    by_distance = []
    for band, g in test_df.groupby("distance_band", observed=True):
        gy, gb = g["y"].to_numpy(), g["pred"].to_numpy()
        by_distance.append(
            {
                "distance_band": str(band),
                "n": int(len(g)),
                "on_time_uniform_90": float(np.mean(gy <= gb * buffers[0.9])),
                "on_time_p90": float(np.mean(gy <= g["q90"].to_numpy())),
                "buffer_uniform_90_min": float(np.mean(gb * (buffers[0.9] - 1)) / 60),
                "buffer_p90_min": float(np.mean(g["q90"].to_numpy() - gb) / 60),
            }
        )
    return {
        "label": "SIMULATION — historical replay on the June holdout; not an operational result.",
        "assumptions": [
            "A quote is 'on time' if the actual recorded duration is <= the quoted duration.",
            "Uniform buffers are fitted on May and applied unchanged to June.",
            "Riders and drivers do not change behaviour in response to quotes.",
            "Pickup wait time, routing choices and cancellations are out of scope.",
        ],
        "uniform_buffers": {str(k): v for k, v in buffers.items()},
        "policies": rows,
        "by_distance": by_distance,
    }
