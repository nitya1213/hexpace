"""!
@file src/data/quality.py
@brief Data-quality audit and documented filtering rules.

Every rule is explicit, counted, and justified. Rules are split into two families:

- **input rules** use only information available at pickup time (coordinates, passenger
  count, timestamps). They can be enforced at serving time as input validation.
- **label rules** use the target (`trip_duration`). They remove label noise from the
  training data (e.g. meters left running for 24h). Because they peek at the target, the
  holdout set is also evaluated *without* them so reported metrics are not flattered.

@author nitya
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features.geo import haversine_km
from src.utils.config import Config
from src.utils.logging import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = [
    "pickup_datetime",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
]


@dataclass
class QualityRule:
    """!
    @brief One named filtering rule together with the rows it flags.
    @par Fields
    - `name`: short identifier, e.g. `invalid_coordinates`.
    - `description`: human-readable statement of what the rule flags.
    - `rationale`: why the flagged rows are removed.
    - `uses_target`: `True` for label rules that read `trip_duration` or `dropoff_datetime`.
    - `mask`: boolean Series aligned with the input frame, `True` where a row violates the rule.
    """

    name: str
    description: str
    rationale: str
    uses_target: bool
    mask: pd.Series = field(repr=False)


@dataclass
class QualityResult:
    """!
    @brief Outcome of `run_quality_audit`.
    @par Fields
    - `clean`: rows that pass every rule, re-indexed from 0.
    - `clean_mask`: boolean Series on the input index, `True` for rows that pass every rule.
    - `input_valid_mask`: boolean Series on the input index, `True` for rows that pass all
      input rules (label rules ignored).
    - `report`: JSON-friendly summary with row counts, per-rule statistics, the filtering
      waterfall, missing values per column and, when labels exist, target summaries.
    """

    clean: pd.DataFrame
    clean_mask: pd.Series
    input_valid_mask: pd.Series
    report: dict


def _in_bbox(lon: pd.Series, lat: pd.Series, bbox: dict) -> pd.Series:
    """!
    @brief Test whether points lie inside a longitude/latitude bounding box (bounds inclusive).
    @param lon Longitudes.
    @param lat Latitudes.
    @param bbox Mapping with `lon_min`, `lon_max`, `lat_min` and `lat_max`.
    @return Boolean Series, `True` where the point is inside the box.
    @throws KeyError If a bound is missing from `bbox`.
    """
    return lon.between(bbox["lon_min"], bbox["lon_max"]) & lat.between(bbox["lat_min"], bbox["lat_max"])


def build_rules(df: pd.DataFrame, config: Config) -> list[QualityRule]:
    """!
    @brief Build every quality rule and evaluate its mask on `df`.

    Input rules (always built): `missing_values`, `duplicate_records` (identical on every
    column except `id`; the first occurrence is kept), `invalid_coordinates` (pickup or
    drop-off outside the configured bounding box), `invalid_passenger_count` and
    `degenerate_distance` (haversine distance below `min_distance_km`).

    Label rules (only when `trip_duration` is present): `invalid_timestamps` (drop-off not
    after pickup, or recorded duration differing from `trip_duration` by more than 1 s),
    `too_short_duration`, `extreme_duration` and `implausible_speed` (straight-line distance
    over duration, duration clipped at 1 s).
    @param df Raw trips; needs `id` and the `REQUIRED_COLUMNS`, plus `dropoff_datetime` when
           `trip_duration` is present.
    @param config Project configuration with a `data_quality` section.
    @return Rules in evaluation order: input rules first, then label rules.
    @throws KeyError If a required column or config entry is missing.
    """
    q = config["data_quality"]
    bbox = q["bbox"]
    has_target = "trip_duration" in df.columns

    distance = haversine_km(
        df["pickup_latitude"], df["pickup_longitude"], df["dropoff_latitude"], df["dropoff_longitude"]
    )
    rules = [
        QualityRule(
            "missing_values",
            "Any required field is null",
            "Model inputs must be complete; imputation of coordinates would invent trips.",
            False,
            df[REQUIRED_COLUMNS].isna().any(axis=1),
        ),
        QualityRule(
            "duplicate_records",
            "Identical record (all fields except id) seen before",
            "Duplicates over-weight single trips and can leak across splits.",
            False,
            df.drop(columns=["id"]).duplicated(keep="first"),
        ),
        QualityRule(
            "invalid_coordinates",
            "Pickup or drop-off outside the NYC bounding box",
            "Points in the ocean, other states or (0, 0) are GPS errors; the product only serves NYC.",
            False,
            ~(
                _in_bbox(df["pickup_longitude"], df["pickup_latitude"], bbox)
                & _in_bbox(df["dropoff_longitude"], df["dropoff_latitude"], bbox)
            ),
        ),
        QualityRule(
            "invalid_passenger_count",
            f"Passenger count outside [{q['passenger_count_min']}, {q['passenger_count_max']}]",
            "Zero passengers or >6 is not a legal yellow-cab trip; likely test/void records.",
            False,
            ~df["passenger_count"].between(q["passenger_count_min"], q["passenger_count_max"]),
        ),
        QualityRule(
            "degenerate_distance",
            f"Straight-line distance < {q['min_distance_km']} km",
            "Pickup == drop-off records are cancellations or round trips whose duration "
            "is not explained by the requested route.",
            False,
            distance < q["min_distance_km"],
        ),
    ]

    if has_target:
        duration = df["trip_duration"]
        recorded = (df["dropoff_datetime"] - df["pickup_datetime"]).dt.total_seconds()
        speed_kmh = distance / (duration.clip(lower=1) / 3600.0)
        rules += [
            QualityRule(
                "invalid_timestamps",
                "Drop-off not after pickup, or duration inconsistent with timestamps",
                "Timestamps and the target must agree; disagreements indicate corrupt rows.",
                True,
                (recorded <= 0) | (np.abs(recorded - duration) > 1),
            ),
            QualityRule(
                "too_short_duration",
                f"Duration < {q['min_duration_s']} s",
                "Sub-minute trips are dominated by meter mis-starts and cancellations.",
                True,
                duration < q["min_duration_s"],
            ),
            QualityRule(
                "extreme_duration",
                f"Duration > {q['max_duration_s'] / 3600:.0f} h",
                "The tail above 4h is almost entirely ~24h 'meter left running' records, not genuine journeys.",
                True,
                duration > q["max_duration_s"],
            ),
            QualityRule(
                "implausible_speed",
                f"Implied straight-line speed > {q['max_implied_speed_kmh']} km/h",
                "Straight-line distance under-estimates road distance, so implied speed is a "
                "lower bound; exceeding highway speeds means coordinates or duration are wrong.",
                True,
                speed_kmh > q["max_implied_speed_kmh"],
            ),
        ]
    return rules


def run_quality_audit(df: pd.DataFrame, config: Config) -> QualityResult:
    """!
    @brief Apply all quality rules in order and summarise what each one removes.

    For each rule the report records how many rows it flags on its own (`flagged`,
    `flagged_pct`) and how many it removes on top of the earlier rules
    (`removed_incrementally`); the `waterfall` lists the remaining row count after each
    step. Only rules with `uses_target == False` contribute to the input-valid mask.
    @param df Raw trips (see `build_rules` for the required columns).
    @param config Project configuration with a `data_quality` section.
    @return A `QualityResult` with the clean rows, both masks and the report.
    @throws KeyError If a required column or config entry is missing.
    """
    rules = build_rules(df, config)
    n = len(df)

    remaining = pd.Series(True, index=df.index)
    input_valid = pd.Series(True, index=df.index)
    rule_rows, waterfall = [], [{"step": "raw records", "remaining": n}]
    for rule in rules:
        rule_rows.append(
            {
                "rule": rule.name,
                "description": rule.description,
                "rationale": rule.rationale,
                "uses_target": rule.uses_target,
                "flagged": int(rule.mask.sum()),
                "flagged_pct": float(rule.mask.mean() * 100),
                "removed_incrementally": int((rule.mask & remaining).sum()),
            }
        )
        remaining &= ~rule.mask
        if not rule.uses_target:
            input_valid &= ~rule.mask
        waterfall.append({"step": rule.name, "remaining": int(remaining.sum())})

    clean = df.loc[remaining].reset_index(drop=True)
    report = {
        "n_raw": n,
        "n_clean": len(clean),
        "n_input_valid": int(input_valid.sum()),
        "removed_pct": float((1 - len(clean) / n) * 100) if n else 0.0,
        "rules": rule_rows,
        "waterfall": waterfall,
        "missing_by_column": {c: int(v) for c, v in df.isna().sum().items()},
    }
    if "trip_duration" in df.columns:
        report["target_summary_raw"] = _describe(df["trip_duration"])
        report["target_summary_clean"] = _describe(clean["trip_duration"])

    logger.info("Quality audit: %d -> %d rows (%.2f%% removed)", n, len(clean), report["removed_pct"])
    return QualityResult(clean=clean, clean_mask=remaining, input_valid_mask=input_valid, report=report)


def _describe(s: pd.Series) -> dict:
    """!
    @brief Summary statistics of a numeric Series (used for the target distribution).
    @param s Numeric values, e.g. `trip_duration` in seconds.
    @return Dict with `mean`, `std`, `min`, `max`, `skew`, `log1p_skew` (skew after
            `log1p`) and the percentiles `p1`, `p5`, `p25`, `p50`, `p75`, `p95`, `p99`.
    @throws None.
    """
    qs = s.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict()
    return {
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "max": float(s.max()),
        "skew": float(s.skew()),
        "log1p_skew": float(np.log1p(s).skew()),
        **{f"p{int(k * 100)}": float(v) for k, v in qs.items()},
    }
