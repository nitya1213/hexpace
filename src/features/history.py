"""!
@file src/features/history.py
@brief Point-in-time ("as-of") historical zone and route features.

A completed trip's duration only becomes known at its *drop-off* time. A historical
aggregate used to predict a trip picked up on day `d` may therefore only include trips
whose drop-off happened before day `d - lag + 1`. This module enforces that rule:

- events are bucketed by the date their label became available (drop-off date);
- features for a query on day `d` use a trailing window of `window_days` ending at
  `d - lag_days` (inclusive);
- means are smoothed toward the window's global prior (m-estimate) so sparse zones and
  routes do not produce noisy encodings.

A rolling window (instead of an expanding one) keeps count features stationary: an
expanding count grows over time and would systematically differ between train and
serving, a subtle form of train/serve skew.

@author nitya
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HistorySpec:
    """!
    @brief Definition of one family of historical features (immutable).
    @par Fields
    - `name`: family name used in feature names, e.g. `route`.
    - `keys`: grouping columns, e.g. pickup and drop-off H3 cells.
    - `stats`: statistics to emit, any of `mean_logdur`, `std_logdur`, `mean_logspeed`.
      A `log_n` volume feature is always added.
    """

    name: str
    keys: tuple[str, ...]
    stats: tuple[str, ...] = ("mean_logdur", "mean_logspeed")

    def feature_names(self) -> list[str]:
        """!
        @brief Names of the feature columns this spec produces.
        @return `hist_{name}_{stat}` for each stat, followed by `hist_{name}_log_n`.
        @throws None.
        """
        return [f"hist_{self.name}_{s}" for s in self.stats] + [f"hist_{self.name}_log_n"]


@dataclass
class PointInTimeHistory:
    """!
    @brief Leakage-safe rolling-window feature store for zone and route history.

    `fit` stores cumulative daily sums per key; `transform` turns them into windowed,
    smoothed statistics for query rows; `snapshot` freezes them for serving.
    @par Fields
    - `specs`: feature families to compute.
    - `window_days`: length of the trailing window in days.
    - `lag_days`: days between a query date and the last label day it may use.
    - `smoothing_m`: m-estimate weight of the global prior (pseudo-count).
    - `_cum`: per-spec cumulative daily sums (`n`, `s_logdur`, `s2_logdur`, `s_logspeed`).
    - `_global`: cumulative daily sums over all events (used for the prior).
    - `last_available_date`: latest label date seen in `fit`.
    """

    specs: list[HistorySpec]
    window_days: int = 28
    lag_days: int = 1
    smoothing_m: float = 20.0
    _cum: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    _global: pd.DataFrame | None = field(default=None, repr=False)
    last_available_date: pd.Timestamp | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, events: pd.DataFrame) -> "PointInTimeHistory":
        """!
        @brief Aggregate label-bearing events into cumulative daily sums.

        Events are grouped by key and by `available_date` (normalised to midnight); counts
        and sums of `log_duration`, its square and `log_speed` are accumulated over time
        per key, and once more over all events for the global prior.
        @param events Must contain the spec keys, `available_date`, `log_duration` and
               `log_speed`.
        @return `self`, fitted.
        @throws KeyError If a required column is missing.
        """
        ev = events.assign(
            sq_logdur=events["log_duration"] ** 2,
            available_date=pd.to_datetime(events["available_date"]).dt.normalize(),
        )
        agg = {
            "n": ("log_duration", "size"),
            "s_logdur": ("log_duration", "sum"),
            "s2_logdur": ("sq_logdur", "sum"),
            "s_logspeed": ("log_speed", "sum"),
        }

        self._global = self._cumulate(ev.groupby("available_date").agg(**agg).reset_index(), [])
        for spec in self.specs:
            daily = ev.groupby([*spec.keys, "available_date"], observed=True).agg(**agg).reset_index()
            self._cum[spec.name] = self._cumulate(daily, list(spec.keys))
        self.last_available_date = ev["available_date"].max()
        return self

    @staticmethod
    def _cumulate(daily: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        """!
        @brief Turn daily sums into running totals per key.
        @param daily One row per key and `available_date` with sums `n`, `s_logdur`,
               `s2_logdur`, `s_logspeed`.
        @param keys Grouping columns; empty for the global totals.
        @return Cumulative sums sorted by `available_date` (as `merge_asof` requires).
        @throws None.
        """
        sums = ["n", "s_logdur", "s2_logdur", "s_logspeed"]
        daily = daily.sort_values([*keys, "available_date"])
        if keys:
            daily[sums] = daily.groupby(keys, observed=True)[sums].cumsum()
        else:
            daily[sums] = daily[sums].cumsum()
        return daily.sort_values("available_date").reset_index(drop=True)

    # ------------------------------------------------------------- lookups
    def _window(self, cum: pd.DataFrame, queries: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        """!
        @brief Sum daily aggregates inside each query's trailing window.

        The window is `(query_date - lag - window, query_date - lag]`: the cumulative sum
        as of the upper bound minus the cumulative sum as of the lower bound, both looked
        up with a backward `merge_asof`. Keys with no events before a bound count as 0.
        @param cum Cumulative daily sums per key, sorted by `available_date`.
        @param queries Rows with the key columns and `query_date`.
        @param keys Grouping columns of the history spec (empty for global sums).
        @return One row per distinct (keys, `query_date`) with windowed sums `n`,
                `s_logdur`, `s2_logdur`, `s_logspeed`.
        @throws None.
        """
        sums = ["n", "s_logdur", "s2_logdur", "s_logspeed"]
        q = queries[[*keys, "query_date"]].drop_duplicates().reset_index(drop=True)
        q["upper"] = q["query_date"] - pd.Timedelta(days=self.lag_days)
        q["lower"] = q["upper"] - pd.Timedelta(days=self.window_days)

        def asof(on: str) -> pd.DataFrame:
            """!
            @brief Look up the cumulative sums at one window bound for every query.
            @param on Bound column of `q`: `"upper"` or `"lower"`.
            @return Sums aligned with `q`'s rows, missing values filled with 0.
            @throws None.
            """
            left = q[[*keys, on]].sort_values(on).rename(columns={on: "available_date"})
            left["_row"] = left.index
            merged = pd.merge_asof(left, cum, on="available_date", by=keys or None, direction="backward")
            return merged.set_index("_row").sort_index()[sums].fillna(0.0)

        window = asof("upper") - asof("lower")
        return pd.concat([q[[*keys, "query_date"]], window], axis=1)

    def _finalize(self, w: pd.DataFrame, prior: pd.DataFrame, spec: HistorySpec) -> pd.DataFrame:
        """!
        @brief Convert windowed sums into smoothed feature values.

        With `m = smoothing_m`, means are `(sum + m * prior) / (n + m)`; the standard
        deviation blends the key's variance and the prior variance with weights `n` and
        `m`; `log_n` is `log1p(n)`.
        @param w Windowed sums (`n`, `s_logdur`, `s2_logdur`, `s_logspeed`).
        @param prior Prior values in `mean`, `var` and `speed`: columns aligned with `w`
               (training) or scalars in a Series (serving snapshot).
        @param spec History spec selecting which statistics to emit.
        @return Feature columns named as in `HistorySpec.feature_names`, on `w`'s index.
        @throws None.
        """
        m = self.smoothing_m
        n = w["n"].to_numpy()
        p_mean, p_var, p_speed = prior["mean"], prior["var"], prior["speed"]
        out = pd.DataFrame(index=w.index)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_k = np.where(n > 0, w["s_logdur"] / np.maximum(n, 1), 0.0)
            var_k = np.where(n > 1, w["s2_logdur"] / np.maximum(n, 1) - mean_k**2, 0.0)
        var_k = np.clip(var_k, 0.0, None)
        if "mean_logdur" in spec.stats:
            out[f"hist_{spec.name}_mean_logdur"] = (w["s_logdur"] + m * p_mean) / (n + m)
        if "std_logdur" in spec.stats:
            out[f"hist_{spec.name}_std_logdur"] = np.sqrt((n * var_k + m * p_var) / (n + m))
        if "mean_logspeed" in spec.stats:
            out[f"hist_{spec.name}_mean_logspeed"] = (w["s_logspeed"] + m * p_speed) / (n + m)
        out[f"hist_{spec.name}_log_n"] = np.log1p(n)
        return out

    def _prior(self, queries: pd.DataFrame) -> pd.DataFrame:
        """!
        @brief Global prior per query date from all events in the same trailing window.
        @param queries Rows with a `query_date` column.
        @return One row per distinct `query_date` with `mean` (log duration), `var` and
                `speed` (mean log speed); NaN when the window holds no events.
        @throws None.
        """
        g = self._window(self._global, queries, [])
        n = g["n"].clip(lower=1)
        mean = g["s_logdur"] / n
        prior = pd.DataFrame(
            {
                "query_date": g["query_date"],
                "mean": mean,
                "var": (g["s2_logdur"] / n - mean**2).clip(lower=0),
                "speed": g["s_logspeed"] / n,
            }
        )
        # Days with no history at all (start of the data) have no legitimate prior: any
        # data-derived fallback would come from the future. They stay NaN (warm-up rows).
        prior.loc[g["n"] == 0, ["mean", "var", "speed"]] = np.nan
        return prior

    def transform(self, queries: pd.DataFrame) -> pd.DataFrame:
        """!
        @brief Compute point-in-time history features for query rows.

        `query_date` is normalised to midnight. Rows whose window has no events at all
        (start of the data) get NaN mean and std features (warm-up rows).
        @param queries Must contain the spec keys and `query_date` (pickup date).
        @return All spec feature columns, on the index of `queries`.
        @throws RuntimeError If called before `fit`.
        @throws KeyError If a required column is missing.
        """
        if self._global is None:
            raise RuntimeError("PointInTimeHistory must be fit before transform")
        queries = queries.assign(query_date=pd.to_datetime(queries["query_date"]).dt.normalize())
        prior = self._prior(queries)
        features = []
        for spec in self.specs:
            keys = list(spec.keys)
            w = self._window(self._cum[spec.name], queries, keys)
            w = w.merge(prior, on="query_date", how="left")
            stats = pd.concat([w[[*keys, "query_date"]], self._finalize(w, w, spec)], axis=1)
            joined = queries[[*keys, "query_date"]].merge(stats, on=[*keys, "query_date"], how="left")
            features.append(joined.drop(columns=[*keys, "query_date"]).set_index(queries.index))
        return pd.concat(features, axis=1)

    # ------------------------------------------------------------ serving
    def snapshot(self) -> dict:
        """!
        @brief Freeze per-key statistics as of the day after the last available label.

        Used by the web application: a prediction made "today" sees exactly the same
        window definition that training rows saw. The as-of date is
        `last_available_date + lag_days`; only keys with at least one event in the window
        are kept.
        @return Dict with `as_of`, `prior` (`mean`, `var`, `speed` as floats), `tables`
                (one frame of keys and feature values per spec name), `specs` and
                `smoothing_m`.
        @throws TypeError If called before `fit` (`last_available_date` is `None`).
        """
        as_of = self.last_available_date + pd.Timedelta(days=self.lag_days)
        prior_q = pd.DataFrame({"query_date": [as_of]})
        prior = self._prior(prior_q).iloc[0]
        tables = {}
        for spec in self.specs:
            keys = list(spec.keys)
            cum = self._cum[spec.name]
            key_frame = cum[keys].drop_duplicates().assign(query_date=as_of)
            w = self._window(cum, key_frame, keys)
            w = w[w["n"] > 0].reset_index(drop=True)
            stats = self._finalize(w, prior, spec)
            tables[spec.name] = pd.concat([w[keys], stats], axis=1)
        return {
            "as_of": as_of,
            "prior": {"mean": float(prior["mean"]), "var": float(prior["var"]), "speed": float(prior["speed"])},
            "tables": tables,
            "specs": self.specs,
            "smoothing_m": self.smoothing_m,
        }


def lookup_snapshot(snapshot: dict, request: pd.DataFrame) -> pd.DataFrame:
    """!
    @brief Apply a frozen snapshot to request rows; unseen keys fall back to the prior.

    Missing values are filled with the prior mean, `sqrt` of the prior variance, the prior
    speed, and 0 for `log_n`.
    @param snapshot Output of `PointInTimeHistory.snapshot`.
    @param request Rows with the key columns of every spec.
    @return History feature columns on the index of `request`.
    @throws KeyError If a key column is missing from `request`.
    """
    prior = snapshot["prior"]
    out = []
    for spec in snapshot["specs"]:
        keys = list(spec.keys)
        table = snapshot["tables"][spec.name]
        joined = request[keys].merge(table, on=keys, how="left").set_index(request.index)
        cols = spec.feature_names()
        defaults = {
            f"hist_{spec.name}_mean_logdur": prior["mean"],
            f"hist_{spec.name}_std_logdur": float(np.sqrt(prior["var"])),
            f"hist_{spec.name}_mean_logspeed": prior["speed"],
            f"hist_{spec.name}_log_n": 0.0,
        }
        out.append(joined[cols].fillna({c: defaults[c] for c in cols}))
    return pd.concat(out, axis=1)
