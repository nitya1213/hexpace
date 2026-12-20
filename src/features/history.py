"""Point-in-time ("as-of") historical zone and route features.

A completed trip's duration only becomes known at its *drop-off* time. A historical
aggregate used to predict a trip picked up on day ``d`` may therefore only include trips
whose drop-off happened before day ``d - lag + 1``. This module enforces that rule:

* events are bucketed by the date their label became available (drop-off date);
* features for a query on day ``d`` use a trailing window of ``window_days`` ending at
  ``d - lag_days`` (inclusive);
* means are smoothed toward the window's global prior (m-estimate) so sparse zones and
  routes do not produce noisy encodings.

A rolling window (instead of an expanding one) keeps count features stationary: an
expanding count grows over time and would systematically differ between train and
serving, a subtle form of train/serve skew.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HistorySpec:
    name: str
    keys: tuple[str, ...]
    stats: tuple[str, ...] = ("mean_logdur", "mean_logspeed")

    def feature_names(self) -> list[str]:
        return [f"hist_{self.name}_{s}" for s in self.stats] + [f"hist_{self.name}_log_n"]


@dataclass
class PointInTimeHistory:
    specs: list[HistorySpec]
    window_days: int = 28
    lag_days: int = 1
    smoothing_m: float = 20.0
    _cum: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    _global: pd.DataFrame | None = field(default=None, repr=False)
    last_available_date: pd.Timestamp | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, events: pd.DataFrame) -> "PointInTimeHistory":
        """``events`` must contain the spec keys, ``available_date``, ``log_duration``, ``log_speed``."""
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
        sums = ["n", "s_logdur", "s2_logdur", "s_logspeed"]
        daily = daily.sort_values([*keys, "available_date"])
        if keys:
            daily[sums] = daily.groupby(keys, observed=True)[sums].cumsum()
        else:
            daily[sums] = daily[sums].cumsum()
        return daily.sort_values("available_date").reset_index(drop=True)

    # ------------------------------------------------------------- lookups
    def _window(self, cum: pd.DataFrame, queries: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        """Sum of daily aggregates in (query_date - lag - window, query_date - lag]."""
        sums = ["n", "s_logdur", "s2_logdur", "s_logspeed"]
        q = queries[[*keys, "query_date"]].drop_duplicates().reset_index(drop=True)
        q["upper"] = q["query_date"] - pd.Timedelta(days=self.lag_days)
        q["lower"] = q["upper"] - pd.Timedelta(days=self.window_days)

        def asof(on: str) -> pd.DataFrame:
            left = q[[*keys, on]].sort_values(on).rename(columns={on: "available_date"})
            left["_row"] = left.index
            merged = pd.merge_asof(left, cum, on="available_date", by=keys or None, direction="backward")
            return merged.set_index("_row").sort_index()[sums].fillna(0.0)

        window = asof("upper") - asof("lower")
        return pd.concat([q[[*keys, "query_date"]], window], axis=1)

    def _finalize(self, w: pd.DataFrame, prior: pd.DataFrame, spec: HistorySpec) -> pd.DataFrame:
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
        """``queries`` must contain the spec keys and ``query_date`` (pickup date)."""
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
        """Freeze per-key statistics as of the day after the last available label.

        Used by the web application: a prediction made "today" sees exactly the same
        window definition that training rows saw.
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
    """Apply a frozen snapshot to request rows; unseen keys fall back to the prior."""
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
