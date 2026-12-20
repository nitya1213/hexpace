"""Mobility-zone discovery with K-Means and DBSCAN on zone-level behaviour profiles.

Clustering inputs describe *how people move* from a zone (volume, distance, pace, pace
variability, temporal mix, peak sensitivity). Raw latitude/longitude is deliberately excluded:
clustering coordinates would only rediscover geography. Model error is *not* an input either;
it is overlaid afterwards so we can ask "in which mobility regimes does the model struggle?"
without circularity.
"""

from __future__ import annotations

import h3.api.basic_int as h3int
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = [
    "log_trips",
    "log_median_distance_km",
    "median_speed_kmh",
    "speed_variability",
    "peak_share",
    "night_share",
    "weekend_share",
    "peak_slowdown",
]

# Vocabulary for describing the direction of a standardized centroid coordinate.
# Names are assigned from the data: each cluster takes the descriptors of its most
# extreme features, so labels change automatically if the data or features change.
DESCRIPTORS = {
    "log_trips": ("High-volume", "Low-volume"),
    "log_median_distance_km": ("Long-distance", "Short-hop"),
    "median_speed_kmh": ("Fast-flow", "Slow-pace"),
    "speed_variability": ("High-variability", "Stable-pace"),
    "peak_share": ("Commute-peak", "Off-peak"),
    "night_share": ("Nightlife", "Daytime"),
    "weekend_share": ("Weekend-heavy", "Weekday-heavy"),
    "peak_slowdown": ("Peak-sensitive", "Peak-resilient"),
}
MIN_DESCRIPTOR_Z = 0.5
Z_CLIP = 4.0


def prepare_matrix(profiles: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    X = profiles.assign(
        log_trips=np.log(profiles["trips"]),
        log_median_distance_km=np.log(profiles["median_distance_km"]),
        peak_slowdown=profiles["peak_slowdown"].fillna(profiles["peak_slowdown"].median()),
    )[CLUSTER_FEATURES]
    scaler = StandardScaler()
    Z = np.clip(scaler.fit_transform(X), -Z_CLIP, Z_CLIP)
    return X, Z, scaler


def geographic_coherence(cells: np.ndarray, labels: np.ndarray) -> dict:
    """Share of adjacent H3 neighbours with the same label vs a random-label baseline."""
    lookup = dict(zip(cells.tolist(), labels.tolist()))
    same = total = 0
    for cell, lab in lookup.items():
        for nb in h3int.grid_disk(int(np.uint64(np.int64(cell))), 1):
            nb = int(np.int64(np.uint64(nb)))
            if nb != cell and nb in lookup:
                total += 1
                same += lookup[nb] == lab
    shares = np.bincount(labels[labels >= 0]) / max((labels >= 0).sum(), 1)
    baseline = float(np.sum(shares**2))
    observed = same / total if total else float("nan")
    return {
        "neighbour_agreement": observed,
        "random_baseline": baseline,
        "lift": observed / baseline if baseline else float("nan"),
        "neighbour_pairs": total,
    }


def kmeans_sweep(Z: np.ndarray, cells: np.ndarray, k_range: list[int], n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for k in k_range:
        ref = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        aris = []
        for b in range(n_boot):
            idx = rng.choice(len(Z), size=len(Z), replace=True)
            boot = KMeans(n_clusters=k, n_init=5, random_state=seed + b + 1).fit(Z[idx])
            aris.append(adjusted_rand_score(ref.labels_, boot.predict(Z)))
        sizes = np.bincount(ref.labels_)
        rows.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(Z, ref.labels_)),
                "inertia": float(ref.inertia_),
                "stability_ari_mean": float(np.mean(aris)),
                "stability_ari_min": float(np.min(aris)),
                "smallest_cluster_share": float(sizes.min() / sizes.sum()),
                "geo_coherence_lift": geographic_coherence(cells, ref.labels_)["lift"],
            }
        )
    return pd.DataFrame(rows)


def choose_k(sweep: pd.DataFrame, min_stability: float = 0.8, min_cluster_share: float = 0.03) -> dict:
    ok = sweep[(sweep["stability_ari_mean"] >= min_stability) & (sweep["smallest_cluster_share"] >= min_cluster_share)]
    pool = ok if len(ok) else sweep
    best = pool.loc[pool["silhouette"].idxmax()]
    return {
        "k": int(best["k"]),
        "rule": f"highest silhouette among solutions with mean bootstrap ARI >= {min_stability} "
        f"and no cluster below {min_cluster_share:.0%} of zones",
        "fallback_used": not len(ok),
    }


OUTLIER_TARGET_SHARE = 0.05


def dbscan_sweep(Z: np.ndarray, min_samples: int) -> tuple[pd.DataFrame, dict]:
    """eps candidates from the k-distance curve; report clusters, noise and silhouette.

    If no eps yields >= 2 well-separated dense groups, zone behaviour forms one continuous
    density core. DBSCAN is then used for what it does well — flagging low-density
    (atypical) zones — using the swept eps whose noise share is closest to
    ``OUTLIER_TARGET_SHARE`` (among those flagging at least one zone).
    """
    dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(Z).kneighbors(Z)
    kdist = np.sort(dist[:, -1])
    rows, best, by_q = [], None, {}
    for q in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        eps = float(np.quantile(kdist, q))
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
        n_clusters = len(set(labels) - {-1})
        noise = float(np.mean(labels == -1))
        mask = labels >= 0
        sil = float(silhouette_score(Z[mask], labels[mask])) if n_clusters >= 2 and mask.sum() > n_clusters else None
        largest = float(np.bincount(labels[mask]).max() / mask.sum()) if mask.any() else None
        row = {
            "eps_quantile": q,
            "eps": eps,
            "n_clusters": n_clusters,
            "noise_share": noise,
            "silhouette_non_noise": sil,
            "largest_cluster_share": largest,
        }
        rows.append(row)
        by_q[q] = {**row, "labels": labels}
        if sil is not None and noise <= 0.3 and (best is None or sil > best["silhouette_non_noise"]):
            best = {**row, "labels": labels}
    if best is not None:
        return pd.DataFrame(rows), {**best, "role": "segmentation"}
    flagged = [r for r in by_q.values() if r["noise_share"] > 0]
    pick = min(flagged, key=lambda r: abs(r["noise_share"] - OUTLIER_TARGET_SHARE)) if flagged else by_q[min(by_q)]
    return pd.DataFrame(rows), {**pick, "role": "outlier detection"}


def zone_resolution_table(trips: pd.DataFrame, resolutions: list[int], min_trips: int) -> pd.DataFrame:
    """For each H3 resolution: how many zones reach ``min_trips`` and what share of trips they cover."""
    rows = []
    for res in resolutions:
        counts = trips.groupby(f"pickup_h3_r{res}").size()
        eligible = counts[counts >= min_trips]
        rows.append(
            {
                "resolution": res,
                "zones_total": int(len(counts)),
                "zones_eligible": int(len(eligible)),
                "trip_coverage": float(eligible.sum() / counts.sum()),
                "median_trips_per_eligible_zone": float(eligible.median()) if len(eligible) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def choose_zone_resolution(table: pd.DataFrame, min_coverage: float = 0.9) -> dict:
    ok = table[table["trip_coverage"] >= min_coverage]
    res = int(ok["resolution"].max()) if len(ok) else int(table["resolution"].min())
    return {
        "resolution": res,
        "rule": f"finest resolution whose eligible zones still cover >= {min_coverage:.0%} of trips",
    }


def name_clusters(X: pd.DataFrame, labels: np.ndarray) -> tuple[dict[int, str], pd.DataFrame]:
    """Derive human-readable names from standardized centroid coordinates."""
    z = (X - X.mean()) / X.std(ddof=0)
    cz = z.groupby(labels).mean()
    names: dict[int, str] = {}
    for c, row in cz.iterrows():
        ranked = row.reindex(row.abs().sort_values(ascending=False).index)
        parts = [DESCRIPTORS[f][0 if v > 0 else 1] for f, v in ranked.items() if abs(v) >= MIN_DESCRIPTOR_Z]
        names[int(c)] = " · ".join(parts[:2]) if parts else "Typical mixed-use"
        depth = 2
        while list(names.values()).count(names[int(c)]) > 1 and depth < len(parts):
            depth += 1
            names[int(c)] = " · ".join(parts[:depth])
    return names, cz
