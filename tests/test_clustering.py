"""Clustering utilities on SYNTHETIC zone profiles (test-only)."""
import numpy as np
import pandas as pd

from src.geospatial.clustering import (CLUSTER_FEATURES, choose_k, choose_zone_resolution, dbscan_sweep,
                                       name_clusters)


def _profiles(seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(0, 1, (90, len(CLUSTER_FEATURES))), columns=CLUSTER_FEATURES)
    labels = np.repeat([0, 1, 2], 30)
    X.loc[labels == 1, "log_median_distance_km"] += 4      # long trips
    X.loc[labels == 1, "median_speed_kmh"] += 4            # fast
    X.loc[labels == 2, "night_share"] += 4                 # nightlife
    return X, labels


def test_names_derive_from_data():
    X, labels = _profiles()
    names, cz = name_clusters(X, labels)
    assert "Long-distance" in names[1] and "Fast-flow" in names[1]
    assert names[2].startswith("Nightlife")
    assert len(set(names.values())) == 3


def test_names_follow_feature_changes():
    X, labels = _profiles()
    X2 = X.copy()
    X2.loc[labels == 2, "night_share"] -= 8                # now strongly daytime
    names, _ = name_clusters(X2, labels)
    assert names[2].startswith("Daytime")


def test_choose_k_respects_stability_and_size():
    sweep = pd.DataFrame({"k": [3, 4, 5], "silhouette": [0.30, 0.45, 0.50],
                          "stability_ari_mean": [0.95, 0.90, 0.60], "smallest_cluster_share": [0.2, 0.1, 0.1]})
    choice = choose_k(sweep)
    assert choice["k"] == 4 and not choice["fallback_used"]
    weak = sweep.assign(stability_ari_mean=0.5)
    assert choose_k(weak) == {**choose_k(weak), "k": 5, "fallback_used": True}


def test_dbscan_outlier_fallback_flags_some_zones():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(200, 4))
    table, best = dbscan_sweep(Z, min_samples=8)
    assert best["role"] in {"segmentation", "outlier detection"}
    if best["role"] == "outlier detection":
        assert 0 < best["noise_share"] < 0.3
    assert len(best["labels"]) == 200 and len(table) == 6


def test_zone_resolution_rule():
    table = pd.DataFrame({"resolution": [7, 8, 9], "trip_coverage": [0.99, 0.93, 0.80]})
    assert choose_zone_resolution(table, 0.9)["resolution"] == 8
    assert choose_zone_resolution(table, 0.995)["resolution"] == 7
