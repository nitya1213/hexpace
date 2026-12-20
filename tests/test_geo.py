"""!
@file tests/test_geo.py
@brief Geometry helpers: haversine and grid distance, bearing, and H3 cell conversions.

@author nitya
"""

import numpy as np
import pytest

from src.features.geo import (
    bearing_deg,
    cell_to_str,
    grid_distance_km,
    haversine_km,
    latlng_to_cells,
    parent_cells,
    str_to_cell,
)

TIMES_SQ = (40.7580, -73.9855)
JFK = (40.6413, -73.7781)


def test_haversine_known_distance():
    """!
    @brief Haversine distance from Times Square to JFK is about 21.7 km (within 0.5 km).
    @return None.
    @throws AssertionError If the distance is outside that range.
    """
    # Times Square to JFK is roughly 21.7 km great-circle.
    assert haversine_km(*TIMES_SQ, *JFK) == pytest.approx(21.7, abs=0.5)


def test_haversine_zero_and_symmetric():
    """!
    @brief Haversine distance is zero from a point to itself and the same in both directions.
    @return None.
    @throws AssertionError If either property fails.
    """
    assert haversine_km(*TIMES_SQ, *TIMES_SQ) == pytest.approx(0.0)
    assert haversine_km(*TIMES_SQ, *JFK) == pytest.approx(haversine_km(*JFK, *TIMES_SQ))


def test_haversine_vectorised():
    """!
    @brief `haversine_km` accepts arrays and returns one distance per pair.
    @return None.
    @throws AssertionError If the output shape is wrong or the two reversed pairs differ.
    """
    lat = np.array([TIMES_SQ[0], JFK[0]])
    lon = np.array([TIMES_SQ[1], JFK[1]])
    out = haversine_km(lat, lon, lat[::-1], lon[::-1])
    assert out.shape == (2,) and np.allclose(out[0], out[1])


@pytest.mark.parametrize("dlat,dlon,expected", [(0.01, 0, 0), (0, 0.01, 90), (-0.01, 0, 180), (0, -0.01, 270)])
def test_bearing_cardinal_directions(dlat, dlon, expected):
    """!
    @brief `bearing_deg` gives 0, 90, 180 and 270 degrees for moves north, east, south and west.
    @param dlat Latitude offset of the destination (degrees).
    @param dlon Longitude offset of the destination (degrees).
    @param expected Expected bearing in degrees.
    @return None.
    @throws AssertionError If the bearing is more than 0.5 degrees off.
    """
    lat, lon = TIMES_SQ
    assert bearing_deg(lat, lon, lat + dlat, lon + dlon) == pytest.approx(expected, abs=0.5)


def test_grid_distance_at_least_straight_line():
    """!
    @brief Rotated-grid (L1) distance lies between the straight-line distance and sqrt(2) times it.

    Checked on 100 random Manhattan pairs with a 2% tolerance for the planar approximation.
    @return None.
    @throws AssertionError If any grid distance falls outside those bounds.
    """
    rng = np.random.default_rng(1)
    lat1, lat2 = rng.uniform(40.70, 40.80, (2, 100))
    lon1, lon2 = rng.uniform(-74.01, -73.93, (2, 100))
    grid = grid_distance_km(lat1, lon1, lat2, lon2, rotation_deg=29.0)
    straight = haversine_km(lat1, lon1, lat2, lon2)
    # L1 distance >= L2 distance (small tolerance for the planar approximation).
    assert np.all(grid >= straight * 0.98)
    assert np.all(grid <= straight * np.sqrt(2) * 1.02)


def test_h3_parent_consistency_and_roundtrip():
    """!
    @brief Parents of resolution-9 cells equal direct resolution-7 cells, and cell/string conversion round-trips.
    @return None.
    @throws AssertionError If parent cells differ or a round-trip changes the cell.
    """
    lat, lon = np.array([TIMES_SQ[0], JFK[0]]), np.array([TIMES_SQ[1], JFK[1]])
    fine = latlng_to_cells(lat, lon, 9)
    assert np.array_equal(parent_cells(fine, 7), latlng_to_cells(lat, lon, 7))
    for cell in fine:
        assert str_to_cell(cell_to_str(int(cell))) == int(cell)
