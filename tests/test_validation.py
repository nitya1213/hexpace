"""!
@file tests/test_validation.py
@brief Trip request validation: valid requests pass, each invalid field is reported, counts are never truncated.

@author nitya
"""

import pytest

from app.services.validation import ValidationError, validate_trip

GOOD = {
    "pickup_lat": 40.758,
    "pickup_lon": -73.9855,
    "dropoff_lat": 40.7484,
    "dropoff_lon": -73.9857,
    "pickup_datetime": "2016-06-15T08:30",
    "passenger_count": 2,
    "vendor_id": 1,
}


def test_valid_request(config):
    """!
    @brief A valid request (Times Square to the Empire State Building) becomes a `TripRequest` of about 1.07 km.
    @param config Project configuration fixture.
    @return None.
    @throws AssertionError If the passenger count or distance differs.
    """
    req = validate_trip(GOOD, config)
    assert req.passenger_count == 2 and req.distance_km == pytest.approx(1.07, abs=0.05)


@pytest.mark.parametrize(
    "patch,field",
    [
        ({"pickup_lat": 51.5}, "pickup_lat"),
        ({"dropoff_lon": "abc"}, "dropoff_lon"),
        ({"pickup_lon": "nan"}, "pickup_lon"),
        ({"pickup_datetime": "15/06/2016"}, "pickup_datetime"),
        ({"passenger_count": 9}, "passenger_count"),
        ({"vendor_id": 3}, "vendor_id"),
        ({"dropoff_lat": 40.758, "dropoff_lon": -73.9855}, "dropoff_lat"),
    ],
)
def test_invalid_requests(config, patch, field):
    """!
    @brief Each kind of invalid input raises `ValidationError` naming the right field.

    Covers out-of-area, non-numeric and NaN coordinates, a wrong date format, too many passengers,
    an unknown vendor and identical pickup and drop-off points.
    @param config Project configuration fixture.
    @param patch Fields that override `GOOD`.
    @param field Field expected in the errors.
    @return None.
    @throws AssertionError If `field` is not reported, or (via `pytest.raises`) no `ValidationError` is raised.
    """
    with pytest.raises(ValidationError) as exc:
        validate_trip({**GOOD, **patch}, config)
    assert field in exc.value.errors


def test_missing_fields_reported_together(config):
    """!
    @brief An empty body reports all required fields (coordinates and pickup time) in one error.
    @param config Project configuration fixture.
    @return None.
    @throws AssertionError If a required field is missing from the errors, or no `ValidationError` is raised.
    """
    with pytest.raises(ValidationError) as exc:
        validate_trip({}, config)
    assert {"pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon", "pickup_datetime"} <= set(exc.value.errors)


@pytest.mark.parametrize(
    "patch,field",
    [
        ({"passenger_count": 2.9}, "passenger_count"),
        ({"passenger_count": "2.9"}, "passenger_count"),
        ({"passenger_count": True}, "passenger_count"),
        ({"vendor_id": True}, "vendor_id"),
        ({"vendor_id": 1.5}, "vendor_id"),
    ],
)
def test_non_integer_counts_are_rejected_not_truncated(config, patch, field):
    """!
    @brief Fractional numbers, fractional strings and booleans are rejected for counts, not truncated.
    @param config Project configuration fixture.
    @param patch Fields that override `GOOD`.
    @param field Field expected in the errors.
    @return None.
    @throws AssertionError If `field` is not reported, or no `ValidationError` is raised.
    """
    with pytest.raises(ValidationError) as exc:
        validate_trip({**GOOD, **patch}, config)
    assert field in exc.value.errors


@pytest.mark.parametrize("value", [3, "3", 3.0])
def test_whole_number_forms_are_accepted(config, value):
    """!
    @brief Whole numbers given as int, string or integral float are accepted (here with `vendor_id` as the string "2").
    @param config Project configuration fixture.
    @param value Passenger count in one of the accepted forms.
    @return None.
    @throws AssertionError If the parsed passenger count is not 3.
    @throws ValidationError If the request is rejected.
    """
    assert validate_trip({**GOOD, "passenger_count": value, "vendor_id": "2"}, config).passenger_count == 3
