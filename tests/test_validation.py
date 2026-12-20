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
    with pytest.raises(ValidationError) as exc:
        validate_trip({**GOOD, **patch}, config)
    assert field in exc.value.errors


def test_missing_fields_reported_together(config):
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
    with pytest.raises(ValidationError) as exc:
        validate_trip({**GOOD, **patch}, config)
    assert field in exc.value.errors


@pytest.mark.parametrize("value", [3, "3", 3.0])
def test_whole_number_forms_are_accepted(config, value):
    assert validate_trip({**GOOD, "passenger_count": value, "vendor_id": "2"}, config).passenger_count == 3
