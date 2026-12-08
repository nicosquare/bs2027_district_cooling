import numpy as np
import pytest

from bs2027_district_cooling.station import (
    hourly_observations,
    isd_temperature_c,
    profile_by_hour,
    relative_humidity_pct,
    station_shaped,
)
from bs2027_district_cooling.inputs import Weather


def test_isd_field_parsing_and_quality() -> None:
    assert isd_temperature_c("+0324,1") == pytest.approx(32.4)
    assert isd_temperature_c("-0015,5") == pytest.approx(-1.5)
    assert np.isnan(isd_temperature_c("+9999,9")) and np.isnan(isd_temperature_c("+0324,3"))


def test_relative_humidity_is_100_at_saturation_and_drops_with_dry_air() -> None:
    assert relative_humidity_pct(30.0, 30.0) == pytest.approx(100.0)
    # Saturation pressures 2.339 kPa at 20 C and 7.384 kPa at 40 C (steam tables): 31.7 %.
    assert relative_humidity_pct(40.0, 20.0) == pytest.approx(31.7, abs=0.3)


def test_hourly_observations_keep_full_hour_metars_on_local_time() -> None:
    reports = [
        {"DATE": "2025-07-01T00:00:00", "REPORT_TYPE": "FM-15", "TMP": "+0320,1", "DEW": "+0250,1"},
        {"DATE": "2025-07-01T00:00:00", "REPORT_TYPE": "FM-12", "TMP": "+0324,1", "DEW": "+0254,1"},
        {"DATE": "2025-07-01T00:30:00", "REPORT_TYPE": "FM-15", "TMP": "+0320,1", "DEW": "+0250,1"},
        {"DATE": "2025-07-01T21:00:00", "REPORT_TYPE": "FM-15", "TMP": "+0300,1", "DEW": "+9999,9"},
        {"DATE": "2025-07-01T22:00:00", "REPORT_TYPE": "FM-15", "TMP": "+0300,1", "DEW": "+0260,1"},
    ]
    obs = hourly_observations(reports)
    np.testing.assert_array_equal(obs["hour"], [4, 2])
    assert (obs["wet_bulb_c"] < obs["dry_bulb_c"]).all()


def test_profile_by_hour() -> None:
    hour = np.repeat(np.arange(24), 2)
    profile = profile_by_hour(hour, hour.astype(float))
    np.testing.assert_allclose(profile["mean"], np.arange(24))
    assert (profile["count"] == 2).all()


def test_station_shaped_offsets_wet_bulb_by_hour_in_chosen_months_only() -> None:
    hour, month = np.tile(np.arange(24), 2), np.repeat([6, 7], 24)
    zeros = np.zeros(48)
    weather = Weather(zeros, zeros, np.full(48, 25.0), month, hour)
    shaped = station_shaped(weather, np.arange(24) / 10.0, months=(7,))
    np.testing.assert_allclose(shaped.wet_bulb_c[:24], 25.0)
    np.testing.assert_allclose(shaped.wet_bulb_c[24:], 25.0 + np.arange(24) / 10.0)
    np.testing.assert_allclose(weather.wet_bulb_c, 25.0)
