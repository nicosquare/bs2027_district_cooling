import numpy as np
import pytest

from open_energy_lab.district_cooling import eir_temperature_factor, wet_bulb_stull
from bs2027_district_cooling.inputs import (
    Weather,
    calibrate_load,
    cooling_driver,
    daily_load_factor,
    load_factor,
    shape_load,
)
from bs2027_district_cooling.plant import annual_check, build_plant, load_config, temperature_factor


def synthetic_weather(days: int = 365) -> Weather:
    """Warm year: seasonal and daily sine on dry-bulb, constant 50 % humidity."""

    hours = np.arange(24 * days)
    day = hours // 24
    dry = 30.0 + 8.0 * np.sin(2 * np.pi * (day - 110) / 365) + 6.0 * np.sin(2 * np.pi * (hours % 24 - 9) / 24)
    rh = np.full(hours.size, 50.0)
    month = np.minimum(day // 31 + 1, 12)
    return Weather(dry, rh, wet_bulb_stull(dry, rh), month, hours % 24)


def test_shape_load_keeps_daily_means_and_scales_the_swing() -> None:
    driver = np.tile(np.arange(24.0), 2)
    shaped = shape_load(driver, base=1.0, swing=0.5)
    np.testing.assert_allclose(shaped.reshape(2, 24).mean(axis=1), [12.5, 12.5])
    assert np.ptp(shaped[:24]) == pytest.approx(0.5 * 23.0)


def test_cooling_driver_is_zero_at_indoor_conditions() -> None:
    dry, rh = np.array([24.0, 34.0]), np.array([50.0, 50.0])
    w = Weather(dry, rh, wet_bulb_stull(dry, rh), np.ones(2), np.zeros(2))
    driver = cooling_driver(w, indoor_c=24.0, indoor_rh_pct=50.0)
    assert driver[0] == 0.0 and driver[1] > 10.0


def test_calibration_hits_both_load_factors() -> None:
    w = synthetic_weather()
    driver = cooling_driver(w, 24.0, 50.0)
    base, swing = calibrate_load(driver, w.month, 0.6, 0.9)
    load = shape_load(driver, base, swing)
    assert load_factor(load) == pytest.approx(0.6, abs=1e-6)
    assert daily_load_factor(load, w.month) == pytest.approx(0.9, abs=1e-6)
    assert base >= 0.0 and load.min() >= 0.0


def test_config_builds_a_valid_plant_and_curve_is_one_at_rating() -> None:
    config = load_config()
    plant = build_plant(config)
    assert plant.chillers.units * plant.chillers.unit_capacity_rt >= config["load"]["peak_rt"]
    no_storage = build_plant(config, storage=False)
    assert no_storage.tank.max_charge_rt == 0.0 and no_storage.tank.max_discharge_rt == 0.0
    assert plant.tank.round_trip_efficiency == config["tank"]["round_trip_efficiency"] < 1.0
    # Reference point of the EnergyPlus curve: 6.67 C chilled water, 29.44 C condenser inlet.
    factor = eir_temperature_factor(29.44, tuple(config["chillers"]["eir_ft"]), 6.67, 0.0)
    assert factor == pytest.approx(1.0, abs=1e-3)


def test_annual_check_balances_and_reports_the_gap() -> None:
    config = load_config()
    config["load"] = {**config["load"], "annual_load_factor": 0.6, "summer_daily_load_factor": 0.9}
    out = annual_check(synthetic_weather(), config)
    assert out["unmet_rth"] == 0.0
    assert out["produced_rth"] == pytest.approx(out["load_rth"] + out["bypass_rth"])
    assert out["gap_kwh_per_rth"] == pytest.approx(out["plant_kw_per_rt"] - 0.81)


def test_clamped_factor_matches_inside_the_fitted_range_and_caps_outside() -> None:
    config = load_config()
    config["temperatures"] = {**config["temperatures"], "chw_supply_c": 6.67}
    dry, rh = np.array([25.0, 46.0]), np.array([50.0, 60.0])  # mild hour, then condenser water > 29.44 C
    w = Weather(dry, rh, wet_bulb_stull(dry, rh), np.ones(2), np.zeros(2))
    extrapolated, clamped = temperature_factor(w, config), temperature_factor(w, config, clamp=True)
    assert clamped[0] == pytest.approx(extrapolated[0])
    assert clamped[1] == pytest.approx(1.0, abs=1e-3)
    assert clamped[1] < extrapolated[1]
