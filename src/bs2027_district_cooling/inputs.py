"""Dubai weather and the district cooling-load model (spec decision 7).

Weather: PVGIS TMY through Open Energy Lab, wet-bulb from Stull's fit.
Load: weather driver (dry-bulb above the indoor set point plus wet-bulb above the indoor
wet-bulb), plus a constant base, with the within-day swing scaled around each day's mean;
base and swing are calibrated to an annual and a daily load factor, then the profile is
scaled to the design peak.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import datetime as dt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from open_energy_lab.district_cooling import scale_to_peak, wet_bulb_stull
from open_energy_lab.weather import load_or_fetch_tmy_dataset

DUBAI_LATITUDE, DUBAI_LONGITUDE, DUBAI_TIMEZONE = 25.20, 55.27, "Asia/Dubai"
SUMMER_MONTHS = (6, 7, 8, 9)


@dataclass(frozen=True)
class Weather:
    """One TMY year on local clock hours 0..8759 (day d, hour h at index 24 d + h)."""

    dry_bulb_c: np.ndarray
    relative_humidity_pct: np.ndarray
    wet_bulb_c: np.ndarray
    month: np.ndarray
    hour: np.ndarray


def load_weather(cache_path: str | Path, allow_network: bool = False, year: int = 2027) -> Weather:
    """Dubai TMY rotated from UTC order to local clock hours starting 1 January 00:00.

    PVGIS months come from different years; ``year`` only sets the calendar for months
    and hours (no weekday is used).
    """

    data = load_or_fetch_tmy_dataset(
        DUBAI_LATITUDE, DUBAI_LONGITUDE, timezone_name=DUBAI_TIMEZONE,
        cache_path=cache_path, allow_network=allow_network,
    )
    shift = dt.datetime.fromisoformat(data.local_civil_step_labels[0]).hour
    dry_bulb = np.roll(np.asarray(data.field_series["dry_bulb_air_temperature_c"], float), shift)
    rh = np.roll(np.asarray(data.field_series["relative_humidity_pct"], float), shift)
    stamps = [dt.datetime(year, 1, 1) + dt.timedelta(hours=h) for h in range(dry_bulb.size)]
    return Weather(
        dry_bulb_c=dry_bulb,
        relative_humidity_pct=rh,
        wet_bulb_c=wet_bulb_stull(dry_bulb, rh),
        month=np.array([s.month for s in stamps]),
        hour=np.array([s.hour for s in stamps]),
    )


def cooling_driver(weather: Weather, indoor_c: float, indoor_rh_pct: float) -> np.ndarray:
    """Kelvin of dry-bulb above the indoor set point plus wet-bulb above the indoor wet-bulb."""

    indoor_wet_bulb = float(wet_bulb_stull(indoor_c, indoor_rh_pct))
    return np.clip(weather.dry_bulb_c - indoor_c, 0.0, None) + np.clip(
        weather.wet_bulb_c - indoor_wet_bulb, 0.0, None
    )


def shape_load(driver: np.ndarray, base: float, swing: float) -> np.ndarray:
    """(base + driver) with each day's deviations from its mean multiplied by ``swing``."""

    days = (base + driver).reshape(-1, 24)
    mean = days.mean(axis=1, keepdims=True)
    return (mean + swing * (days - mean)).ravel()


def load_factor(load: np.ndarray) -> float:
    return float(load.mean() / load.max())


def daily_load_factor(load: np.ndarray, month: np.ndarray, months=SUMMER_MONTHS) -> float:
    """Mean over the given months of (daily mean / daily peak)."""

    days = load[np.isin(month, months)].reshape(-1, 24)
    return float((days.mean(axis=1) / days.max(axis=1)).mean())


def calibrate_load(
    driver: np.ndarray, month: np.ndarray, annual_load_factor: float, summer_daily_load_factor: float
) -> tuple[float, float]:
    """Base (K, non-negative) and swing that hit both load factors; raises if they cannot be met."""

    base, swing = float(driver.mean()), 1.0
    for _ in range(100):
        swing = brentq(
            lambda k: daily_load_factor(shape_load(driver, base, k), month) - summer_daily_load_factor,
            1e-3, 5.0,
        )
        new_base = brentq(
            lambda b: load_factor(shape_load(driver, b, swing)) - annual_load_factor,
            0.0, 10.0 * driver.max(),
        )
        if abs(new_base - base) < 1e-9:
            break
        base = new_base
    else:
        raise RuntimeError("load calibration did not converge")
    if shape_load(driver, base, swing).min() < 0.0:
        raise ValueError("calibrated load goes negative")
    return base, swing


def cooling_load_rt(weather: Weather, config: dict, calibrated_on: Weather | None = None) -> np.ndarray:
    """Hourly district load in RT from the ``[load]`` table of the plant config.

    ``calibrated_on`` (default ``weather``) sets the base, swing and peak scaling; pass the TMY to load a
    warmer copy of it without normalising the extra heat away.
    """

    load = config["load"]
    ref = weather if calibrated_on is None else calibrated_on
    ref_driver = cooling_driver(ref, load["indoor_c"], load["indoor_rh_pct"])
    base, swing = calibrate_load(
        ref_driver, ref.month, load["annual_load_factor"], load["summer_daily_load_factor"]
    )
    if calibrated_on is None:
        return scale_to_peak(shape_load(ref_driver, base, swing), load["peak_rt"])
    scale = load["peak_rt"] / shape_load(ref_driver, base, swing).max()
    return scale * shape_load(cooling_driver(weather, load["indoor_c"], load["indoor_rh_pct"]), base, swing)


def warmer(weather: Weather, offset_c: float) -> Weather:
    """Dry-bulb raised by ``offset_c`` at constant dew point (same moisture); humidity and wet-bulb recomputed."""

    a, b = 17.625, 243.04  # Magnus, as in station.relative_humidity_pct
    gamma = np.log(weather.relative_humidity_pct / 100.0) + a * weather.dry_bulb_c / (b + weather.dry_bulb_c)
    dew_point = b * gamma / (a - gamma)
    dry_bulb = weather.dry_bulb_c + offset_c
    rh = 100.0 * np.exp(a * dew_point / (b + dew_point) - a * dry_bulb / (b + dry_bulb))
    return replace(weather, dry_bulb_c=dry_bulb, relative_humidity_pct=rh, wet_bulb_c=wet_bulb_stull(dry_bulb, rh))
