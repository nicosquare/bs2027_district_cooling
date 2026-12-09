"""Net-load peak window (spec decision 10): Dubai demand minus Solar Park PV.

DEWA publishes no hourly load, so the daily demand shape is Qatar's August 2016 average day
(Bayram, Saffouri and Koc 2018, Figure 10(b) "Original Demand", read by eye to about
+-50 MW), scaled to DEWA's annual peak. PV output per kW comes from the same TMY as the load
(PVWatts model in pvlib). The 700 MW of concentrated solar has 5,907 MWh of heat storage, so
it is treated as dispatchable and not subtracted.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from open_energy_lab.weather import load_or_fetch_tmy_dataset

from .inputs import DUBAI_LATITUDE, DUBAI_LONGITUDE, DUBAI_TIMEZONE

# MW at 00:00, 01:00, ... 23:00.
QATAR_AUGUST_DEMAND_MW = np.array([
    6330, 6220, 6110, 6000, 5930, 5870, 5800, 5990, 6230, 6480, 6720, 6900,
    7000, 7090, 7140, 7090, 7010, 6930, 6880, 6980, 6920, 6850, 6710, 6540,
], dtype=float)


def demand_shape() -> np.ndarray:
    """Qatar's August day divided by its peak (1.0 at 14:00)."""

    return QATAR_AUGUST_DEMAND_MW / QATAR_AUGUST_DEMAND_MW.max()


def pv_kw_per_kw(cache_path: str | Path, tilt_deg: float, loss_fraction: float) -> np.ndarray:
    """AC output per kW of PV on local clock hours 0..8759, same order as ``load_weather``.

    Fixed panels facing south at ``tilt_deg``; PVWatts DC model (-0.4 %/K), SAPM cell
    temperature (open rack, glass/glass), ``loss_fraction`` for wiring, soiling and inverter.
    """

    import pandas as pd
    import pvlib

    data = load_or_fetch_tmy_dataset(DUBAI_LATITUDE, DUBAI_LONGITUDE, timezone_name=DUBAI_TIMEZONE, cache_path=cache_path)
    f = data.field_series
    times = pd.DatetimeIndex(data.timestamp_utc)
    solar = pvlib.solarposition.get_solarposition(times, DUBAI_LATITUDE, DUBAI_LONGITUDE)
    poa = pvlib.irradiance.get_total_irradiance(
        tilt_deg, 180.0, solar["apparent_zenith"], solar["azimuth"],
        np.asarray(f["direct_beam_irradiance_w_per_m2"], float),
        np.asarray(f["global_horizontal_irradiance_w_per_m2"], float),
        np.asarray(f["diffuse_horizontal_irradiance_w_per_m2"], float),
    )["poa_global"].fillna(0.0).to_numpy()
    params = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"]
    cell_c = pvlib.temperature.sapm_cell(poa, np.asarray(f["dry_bulb_air_temperature_c"], float), np.asarray(f["windspeed_10m_m_per_s"], float), **params)
    kw = np.clip(pvlib.pvsystem.pvwatts_dc(poa, cell_c, 1.0, -0.004) * (1.0 - loss_fraction), 0.0, 1.0)
    shift = dt.datetime.fromisoformat(data.local_civil_step_labels[0]).hour
    return np.roll(np.asarray(kw, float), shift)


def best_window(hourly_mw: np.ndarray, length_h: int) -> tuple[int, int]:
    """Start and end hour of the ``length_h`` consecutive hours with the highest mean (no wrap)."""

    means = [hourly_mw[s:s + length_h].mean() for s in range(24 - length_h + 1)]
    start = int(np.argmax(means))
    return start, start + length_h
