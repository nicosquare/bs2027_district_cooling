"""Plant from configs/plant.toml and the annual no-storage calibration check (spec decision 6)."""

from __future__ import annotations

from pathlib import Path
import tomllib

import numpy as np

from open_energy_lab.district_cooling import (
    Auxiliaries,
    ChillerGroup,
    Plant,
    Tank,
    eir_temperature_factor,
    replay,
    summary,
)

from .inputs import Weather, cooling_load_rt

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "plant.toml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def build_plant(config: dict, storage: bool = True) -> Plant:
    """Plant from the config; ``storage=False`` gives a tank that can neither charge nor discharge."""

    c, a = config["chillers"], config["auxiliaries"]
    tank = config["tank"]
    if not storage:
        tank = {**tank, "max_charge_rt": 0.0, "max_discharge_rt": 0.0}
    return Plant(
        chillers=ChillerGroup(
            units=c["units"], unit_capacity_rt=c["unit_capacity_rt"],
            rated_kw_per_rt=c["rated_kw_per_rt"], plr_points=tuple(c["plr_points"]),
            power_fraction=tuple(c["power_fraction"]), min_plr=c["min_plr"],
        ),
        tank=Tank(
            capacity_rth=tank["capacity_rth"], max_charge_rt=tank["max_charge_rt"],
            max_discharge_rt=tank["max_discharge_rt"], loss_per_hour=tank["loss_per_hour"],
            soc_min=tank["soc_min"], soc_max=tank["soc_max"],
            round_trip_efficiency=tank["round_trip_efficiency"],
        ),
        auxiliaries=Auxiliaries(kw_per_rt=a["kw_per_rt"], base_kw=a["base_kw"]),
    )


def temperature_factor(weather: Weather, config: dict, clamp: bool = False) -> np.ndarray:
    """EIR(T) per hour; ``clamp=True`` holds inputs inside the curve's fitted range, as EnergyPlus does."""

    t, c = config["temperatures"], config["chillers"]
    chw, wet_bulb = t["chw_supply_c"], weather.wet_bulb_c
    if clamp:
        chw = float(np.clip(chw, *c["eir_ft_chw_range_c"]))
        lo, hi = c["eir_ft_condenser_range_c"]
        wet_bulb = np.clip(wet_bulb + t["approach_k"], lo, hi) - t["approach_k"]
    return eir_temperature_factor(wet_bulb, tuple(c["eir_ft"]), chw, t["approach_k"])


def annual_check(weather: Weather, config: dict) -> dict:
    """One TMY year without storage: plant kWh per RT-h against the Tabreed fleet figure.

    Reports the gap; nothing is tuned to close it.
    """

    plant = build_plant(config, storage=False)
    load = cooling_load_rt(weather, config)
    trace = replay(plant, load, temperature_factor(weather, config), np.zeros_like(load), 0.0)
    out = summary(trace, config["tariff"]["flat_aed_per_kwh"], plant.tank)
    produced = float(trace.production_rt.sum())
    target = config["calibration"]["target_kwh_per_rth"]
    out.update(
        load_rth=float(load.sum()),
        produced_rth=produced,
        full_load_hours=float(load.sum() / load.max()),
        auxiliary_kwh_per_rth=float(trace.auxiliary_kw.sum() / produced),
        target_kwh_per_rth=target,
        gap_kwh_per_rth=out["plant_kw_per_rt"] - target,
        base_kw_to_close_gap=(target - out["plant_kw_per_rt"]) * produced / load.size,
    )
    return out
