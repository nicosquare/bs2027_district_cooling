"""District-cooling plant: chiller group, chilled-water tank, auxiliaries, hourly replay.

The step is fixed at one hour, so RT and RT-h per step are the same number.
Equations and replay rules: examples/district_cooling/plant_walkthrough.ipynb (Model).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def eir_temperature_factor(
    wet_bulb_c, coeffs, chw_supply_c: float, approach_k: float
) -> np.ndarray:
    """EnergyPlus biquadratic EIR(T) curve with condenser inlet = wet-bulb + tower approach.

    ``coeffs`` are (a, b, c, d, e, f) of
    a + b*Tchw + c*Tchw**2 + d*Tcond + e*Tcond**2 + f*Tchw*Tcond (EnergyPlus
    Engineering Reference, electric chiller model based on condenser entering temperature).
    """

    a, b, c, d, e, f = coeffs
    tcond = np.asarray(wet_bulb_c, dtype=float) + approach_k
    tchw = chw_supply_c
    return a + b * tchw + c * tchw**2 + d * tcond + e * tcond**2 + f * tchw * tcond


def wet_bulb_stull(dry_bulb_c, relative_humidity_pct) -> np.ndarray:
    """Wet-bulb temperature (deg C) from dry-bulb (deg C) and relative humidity (%) at sea level.

    Stull (2011), J. Appl. Meteor. Climatol. 50, 2267-2269, doi:10.1175/JAMC-D-11-0143.1.
    Fitted for -20 to 50 deg C and 5 to 99 % RH (error about -1 to +0.65 K); inputs outside
    that fit range are still computed, so very dry hours carry a larger error.
    """

    t = np.asarray(dry_bulb_c, dtype=float)
    rh = np.asarray(relative_humidity_pct, dtype=float)
    if not (np.isfinite(t).all() and np.isfinite(rh).all()):
        raise ValueError("dry-bulb and relative humidity must be finite")
    if ((rh < 0.0) | (rh > 100.0)).any():
        raise ValueError("relative humidity must be within 0-100 %")
    return (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * rh**1.5 * np.arctan(0.023101 * rh)
        - 4.686035
    )


def scale_to_peak(profile_rt, peak_rt: float) -> np.ndarray:
    """Rescale a cooling-load profile so its maximum equals ``peak_rt``."""

    profile = np.asarray(profile_rt, dtype=float)
    if profile.max() <= 0.0:
        raise ValueError("profile must have a positive maximum")
    return profile * (peak_rt / profile.max())


@dataclass(frozen=True, slots=True)
class ChillerGroup:
    """Identical fixed-speed chillers, equally loaded when running.

    Electric kW of the running units = n * capacity * rated kW/RT * f(T) * g(PLR), with
    g a convex piecewise-linear curve through (plr_points, power_fraction), g(1) = 1.
    """

    units: int
    unit_capacity_rt: float
    rated_kw_per_rt: float
    plr_points: tuple[float, ...]
    power_fraction: tuple[float, ...]
    min_plr: float

    def __post_init__(self) -> None:
        if self.units < 1 or self.unit_capacity_rt <= 0.0 or self.rated_kw_per_rt <= 0.0:
            raise ValueError("units, unit_capacity_rt and rated_kw_per_rt must be positive")
        if not 0.0 <= self.min_plr <= 1.0:
            raise ValueError("min_plr must be in [0, 1]")
        x = np.asarray(self.plr_points, dtype=float)
        y = np.asarray(self.power_fraction, dtype=float)
        if x.shape != y.shape or x.size < 2 or np.any(np.diff(x) <= 0.0):
            raise ValueError("plr_points must be strictly increasing and match power_fraction")
        if x[0] > self.min_plr or not math.isclose(x[-1], 1.0) or not math.isclose(y[-1], 1.0):
            raise ValueError("part-load curve must cover [min_plr, 1] and end at (1, 1)")
        # Convexity keeps the later MILP formulation exact.
        if np.any(np.diff(np.diff(y) / np.diff(x)) < -1e-12):
            raise ValueError("part-load curve must be convex")

    def electric_kw(self, running: int, plr: float, temperature_factor: float) -> float:
        if running == 0:
            return 0.0
        g = float(np.interp(plr, self.plr_points, self.power_fraction))
        return running * self.unit_capacity_rt * self.rated_kw_per_rt * temperature_factor * g


@dataclass(frozen=True, slots=True)
class Tank:
    """Chilled-water storage as an energy state in RT-h with an hourly loss fraction.

    ``round_trip_efficiency`` is the share of charged cooling that can later be
    discharged (mixing across the thermocline); it is applied on charge. Charge
    limits refer to the chiller side.
    """

    capacity_rth: float
    max_charge_rt: float
    max_discharge_rt: float
    loss_per_hour: float
    soc_min: float = 0.0
    soc_max: float = 1.0
    round_trip_efficiency: float = 1.0

    def __post_init__(self) -> None:
        if self.capacity_rth <= 0.0 or self.max_charge_rt < 0.0 or self.max_discharge_rt < 0.0:
            raise ValueError("tank capacity must be positive and flow limits non-negative")
        if not 0.0 <= self.loss_per_hour < 1.0:
            raise ValueError("loss_per_hour must be in [0, 1)")
        if not 0.0 <= self.soc_min <= self.soc_max <= 1.0:
            raise ValueError("need 0 <= soc_min <= soc_max <= 1")
        if not 0.0 < self.round_trip_efficiency <= 1.0:
            raise ValueError("round_trip_efficiency must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class Auxiliaries:
    """Pumps and cooling towers: kW per RT produced plus a fixed base."""

    kw_per_rt: float
    base_kw: float


@dataclass(frozen=True, slots=True)
class Plant:
    chillers: ChillerGroup
    tank: Tank
    auxiliaries: Auxiliaries


@dataclass(frozen=True, slots=True)
class Replay:
    """Hourly replay trace. ``tank_rt`` > 0 charges; ``soc_rth`` is the end-of-hour state.

    Balance each hour: production - tank + unmet = load + bypass.
    """

    load_rt: np.ndarray
    production_rt: np.ndarray
    tank_rt: np.ndarray
    soc_rth: np.ndarray
    unmet_rt: np.ndarray
    bypass_rt: np.ndarray
    chillers_on: np.ndarray
    plr: np.ndarray
    chiller_kw: np.ndarray
    auxiliary_kw: np.ndarray

    @property
    def total_kw(self) -> np.ndarray:
        return self.chiller_kw + self.auxiliary_kw


def replay(
    plant: Plant,
    load_rt,
    temperature_factor,
    tank_rt,
    initial_soc_rth: float,
    chillers_on=None,
) -> Replay:
    """Apply requested tank flows (and optional staging) hour by hour.

    ``tank_rt`` is an array of requests or a policy ``tank_rt(t, soc_rth)`` called each hour
    with the stored cooling at the start of the hour (closed loop). A policy returns the tank
    request, or ``(request, chillers)``: then at least ``chillers`` units run, more if the
    measured load + charge needs them (the plan's staging, corrected for forecast error).
    A policy with an ``observe(t, kw)`` method is told each hour's metered plant kW (e.g. to
    track the billing-period peak for a demand charge).

    Requests are clipped to tank limits and to the load (no discharge beyond load).
    Without ``chillers_on`` the fewest units that cover load + charge run. When the
    chillers are short, charge is cut first and the rest is unmet. When production
    falls below the minimum part load, the excess charges the tank if it fits and is
    otherwise reported as bypass.
    """

    load = np.asarray(load_rt, dtype=float)
    factor = np.broadcast_to(np.asarray(temperature_factor, dtype=float), load.shape)
    policy = tank_rt if callable(tank_rt) else None
    request = None if policy else np.asarray(tank_rt, dtype=float)
    n_t = load.size
    if load.ndim != 1 or (request is not None and request.shape != load.shape):
        raise ValueError("load_rt and tank_rt must be 1-D arrays of the same length")
    if np.any(load < 0.0) or np.any(factor <= 0.0):
        raise ValueError("load must be non-negative and temperature_factor positive")
    staging = None
    if chillers_on is not None:
        staging = np.asarray(chillers_on, dtype=int)
        if staging.shape != load.shape or np.any(staging < 0) or np.any(staging > plant.chillers.units):
            raise ValueError("chillers_on must match load length and lie in [0, units]")

    c, k = plant.chillers, plant.tank
    s_min, s_max = k.soc_min * k.capacity_rth, k.soc_max * k.capacity_rth
    if not s_min - 1e-9 <= initial_soc_rth <= s_max + 1e-9:
        raise ValueError("initial_soc_rth must lie within the tank SOC bounds")

    out = {name: np.zeros(n_t) for name in ("production", "tank", "soc", "unmet", "bypass", "plr", "ckw", "akw")}
    running = np.zeros(n_t, dtype=int)
    soc = initial_soc_rth
    for t in range(n_t):
        planned = 0
        if policy:
            action = policy(t, soc)
            requested, planned = (float(action[0]), int(action[1])) if isinstance(action, tuple) else (float(action), 0)
        else:
            requested = request[t]
        kept = soc * (1.0 - k.loss_per_hour)
        charge_room = max(0.0, min(k.max_charge_rt, (s_max - kept) / k.round_trip_efficiency))
        q = min(max(requested, -min(k.max_discharge_rt, kept - s_min, load[t])), charge_room)
        need = load[t] + q
        fewest = min(c.units, math.ceil(need / c.unit_capacity_rt - 1e-9))
        n = int(staging[t]) if staging is not None else max(min(planned, c.units), fewest)
        prod = min(need, n * c.unit_capacity_rt)
        if prod < need and q > 0.0:
            q -= min(q, need - prod)
        unmet = load[t] + q - prod
        bypass = 0.0
        floor = n * c.unit_capacity_rt * c.min_plr
        if prod < floor:
            add = max(0.0, min(floor - prod, charge_room - q))
            q += add
            bypass = floor - prod - add
            prod = floor
        soc = kept + (k.round_trip_efficiency * q if q > 0.0 else q)
        plr = prod / (n * c.unit_capacity_rt) if n else 0.0
        out["production"][t], out["tank"][t], out["soc"][t] = prod, q, soc
        out["unmet"][t], out["bypass"][t], out["plr"][t] = unmet, bypass, plr
        out["ckw"][t] = c.electric_kw(n, plr, float(factor[t]))
        out["akw"][t] = plant.auxiliaries.kw_per_rt * prod + plant.auxiliaries.base_kw
        running[t] = n
        if policy is not None and hasattr(policy, "observe"):
            policy.observe(t, out["ckw"][t] + out["akw"][t])

    return Replay(
        load_rt=load,
        production_rt=out["production"],
        tank_rt=out["tank"],
        soc_rth=out["soc"],
        unmet_rt=out["unmet"],
        bypass_rt=out["bypass"],
        chillers_on=running,
        plr=out["plr"],
        chiller_kw=out["ckw"],
        auxiliary_kw=out["akw"],
    )
