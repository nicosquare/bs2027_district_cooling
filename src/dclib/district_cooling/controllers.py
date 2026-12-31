"""Tank controllers for the district-cooling plant: rule-based family, perfect-forecast MILP and
MPC (the same MILP on a receding horizon with load forecasts).

Every controller returns tank requests (an array, or a policy ``(t, soc_rth) -> RT``) and,
for the MILP, chiller staging; ``replay`` applies them, so all controllers are scored by
the same plant code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import time

import numpy as np

from .plant import Plant

# A policy maps (hour, stored cooling) to a tank request, or to (request, chillers to run).
Policy = Callable[[int, float], "float | tuple[float, int]"]


def _in_hours(hour_of_day, hours: Iterable[int]) -> np.ndarray:
    return np.isin(np.asarray(hour_of_day, dtype=int), list(hours))


def time_only(hour_of_day, charge_hours: Iterable[int], discharge_hours: Iterable[int], rate_rt: float) -> np.ndarray:
    """RB-T: charge at ``rate_rt`` in the charge hours, discharge at it in the discharge hours.

    No SOC logic; the replay stops charging when full and discharging when empty.
    """

    charge, discharge = _in_hours(hour_of_day, charge_hours), _in_hours(hour_of_day, discharge_hours)
    return np.where(charge, rate_rt, np.where(discharge, -rate_rt, 0.0))


def time_soc(
    hour_of_day,
    load_rt,
    charge_hours: Iterable[int],
    discharge_hours: Iterable[int],
    rate_rt: float,
    soc_floor_rth: float = 0.0,
    production_ceiling_rt: float = np.inf,
) -> Policy:
    """RB-TS (main industrial baseline): charge in the charge hours until full, discharge in
    the discharge hours while stored cooling is above ``soc_floor_rth``.

    ``production_ceiling_rt`` keeps load + charge below a ceiling, so night charging does
    not set a new electric peak.
    """

    charge, discharge = _in_hours(hour_of_day, charge_hours), _in_hours(hour_of_day, discharge_hours)
    load = np.asarray(load_rt, dtype=float)

    def policy(t: int, soc_rth: float) -> float:
        if charge[t]:
            return max(0.0, min(rate_rt, production_ceiling_rt - load[t]))
        if discharge[t]:
            return -max(0.0, min(rate_rt, soc_rth - soc_floor_rth))
        return 0.0

    return policy


def load_limiting(load_rt, setpoint_rt: float, rate_rt: float) -> np.ndarray:
    """RB-L: chillers aim at ``setpoint_rt``; the tank discharges the load above it and
    charges with the room below it."""

    return np.clip(setpoint_rt - np.asarray(load_rt, dtype=float), -rate_rt, rate_rt)


def price_threshold(price, charge_below: float, discharge_above: float, rate_rt: float) -> np.ndarray:
    """RB-P: charge when the price is at or below one level, discharge at or above another."""

    if charge_below >= discharge_above:
        raise ValueError("charge_below must be lower than discharge_above")
    p = np.asarray(price, dtype=float)
    return np.where(p <= charge_below, rate_rt, np.where(p >= discharge_above, -rate_rt, 0.0))


@dataclass(frozen=True, slots=True)
class Schedule:
    """MILP decisions to hand to ``replay`` (``tank_rt``, ``chillers_on``) and its own view."""

    tank_rt: np.ndarray
    chillers_on: np.ndarray
    production_rt: np.ndarray
    soc_rth: np.ndarray
    total_kw: np.ndarray
    unmet_rt: np.ndarray
    cap_excess_kw: np.ndarray
    objective: float
    status: str
    solve_seconds: float
    best_bound: float = float("nan")  # solver's lower bound on the objective when it stopped
    mip_gap: float = float("nan")  # (objective - best_bound) / |objective|; below mip_rel_gap unless time-limited


def perfect_forecast(
    plant: Plant,
    load_rt,
    temperature_factor,
    price_per_kwh,
    initial_soc_rth: float,
    *,
    final_soc_rth: float | None = None,
    demand_charge_per_kw: float = 0.0,
    billing_period=None,
    demand_charges=None,
    peak_floor_kw=None,
    power_cap_kw=None,
    penalty_per_rth: float = 1e3,
    penalty_per_kw: float = 1e3,
    threads: int = 1,
    mip_rel_gap: float = 1e-3,
    time_limit_s: float | None = None,
) -> Schedule:
    """Cost-optimal staging and tank flows with load, weather and prices known in advance.

    Minimises energy cost + ``demand_charge_per_kw`` x the peak kW of each billing period
    + for each ``(rate, period)`` in ``demand_charges``, rate x the peak kW of each of its periods
    (period -1: hour not billed by that charge, e.g. a peak-window charge). Charges are numbered
    0 (the ``demand_charge_per_kw`` one) then 1, 2, ...; ``peak_floor_kw`` maps
    ``(charge, period)`` to kW already metered, so only a higher peak costs more.
    + penalties on unmet cooling and on kW above ``power_cap_kw`` (DR caps; ``inf`` or
    ``nan`` where there is no cap). Chiller power is exact for the replay's model: with
    ``n`` equally loaded units, ``n C k f g(P / nC)`` is the perspective of the convex
    part-load curve ``g``, i.e. linear cuts ``k f (a_j C n + b_j P)`` per segment ``j``.
    Charge and discharge are separate so the round-trip efficiency applies on charge.
    The stored cooling at the end is at least ``final_soc_rth`` (default: the initial).
    """

    import pyomo.environ as pyo
    from pyomo.contrib.appsi.solvers import Highs

    if not 1 <= threads <= 10:
        raise ValueError("threads must be in [1, 10] (shared-server limit)")
    load = np.asarray(load_rt, dtype=float)
    n_t = load.size
    factor = np.broadcast_to(np.asarray(temperature_factor, dtype=float), load.shape)
    price = np.broadcast_to(np.asarray(price_per_kwh, dtype=float), load.shape)
    period = np.zeros(n_t, dtype=int) if billing_period is None else np.asarray(billing_period, dtype=int)
    cap = np.full(n_t, np.inf) if power_cap_kw is None else np.broadcast_to(np.asarray(power_cap_kw, dtype=float), load.shape)
    if load.ndim != 1 or period.shape != load.shape:
        raise ValueError("load_rt and billing_period must be 1-D arrays of the same length")

    c, k, a = plant.chillers, plant.tank, plant.auxiliaries
    x, g = np.asarray(c.plr_points, dtype=float), np.asarray(c.power_fraction, dtype=float)
    slopes = np.diff(g) / np.diff(x)
    cuts = list(zip(g[:-1] - slopes * x[:-1], slopes))
    s_min, s_max = k.soc_min * k.capacity_rth, k.soc_max * k.capacity_rth
    final = initial_soc_rth if final_soc_rth is None else final_soc_rth
    capped = [t for t in range(n_t) if np.isfinite(cap[t])]
    charges = [(demand_charge_per_kw, period)] + [
        (float(r), np.broadcast_to(np.asarray(p, dtype=int), load.shape)) for r, p in (demand_charges or [])
    ]
    billed = [(i, int(p)) for i, (_, per) in enumerate(charges) for p in sorted(set(per.tolist()) - {-1})]

    m = pyo.ConcreteModel()
    T = range(n_t)
    m.n = pyo.Var(T, domain=pyo.NonNegativeIntegers, bounds=(0, c.units))
    m.p = pyo.Var(T, domain=pyo.NonNegativeReals)
    m.ch = pyo.Var(T, domain=pyo.NonNegativeReals, bounds=(0, k.max_charge_rt))
    m.dis = pyo.Var(T, domain=pyo.NonNegativeReals, bounds=lambda _, t: (0, min(k.max_discharge_rt, load[t])))
    m.byp = pyo.Var(T, domain=pyo.NonNegativeReals)
    m.unmet = pyo.Var(T, domain=pyo.NonNegativeReals)
    m.soc = pyo.Var(T, bounds=(s_min, s_max))
    m.ckw = pyo.Var(T, domain=pyo.NonNegativeReals)
    m.excess = pyo.Var(capped, domain=pyo.NonNegativeReals)
    floor = peak_floor_kw or {}
    m.peak = pyo.Var(billed, domain=pyo.NonNegativeReals, bounds=lambda _, i, p: (floor.get((i, p), 0.0), None))

    def kw(t):
        return m.ckw[t] + a.kw_per_rt * m.p[t] + a.base_kw

    m.balance = pyo.Constraint(T, rule=lambda m, t: m.p[t] + m.unmet[t] == load[t] + m.ch[t] - m.dis[t] + m.byp[t])
    m.p_max = pyo.Constraint(T, rule=lambda m, t: m.p[t] <= c.unit_capacity_rt * m.n[t])
    m.p_min = pyo.Constraint(T, rule=lambda m, t: m.p[t] >= c.min_plr * c.unit_capacity_rt * m.n[t])
    m.curve = pyo.Constraint(
        T, range(len(cuts)),
        rule=lambda m, t, j: m.ckw[t] >= c.rated_kw_per_rt * factor[t]
        * (cuts[j][0] * c.unit_capacity_rt * m.n[t] + cuts[j][1] * m.p[t]),
    )
    m.store = pyo.Constraint(
        T,
        rule=lambda m, t: m.soc[t] == (1.0 - k.loss_per_hour) * (initial_soc_rth if t == 0 else m.soc[t - 1])
        + k.round_trip_efficiency * m.ch[t] - m.dis[t],
    )
    m.final = pyo.Constraint(expr=m.soc[n_t - 1] >= final)
    m.peak_def = pyo.Constraint(
        [(i, t) for i, (_, per) in enumerate(charges) for t in T if per[t] != -1],
        rule=lambda m, i, t: m.peak[i, int(charges[i][1][t])] >= kw(t),
    )
    m.cap = pyo.Constraint(capped, rule=lambda m, t: kw(t) <= cap[t] + m.excess[t])
    m.cost = pyo.Objective(
        expr=sum(price[t] * kw(t) + penalty_per_rth * m.unmet[t] for t in T)
        + sum(charges[i][0] * m.peak[i, p] for i, p in billed)
        + penalty_per_kw * sum(m.excess[t] for t in capped),
        sense=pyo.minimize,
    )

    solver = Highs()
    solver.config.load_solution = False
    options = {"threads": threads, "mip_rel_gap": mip_rel_gap}
    if time_limit_s is not None:
        solver.config.time_limit = time_limit_s
    solver.highs_options.update(options)
    start = time.perf_counter()
    result = solver.solve(m)
    seconds = time.perf_counter() - start
    status = str(result.termination_condition).split(".")[-1]
    if result.best_feasible_objective is None:
        raise RuntimeError(f"no feasible schedule found (termination: {status})")
    result.solution_loader.load_vars()

    def values(var, index=T):
        return np.array([pyo.value(var[t]) for t in index], dtype=float)

    ckw = values(m.ckw)
    objective = float(pyo.value(m.cost))
    bound = result.best_objective_bound
    bound = float("nan") if bound is None else float(bound)
    gap = (objective - bound) / abs(objective) if objective else 0.0
    excess = np.zeros(n_t)
    excess[capped] = values(m.excess, capped)
    return Schedule(
        tank_rt=values(m.ch) - values(m.dis),
        chillers_on=np.rint(values(m.n)).astype(int),
        production_rt=values(m.p),
        soc_rth=values(m.soc),
        total_kw=ckw + a.kw_per_rt * values(m.p) + a.base_kw,
        unmet_rt=values(m.unmet),
        cap_excess_kw=excess,
        objective=objective,
        status=status,
        solve_seconds=seconds,
        best_bound=bound,
        mip_gap=gap,
    )


def forecast_error(
    n_issues: int, horizon_h: int, sigma_at_24h: float, rho: float = 0.95, seed: int = 0
) -> np.ndarray:
    """Multiplicative load-forecast errors, one row per forecast issue time, one column per lead.

    Each row is a fresh AR(1) path over the lead time, ``e_k = rho e_(k-1) + w_k`` with
    ``e_(-1) = 0``, so the error grows with lead time: about ``w``'s std at lead 0 and
    ``sigma_at_24h`` at lead 23 (24 hours ahead). The forecast is ``load x (1 + e)``.
    """

    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must be in [0, 1)")
    if sigma_at_24h < 0.0:
        raise ValueError("sigma_at_24h must be non-negative")
    # Var(e_23) = s^2 (1 - rho^48) / (1 - rho^2); pick s so that its std is sigma_at_24h.
    step = sigma_at_24h * np.sqrt((1.0 - rho**2) / (1.0 - rho**48)) if rho > 0.0 else sigma_at_24h
    shocks = np.random.default_rng(seed).normal(0.0, step, size=(n_issues, horizon_h))
    errors = np.empty_like(shocks)
    errors[:, 0] = shocks[:, 0]
    for k in range(1, horizon_h):
        errors[:, k] = rho * errors[:, k - 1] + shocks[:, k]
    return errors


def mpc(
    plant: Plant,
    load_rt,
    temperature_factor,
    price_per_kwh,
    *,
    horizon_h: int = 48,
    load_error=None,
    demand_charge_per_kw: float = 0.0,
    billing_period=None,
    demand_charges=None,
    power_cap_kw=None,
    cap_margin_kw: float = 0.0,
    penalty_per_rth: float = 1e3,
    penalty_per_kw: float = 1e3,
    threads: int = 1,
    mip_rel_gap: float = 1e-3,
    time_limit_s: float | None = None,
) -> Policy:
    """MPC policy for ``replay``: each hour, solve ``perfect_forecast`` from the current stored
    cooling over the next ``horizon_h`` hours (cut at the end of the data) and apply the first
    hour's tank flow and chiller count (``replay`` adds units if the measured load needs them).

    The load seen by the controller is ``load_rt x (1 + load_error[t, lead])`` (``None``: exact);
    weather and prices are taken as known (tariffs are published). The tank may end the horizon
    at any level. ``cap_margin_kw`` plans to ``power_cap_kw - cap_margin_kw`` to absorb forecast
    error; ``replay`` then scores the true load. With demand charges (as in ``perfect_forecast``),
    each plan pays only for raising a billing period's metered peak so far (``replay`` reports the metered kW through
    ``policy.observe``). ``time_limit_s`` caps each hourly solve; the best plan found by then is applied.
    Solve times are kept in ``policy.solve_seconds``.
    """

    load = np.asarray(load_rt, dtype=float)
    n_t = load.size
    factor = np.broadcast_to(np.asarray(temperature_factor, dtype=float), load.shape)
    price = np.broadcast_to(np.asarray(price_per_kwh, dtype=float), load.shape)
    cap = None if power_cap_kw is None else np.broadcast_to(np.asarray(power_cap_kw, dtype=float), load.shape) - cap_margin_kw
    if load_error is not None:
        load_error = np.asarray(load_error, dtype=float)
        if load_error.ndim != 2 or load_error.shape[1] < horizon_h:
            raise ValueError("load_error needs one row per controlled hour and at least horizon_h columns")
    period = np.zeros(n_t, dtype=int) if billing_period is None else np.asarray(billing_period, dtype=int)
    if period.shape != load.shape:
        raise ValueError("billing_period must match load_rt")
    s_min = plant.tank.soc_min * plant.tank.capacity_rth
    solve_seconds: list[float] = []
    charges = [(demand_charge_per_kw, period)] + [
        (float(r), np.broadcast_to(np.asarray(p, dtype=int), load.shape)) for r, p in (demand_charges or [])
    ]
    metered: dict[tuple[int, int], float] = {}

    def policy(t: int, soc_rth: float) -> float:
        w = slice(t, min(t + horizon_h, n_t))
        seen = load[w] if load_error is None else np.maximum(load[w] * (1.0 + load_error[t, : w.stop - t]), 0.0)
        plan = perfect_forecast(
            plant, seen, factor[w], price[w], soc_rth, final_soc_rth=s_min,
            demand_charge_per_kw=demand_charge_per_kw, billing_period=period[w],
            demand_charges=[(r, per[w]) for r, per in charges[1:]], peak_floor_kw=metered,
            power_cap_kw=None if cap is None else cap[w],
            penalty_per_rth=penalty_per_rth, penalty_per_kw=penalty_per_kw,
            threads=threads, mip_rel_gap=mip_rel_gap, time_limit_s=time_limit_s,
        )
        solve_seconds.append(plan.solve_seconds)
        return float(plan.tank_rt[0]), int(plan.chillers_on[0])

    def observe(t: int, kw: float) -> None:
        for i, (_, per) in enumerate(charges):
            if per[t] != -1:
                key = (i, int(per[t]))
                metered[key] = max(metered.get(key, 0.0), kw)

    policy.solve_seconds = solve_seconds
    policy.observe = observe
    return policy


def _scenario_plan(plant: Plant, loads, factor, price, initial_soc_rth: float, charges, peak_floor_kw,
                   penalty_per_rth: float, threads: int, mip_rel_gap: float, integer_recourse: bool,
                   time_limit_s: float | None = None):
    """First-hour (tank flow, chillers) that minimises the mean cost over load scenarios ``loads`` (K x H).

    The first hour is shared by all scenarios (it is applied before the load is known); each scenario
    plans its later hours on its own (chiller counts integer, or continuous if not
    ``integer_recourse``: smaller, but it understates part-load cost on plants with few units). Each scenario pays every demand charge on its own peak, above ``peak_floor_kw``.
    """

    import pyomo.environ as pyo
    from pyomo.contrib.appsi.solvers import Highs

    c, k, a = plant.chillers, plant.tank, plant.auxiliaries
    n_s, n_t = loads.shape
    x, g = np.asarray(c.plr_points, dtype=float), np.asarray(c.power_fraction, dtype=float)
    slopes = np.diff(g) / np.diff(x)
    cuts = list(zip(g[:-1] - slopes * x[:-1], slopes))
    s_min, s_max = k.soc_min * k.capacity_rth, k.soc_max * k.capacity_rth
    billed = [(i, int(p)) for i, (_, per) in enumerate(charges) for p in sorted(set(per.tolist()) - {-1})]
    S, T = range(n_s), range(n_t)

    m = pyo.ConcreteModel()
    m.n0 = pyo.Var(domain=pyo.NonNegativeIntegers, bounds=(0, c.units))
    m.ch0 = pyo.Var(bounds=(0, k.max_charge_rt))
    m.dis0 = pyo.Var(bounds=(0, min(k.max_discharge_rt, float(loads[:, 0].min()))))
    m.n = pyo.Var(S, T, domain=pyo.NonNegativeIntegers if integer_recourse else pyo.NonNegativeReals, bounds=(0, c.units))
    m.p = pyo.Var(S, T, domain=pyo.NonNegativeReals)
    m.ch = pyo.Var(S, T, bounds=(0, k.max_charge_rt))
    m.dis = pyo.Var(S, T, bounds=lambda _, s, t: (0, min(k.max_discharge_rt, loads[s, t])))
    m.byp = pyo.Var(S, T, domain=pyo.NonNegativeReals)
    m.unmet = pyo.Var(S, T, domain=pyo.NonNegativeReals)
    m.soc = pyo.Var(S, T, bounds=(s_min, s_max))
    m.ckw = pyo.Var(S, T, domain=pyo.NonNegativeReals)
    m.peak = pyo.Var(S, billed, bounds=lambda _, s, i, p: (peak_floor_kw.get((i, p), 0.0), None))

    def kw(m, s, t):
        return m.ckw[s, t] + a.kw_per_rt * m.p[s, t] + a.base_kw

    m.shared = pyo.ConstraintList()
    for s in S:
        m.shared.add(m.n[s, 0] == m.n0)
        m.shared.add(m.ch[s, 0] == m.ch0)
        m.shared.add(m.dis[s, 0] == m.dis0)
    m.balance = pyo.Constraint(S, T, rule=lambda m, s, t: m.p[s, t] + m.unmet[s, t]
                               == loads[s, t] + m.ch[s, t] - m.dis[s, t] + m.byp[s, t])
    m.p_max = pyo.Constraint(S, T, rule=lambda m, s, t: m.p[s, t] <= c.unit_capacity_rt * m.n[s, t])
    m.p_min = pyo.Constraint(S, T, rule=lambda m, s, t: m.p[s, t] >= c.min_plr * c.unit_capacity_rt * m.n[s, t])
    m.curve = pyo.Constraint(
        S, T, range(len(cuts)),
        rule=lambda m, s, t, j: m.ckw[s, t] >= c.rated_kw_per_rt * factor[t]
        * (cuts[j][0] * c.unit_capacity_rt * m.n[s, t] + cuts[j][1] * m.p[s, t]),
    )
    m.store = pyo.Constraint(
        S, T, rule=lambda m, s, t: m.soc[s, t] == (1.0 - k.loss_per_hour) * (initial_soc_rth if t == 0 else m.soc[s, t - 1])
        + k.round_trip_efficiency * m.ch[s, t] - m.dis[s, t],
    )
    m.peak_def = pyo.Constraint(
        [(s, i, t) for s in S for i, (_, per) in enumerate(charges) for t in T if per[t] != -1],
        rule=lambda m, s, i, t: m.peak[s, i, int(charges[i][1][t])] >= kw(m, s, t),
    )
    m.cost = pyo.Objective(
        expr=sum(sum(price[t] * kw(m, s, t) + penalty_per_rth * m.unmet[s, t] for t in T)
                 + sum(charges[i][0] * m.peak[s, i, p] for i, p in billed) for s in S) / n_s,
        sense=pyo.minimize,
    )
    solver = Highs()
    solver.config.load_solution = False
    solver.highs_options.update({"threads": threads, "mip_rel_gap": mip_rel_gap})
    if time_limit_s is not None:
        solver.config.time_limit = time_limit_s
    start = time.perf_counter()
    result = solver.solve(m)
    seconds = time.perf_counter() - start
    if result.best_feasible_objective is None:
        raise RuntimeError(f"no feasible scenario plan (termination: {result.termination_condition})")
    result.solution_loader.load_vars()
    return pyo.value(m.ch0) - pyo.value(m.dis0), int(round(pyo.value(m.n0))), seconds


def scenario_mpc(
    plant: Plant,
    load_rt,
    temperature_factor,
    price_per_kwh,
    *,
    scenarios: int,
    sigma_at_24h: float,
    rho: float = 0.95,
    horizon_h: int = 48,
    load_error=None,
    max_load_rt: float = np.inf,
    demand_charge_per_kw: float = 0.0,
    billing_period=None,
    demand_charges=None,
    penalty_per_rth: float = 1e3,
    threads: int = 1,
    mip_rel_gap: float = 1e-3,
    time_limit_s: float | None = None,
    integer_recourse: bool = True,
    seed: int = 0,
) -> Policy:
    """Scenario-based MPC (sample average approximation of the expected cost) for ``replay``.

    Each hour the controller has the same point forecast as ``mpc`` (``load_rt x (1 + load_error[t])``)
    and draws ``scenarios`` load paths around it with ``forecast_error(sigma_at_24h, rho)`` (capped at
    ``max_load_rt``). It chooses the first hour's tank flow and chiller count, shared by all paths, that
    minimise the mean cost over the paths; each path re-plans its later hours. Demand charges work as in
    ``mpc``: each path pays only for raising the peak metered so far. No power caps (use ``mpc``).
    ``time_limit_s`` caps each hourly solve, as in ``mpc``.
    """

    if scenarios < 1:
        raise ValueError("scenarios must be at least 1")
    load = np.asarray(load_rt, dtype=float)
    n_t = load.size
    factor = np.broadcast_to(np.asarray(temperature_factor, dtype=float), load.shape)
    price = np.broadcast_to(np.asarray(price_per_kwh, dtype=float), load.shape)
    if load_error is not None:
        load_error = np.asarray(load_error, dtype=float)
        if load_error.ndim != 2 or load_error.shape[1] < horizon_h:
            raise ValueError("load_error needs one row per controlled hour and at least horizon_h columns")
    period = np.zeros(n_t, dtype=int) if billing_period is None else np.asarray(billing_period, dtype=int)
    if period.shape != load.shape:
        raise ValueError("billing_period must match load_rt")
    charges = [(demand_charge_per_kw, period)] + [
        (float(r), np.broadcast_to(np.asarray(p, dtype=int), load.shape)) for r, p in (demand_charges or [])
    ]
    metered: dict[tuple[int, int], float] = {}
    solve_seconds: list[float] = []

    def policy(t: int, soc_rth: float) -> tuple[float, int]:
        w = slice(t, min(t + horizon_h, n_t))
        h = w.stop - t
        point = load[w] if load_error is None else np.maximum(load[w] * (1.0 + load_error[t, :h]), 0.0)
        spread = forecast_error(scenarios, h, sigma_at_24h, rho, seed=seed * 1_000_003 + t)
        paths = np.clip(point * (1.0 + spread), 0.0, max_load_rt)
        q, n, seconds = _scenario_plan(plant, paths, factor[w], price[w], soc_rth,
                                       [(r, per[w]) for r, per in charges], metered,
                                       penalty_per_rth, threads, mip_rel_gap, integer_recourse, time_limit_s)
        solve_seconds.append(seconds)
        return q, n

    def observe(t: int, kw: float) -> None:
        for i, (_, per) in enumerate(charges):
            if per[t] != -1:
                key = (i, int(per[t]))
                metered[key] = max(metered.get(key, 0.0), kw)

    policy.solve_seconds = solve_seconds
    policy.observe = observe
    return policy
