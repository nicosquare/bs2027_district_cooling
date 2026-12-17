"""Experiment B: demand-response events on every day of the season, MPC under forecast error.

    uv run python scripts/mpc_events.py [--workers N] [--limit K]   # default 4 workers (shared-server limit)
    uv run python scripts/mpc_events.py --rule                      # RB-E instead of MPC (no forecast)
    uv run python scripts/mpc_events.py --train-surrogate           # trees imitating MPC (exact forecast), TMY
    uv run python scripts/mpc_events.py --surrogate                 # SUR on the MPC grid of cases

The grid announces each event ``notice_h`` hours before its window opens. Until then the controller does not
know about it and plans for the flat tariff alone; from the notice on, it plans to the event cap - margin.
The cap is the no-tank baseline minus the cut in the event's window hours. Each case starts ``warmup_days``
before its first event from an empty tank; the event days and ``after_days`` are scored, except the extra
energy cost, which is billed from the run start (warm-up included), less a credit for the cooling left in the
tank at the end (valued at the no-tank plant's kWh per RTh and the flat price).
Writes results/mpc_events.csv (one row per run) and results/mpc_events_summary.csv (per setting, over cases).
"""

from __future__ import annotations

import argparse
import datetime as dt
from multiprocessing import Pool
from pathlib import Path
import pickle
import time
import tomllib

import numpy as np
import pandas as pd

from open_energy_lab.district_cooling import (
    SurrogateInputs, fit_surrogate, forecast_error, replay, surrogate_dataset, surrogate_policy,
)
from bs2027_district_cooling.incentive import energy_cost
from bs2027_district_cooling.inputs import cooling_load_rt, load_weather, warmer
from bs2027_district_cooling.plant import build_plant, load_config, temperature_factor

from mpc_incentive import best_staging, clipped_errors, make_policy

ROOT = Path(__file__).resolve().parents[1]
YEAR = 2027
_YEARS: dict = {}
MODELS = ROOT / "results" / "event_surrogate_models.pkl"
_MODELS: dict = {}


def notified(policies, starts, notice_h):
    """Policy that uses ``policies[k]`` once k events are announced (events announced in order)."""

    def policy(t, soc):
        return policies[sum(s - notice_h <= t for s in starts)](t, soc)

    return policy


def event_rule(plant, load, factor, starts, notice_h, window_h, cap_kw, margin_kw, rate_rt):
    """RB-E: idle until an event is announced; then charge at ``rate_rt`` until the event opens, and in its hours
    discharge the least (50 RT steps) that holds the plant at ``cap_kw - margin_kw``, judged on the hour's
    measured load. Gets the rules' best staging (``staged``)."""

    from controller_comparison import best_units, staged  # imports this module, so imported late

    def kw_at(production, f):  # plant power with the tank idle and the best units
        n = best_units(plant, production, f)
        return replay(plant, [production], [f], [0.0], 0.0, chillers_on=[n]).total_kw[0]

    def policy(t, soc):
        if any(s <= t < s + window_h for s in starts):
            for d in np.arange(0.0, rate_rt + 1.0, 50.0):
                if d > load[t] or kw_at(load[t] - d, factor[t]) <= cap_kw[t] - margin_kw:
                    break
            return -float(min(d, load[t]))
        return rate_rt if any(s - notice_h <= t < s for s in starts) else 0.0

    return staged(plant, policy, load, factor)


def doy(month_day: str) -> int:
    month, day = map(int, month_day.split("-"))
    return (dt.date(YEAR, month, day) - dt.date(YEAR, 1, 1)).days


def year_arrays(weather_kind: str, overrides: tuple = ()):
    """Load, chiller factor, hour and no-tank baseline kW over the whole year (cached per process).

    ``overrides``: ``((section, key, value), ...)`` applied to configs/plant.toml (sensitivity runs).
    """

    key = (weather_kind, overrides)
    if key not in _YEARS:
        cfg = load_config()
        for section, name, value in overrides:
            if name not in cfg[section]:
                raise KeyError(f"{section}.{name} is not in configs/plant.toml")
            cfg[section][name] = value
        sc = tomllib.loads((ROOT / "configs" / "scenarios.toml").read_text())
        tmy = load_weather(ROOT / "data" / "dubai_tmy.json", year=YEAR)
        weather = tmy if weather_kind == "tmy" else warmer(tmy, sc["weeks"]["heat_offset_c"])
        load = cooling_load_rt(weather, cfg, calibrated_on=tmy)
        factor = temperature_factor(weather, cfg)
        base = replay(build_plant(cfg, storage=False), load, factor, np.zeros_like(load), 0.0,
                      chillers_on=best_staging(build_plant(cfg, storage=False), load, factor))
        if base.unmet_rt.max() > 1e-6:
            raise RuntimeError("unmet cooling without a tank")
        _YEARS[key] = (cfg, sc, load, factor, weather.hour, base.total_kw)
    return _YEARS[key]


def cases(cfg, sc) -> list[tuple[str, tuple[int, ...]]]:
    """(weather, event days of year) for every single and repeated case, TMY season and heat weeks."""

    months = cfg["incentive"]["season_months"]
    first, last = doy(f"{months[0]:02d}-01"), doy(f"{months[-1] + 1:02d}-01") - 1
    e = sc["events"]
    heat0 = doy(e["heat_start"])
    out = []
    for weather, lo, hi in (("tmy", first, last), ("heat", heat0, heat0 + e["heat_days"] - 1)):
        for n in (e["single_days"], e["repeated_days"]):
            out += [(weather, tuple(range(d, d + n))) for d in range(lo, hi - n + 2)]
    return out


def fold(days) -> int:
    """Surrogate fold of a case: alternate weeks of its first event day."""

    return days[0] // 7 % 2


def event_model(test_fold: int):
    if not _MODELS:
        _MODELS.update(pickle.loads(MODELS.read_bytes()))
    return _MODELS[test_fold]


def run(job, keep: bool = False):
    """One run; ``keep`` also returns the replay trace and the surrogate inputs (training rows)."""

    weather, days, notice, sigma, margin, seed, *controller = job
    controller = controller[0] if controller else "MPC"
    cfg, sc, load, factor, hour, base_kw = year_arrays(weather)
    e, H = sc["events"], sc["mpc"]["horizon_h"]
    start = 24 * (days[0] - sc["weeks"]["warmup_days"])
    end = 24 * (days[-1] + 1 + e["after_days"])
    span = slice(start, end + H)
    load, factor, hour, base_kw = load[span], factor[span], hour[span], base_kw[span]
    lo, hi = cfg["incentive"]["peak_window_h"]
    starts = [24 * d - start + lo for d in days]
    if weather == "heat":
        cfg = {**cfg, "load": {**cfg["load"], "peak_rt": e["heat_forecast_cap_rt"]}}
    sc_cut = {**sc, "season": {**sc["season"], "firm_cut_kw": e["cut_kw"]}}

    def policy_for(k):  # MPC that knows the first k events: cap = baseline - cut in their window hours
        known = np.zeros(load.size, bool)
        for s in starts[:k]:
            known[s:s + hi - lo] = True
        # seed per case, so cases do not share one error path
        return make_policy(cfg, sc_cut, load, factor, hour, known, cfg["tariff"]["flat_aed_per_kwh"], base_kw,
                           "cut", sigma, margin, seed * 1000 + days[0] if sigma else 0)

    n = end - start
    event = np.zeros(n, bool)
    for s in starts:
        event[s:s + hi - lo] = True

    def inputs():  # what the surrogate knows, with the same forecast error as MPC (make_policy)
        f, case_seed = sc["forecast"], seed * 1000 + days[0]
        error = None
        if sigma and f["clip_at_design_peak"]:
            error = clipped_errors(load, H, sigma, f["rho"], case_seed, cfg["load"]["peak_rt"])
        elif sigma:
            error = forecast_error(load.size, H, sigma, f["rho"], case_seed)
        known_from = np.full(load.size, 10**6)
        for s in starts:
            known_from[s:s + hi - lo] = s - notice
        return SurrogateInputs(load, factor, cfg["tariff"]["flat_aed_per_kwh"], hour, (hour >= lo) & (hour < hi),
                               capacity_rth=cfg["tank"]["capacity_rth"], load_error=error,
                               billing_period=np.full(load.size, -1),
                               event_cut_kw=np.where(np.isin(np.arange(load.size), np.flatnonzero(event)),
                                                     e["cut_kw"] + margin, 0.0),
                               event_known_from=known_from)

    if controller == "SUR":
        from controller_comparison import staged  # imports this module, so imported late

        policy = staged(build_plant(cfg), surrogate_policy(event_model(fold(days)), inputs()), load, factor)
    elif controller == "RB-E":
        cap = base_kw - e["cut_kw"]
        policy = event_rule(build_plant(cfg), load, factor, starts, notice, hi - lo, cap, margin,
                            sc["comparison"]["rb_rate_rt"])
    else:
        policy = notified([policy_for(k) for k in range(len(starts) + 1)], starts, notice)
    t0 = time.perf_counter()
    kw = replay(build_plant(cfg), load[:n], factor[:n], policy, 0.0)
    scored = np.arange(n) >= starts[0] - lo
    after = scored & (np.arange(n) >= starts[-1] + hi - lo)
    extra = kw.total_kw - base_kw[:n]
    short = np.maximum(e["cut_kw"] + extra[event], 0.0)
    flat = cfg["tariff"]["flat_aed_per_kwh"]
    raw = energy_cost(extra, np.full(n, flat))
    # cooling left in the tank at the end was paid for but not used: credit it at the no-tank plant's kWh per RTh
    end_soc = float(kw.soc_rth[-1])
    credit = end_soc * base_kw[:n].sum() / load[:n].sum() * flat
    row = {
        "controller": controller, "weather": weather, "first_day": (dt.date(YEAR, 1, 1) + dt.timedelta(days[0])).isoformat(),
        "event_days": len(days), "notice_h": notice, "sigma": sigma, "seed": seed, "margin_kw": margin,
        "event_hours": int(event.sum()), "violation_hours": int((short > 1.0).sum()),
        "shortfall_kwh": round(float(short.sum()), 1), "worst_shortfall_kw": round(float(short.max()), 0),
        # billed from the run start: energy stored in the warm-up or before the event day is not free
        "extra_cost_raw_aed": round(raw, 0),
        "end_soc_rth": round(end_soc, 0),
        "extra_cost_aed": round(float(raw - credit), 0),
        "rebound_kw": round(float(extra[after].max()), 0), "unmet_rth": round(float(kw.unmet_rt[scored].sum()), 1),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return (row, kw, inputs()) if keep else row


def surrogate_rows(job):
    _, trace, x = run(job, keep=True)
    features, flows = surrogate_dataset(trace, x, 0.0)
    return fold(job[1]), features, flows


def train_surrogates(cfg, sc, workers: int) -> None:
    """MPC (exact forecast) on every TMY case, warning and margin; one tree per test fold, fitted on the other
    fold's cases. Writes results/event_surrogate_rows.npz and results/event_surrogate_models.pkl."""

    e = sc["events"]
    jobs = [(w, days, notice, 0.0, mg, 0) for w, days in cases(cfg, sc) if w == "tmy"
            for notice in e["notice_h"] for mg in e["cap_margin_kw"]]
    with Pool(workers) as pool:
        rows = pool.map(surrogate_rows, jobs, chunksize=1)
    np.savez_compressed(ROOT / "results" / "event_surrogate_rows.npz", **{
        f"fold{f}|{i}|{name}": a for i, (f, x, y) in enumerate(rows) for name, a in (("x", x), ("y", y))})
    models = {}
    for test_fold in (0, 1):
        train = [(x, y) for f, x, y in rows if f != test_fold]
        models[test_fold] = fit_surrogate(np.vstack([x for x, _ in train]), np.concatenate([y for _, y in train]),
                                          seed=sc["surrogate"]["seed"])
    MODELS.write_bytes(pickle.dumps(models))
    print(f"{len(models)} models from {len(jobs)} MPC runs", flush=True)


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Per setting, over cases and seeds: share of cases with no missed hour, shortfall mean and 95th percentile."""

    keys = ["weather", "event_days", "notice_h", "sigma", "margin_kw"]
    g = rows.groupby(keys)
    return pd.DataFrame({
        "runs": g.size(),
        "share_no_miss": g.violation_hours.apply(lambda v: (v == 0).mean()).round(3),
        "shortfall_kwh_mean": g.shortfall_kwh.mean().round(1),
        "shortfall_kwh_p95": g.shortfall_kwh.quantile(0.95).round(1),
        "extra_cost_aed_mean": g.extra_cost_aed.mean().round(0),
        "rebound_kw_mean": g.rebound_kw.mean().round(0),
    }).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="run only the first K jobs (smoke test)")
    parser.add_argument("--rule", action="store_true", help="RB-E on every case, notice and margin (no forecast)")
    parser.add_argument("--train-surrogate", action="store_true", help="fit the event surrogates, then stop")
    parser.add_argument("--surrogate", action="store_true", help="SUR on the same jobs as MPC")
    args = parser.parse_args()
    cfg = load_config()
    sc = tomllib.loads((ROOT / "configs" / "scenarios.toml").read_text())
    if args.train_surrogate:
        train_surrogates(cfg, sc, args.workers)
        return
    e, seeds = sc["events"], sc["forecast"]["seeds"]
    noisy = [s for s in sc["forecast"]["sigma_at_24h"] if s > 0]
    jobs = []
    for weather, days in cases(cfg, sc):
        for notice in e["notice_h"]:
            if args.rule:
                jobs += [(weather, days, notice, 0.0, mg, 0, "RB-E") for mg in e["cap_margin_kw"]]
                continue
            grid = [(weather, days, notice, 0.0, 0.0, 0)]
            grid += [(weather, days, notice, sg, mg, sd) for sd in seeds for sg in noisy for mg in e["cap_margin_kw"]]
            jobs += [j + ("SUR",) for j in grid] if args.surrogate else grid
    jobs = jobs[: args.limit] if args.limit else jobs
    rows = []
    with Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run, jobs, chunksize=4), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs, last {row['seconds']} s", flush=True)
    out = pd.DataFrame(rows).sort_values(["weather", "event_days", "first_day", "notice_h", "sigma", "seed", "margin_kw"])
    stem = "events_rule" if args.rule else "events_sur" if args.surrogate else "mpc_events"
    out.to_csv(ROOT / "results" / f"{stem}.csv", index=False)
    summary(out).to_csv(ROOT / "results" / f"{stem}_summary.csv", index=False)


if __name__ == "__main__":
    main()
