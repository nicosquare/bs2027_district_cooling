"""Experiment C: every controller on every summer week and tariff (docs/experiment-plan.md).

    uv run python scripts/controller_comparison.py [--workers N] [--limit K] [--window START END]

Weeks, rule-based settings and weekly demand-charge billing: configs/scenarios.toml [comparison].
Each week starts [weeks] warmup_days earlier from an empty tank. Energy is scored over the warm-up and the week,
demand charges over the week only, against the no-tank plant with its best staging. ``--window`` overrides the peak
window (sensitivity, e.g. 12 18) and writes to separate files; ``--scenario-mpc`` runs the scenario MPC only, into
*_smpc files; ``--train-surrogate`` then ``--surrogate`` fit and run the surrogate (results/comparison_sur*);
``--sensitivity VARIANT`` runs one [sensitivity] variant into results/sensitivity_*.csv. Writes
results/comparison[_window][_smpc].csv (one row per run, appended as runs finish; a relaunch
skips runs already there) and *_summary.csv.
The surrogate runs separately (it needs the MPC runs of this script to train).
"""

from __future__ import annotations

import argparse
import csv
import pickle
import datetime as dt
from multiprocessing import Pool
from pathlib import Path
import time

import numpy as np
import pandas as pd

from open_energy_lab.district_cooling import (
    SurrogateInputs, fit_surrogate, load_limiting, mpc, perfect_forecast, price_threshold, replay, scenario_mpc,
    surrogate_dataset, surrogate_policy, time_only, time_soc,
)
from bs2027_district_cooling.incentive import capacity_value_per_kw_year, tou_price, window_mask
from bs2027_district_cooling.plant import build_plant

from mpc_events import YEAR, doy, year_arrays
from mpc_incentive import clipped_errors

ROOT = Path(__file__).resolve().parents[1]
RULES = ["RB-TS", "RB-T", "RB-L", "RB-P"]
OVERRIDES: tuple = ()  # plant-config overrides of a sensitivity variant, set in every worker
MODELS = ROOT / "results" / "surrogate_models.pkl"
_MODELS: dict = {}


def set_overrides(overrides: tuple) -> None:
    global OVERRIDES
    OVERRIDES = overrides


def parse_variant(variant: str, cfg) -> tuple[tuple, tuple | None, float | None]:
    """``section.key=value`` (plant config), ``window=START-END`` or ``tou=RATIO``."""

    name, value = variant.split("=")
    if name == "window":
        return (), tuple(int(h) for h in value.split("-")), None
    if name == "tou":
        return (), None, float(value)
    section, key = name.split(".")
    return ((section, key, float(value)),), None, None


def surrogate_rows(job) -> tuple[str, int, np.ndarray, np.ndarray]:
    """Training rows from one MPC run with an exact forecast: (tariff, fold, features, tank flows)."""

    _, tr, _, _, x = run(job, keep=True)
    features, flows = surrogate_dataset(tr, x, 0.0)
    _, sc = year_arrays("tmy")[:2]
    return job[2]["tariff"], fold(sc, job[1]), features, flows


def train_surrogates(cfg, sc, window, workers: int) -> None:
    """MPC (exact forecast) on every TMY week and [surrogate] tariff; one model per tariff and test fold, fitted
    on the other fold's weeks. Writes results/surrogate_rows.npz and results/surrogate_models.pkl.
    Tariffs that already have models there are kept as they are (their rows too); only new tariffs are fitted."""

    old_models = pickle.loads(MODELS.read_bytes()) if MODELS.exists() else {}
    rows_path = ROOT / "results" / "surrogate_rows.npz"
    old_rows = dict(np.load(rows_path)) if rows_path.exists() and old_models else {}
    keep = [t for t in tariffs(cfg, sc) if t["tariff"] in sc["surrogate"]["tariffs"]
            and (t["tariff"], 0) not in old_models]
    if not keep:
        print("every [surrogate] tariff already has models", flush=True)
        return
    jobs = [(w, d0, t, "MPC", 0.0, 0, window) for w, d0 in weeks(sc) if w == "tmy" for t in keep]
    with Pool(workers) as pool:
        rows = pool.map(surrogate_rows, jobs, chunksize=1)
    np.savez_compressed(rows_path, **old_rows, **{
        f"{t}|fold{f}|{i}|{name}": a for i, (t, f, x, y) in enumerate(rows) for name, a in (("x", x), ("y", y))})
    models = dict(old_models)
    for t in keep:
        for test_fold in (0, 1):
            train = [(x, y) for name, f, x, y in rows if name == t["tariff"] and f != test_fold]
            models[(t["tariff"], test_fold)] = fit_surrogate(np.vstack([x for x, _ in train]),
                                                             np.concatenate([y for _, y in train]),
                                                             seed=sc["surrogate"]["seed"])
    MODELS.write_bytes(pickle.dumps(models))
    print(f"{len(models) - len(old_models)} new models from {len(rows)} MPC runs ({len(models)} in all)", flush=True)


def surrogate_jobs(cfg, sc, window) -> list[tuple]:
    """The surrogate on every week, [surrogate] tariffs, all errors. Each week is tested by the model fitted on the
    other fold's TMY weeks; no model saw the heat week."""

    seeds, noisy = sc["forecast"]["seeds"], [s for s in sc["forecast"]["sigma_at_24h"] if s > 0]
    keep = [t for t in tariffs(cfg, sc) if t["tariff"] in sc["surrogate"]["tariffs"]]
    jobs = []
    for w, d0 in weeks(sc):
        for t in keep:
            jobs += [(w, d0, t, "SUR", 0.0, 0, window)] + [(w, d0, t, "SUR", sg, sd, window) for sd in seeds for sg in noisy]
    return jobs


def sensitivity_jobs(cfg, sc, window, tou: float | None) -> list[tuple]:
    """Perfect forecast, RB-TS and MPC at [sensitivity] sigma on the TMY weeks and [sensitivity] tariffs."""

    v = sc["sensitivity"]
    if tou is None:
        keep = [t for t in tariffs(cfg, sc) if t["tariff"] in v["tariffs"]]
    else:
        keep = [{"tariff": f"tou_{tou}", "ratio": tou, "own": 0.0, "grid": 0.0}]
    jobs = []
    for weather, d0 in weeks(sc):
        if weather != "tmy":
            continue
        for t in keep:
            jobs += [(weather, d0, t, ctl, 0.0, 0, window) for ctl in ("PF", "RB-TS")]
            jobs += [(weather, d0, t, "MPC", v["sigma"], sd, window) for sd in sc["forecast"]["seeds"]]
    return jobs


def tariffs(cfg, sc) -> list[dict]:
    """Flat, time-of-use ratios and demand-charge variants; demand rates per kW per scored week."""

    out = [{"tariff": "flat", "ratio": 1.0, "own": 0.0, "grid": 0.0}]
    out += [{"tariff": f"tou_{r}", "ratio": r, "own": 0.0, "grid": 0.0} for r in sc["season"]["tou_ratios"] if r > 1.0]
    cap = cfg["capacity"]
    peakers = {p["name"]: p for p in cap["peakers"]}
    for name in sc["demand_charge"]["peakers"]:
        y = cap["aed_per_usd"] * capacity_value_per_kw_year(
            peakers[name]["capex"], peakers[name]["fixed_om"], cap["discount_rate"], cap["life_years"])
        week = y / 12 * 7 * 12 / 365  # monthly rate Y/12, pro-rated to one week
        for v in sc["demand_charge"]["variants"]:
            out.append({"tariff": f"{v}|{name}", "ratio": 1.0,
                        "own": week if v in ("own_peak", "both") else 0.0,
                        "grid": week if v in ("grid_peak", "both") else 0.0})
    return out


def best_units(plant, production_rt: float, factor: float) -> int:
    """Chiller count that produces ``production_rt`` with the least power (replay adds units if short)."""

    c = plant.chillers
    best, best_kw = c.units, np.inf
    for n in range(1, c.units + 1):
        plr = production_rt / (n * c.unit_capacity_rt)
        if c.min_plr <= plr <= 1.0 and (kw := c.electric_kw(n, plr, factor)) < best_kw:
            best, best_kw = n, kw
    return best


def staged(plant, request, load, factor):
    """Give a rule the same staging help as the no-tank baseline: best units for load + request."""

    k = plant.tank
    s_min, s_max = k.soc_min * k.capacity_rth, k.soc_max * k.capacity_rth

    def policy(t, soc):
        r = request(t, soc) if callable(request) else float(request[t])
        kept = soc * (1.0 - k.loss_per_hour)  # the flow the tank can deliver, as replay will clip it
        room = max(0.0, min(k.max_charge_rt, (s_max - kept) / k.round_trip_efficiency))
        q = min(max(r, -min(k.max_discharge_rt, kept - s_min, load[t])), room)
        return r, best_units(plant, load[t] + q, factor[t])

    if hasattr(request, "observe"):  # e.g. the surrogate's peak features
        policy.observe = request.observe
    return policy


def fold(sc, d0: int) -> int:
    """Surrogate fold of a TMY week: alternate weeks from [comparison] first_week."""

    return (d0 - doy(sc["comparison"]["first_week"])) // 7 % 2


def surrogate_model(tariff: str, test_fold: int):
    """Model for a tariff, fitted on the other fold's weeks (``--train-surrogate``)."""

    if not _MODELS:
        _MODELS.update(pickle.loads(MODELS.read_bytes()))
    return _MODELS[(tariff, test_fold)]


def weeks(sc) -> list[tuple[str, int]]:
    c = sc["comparison"]
    first = doy(c["first_week"])
    return [("tmy", first + 7 * k) for k in range(c["weeks"])] + [("heat", doy(sc["weeks"]["heat_start"]))]


def run(job, keep: bool = False):
    """One run; ``keep`` also returns the replay trace, the no-tank kW over the scored week, the warm-up hours
    and the surrogate inputs (exact forecast)."""

    weather, d0, tariff, controller, sigma, seed, window = job
    cfg, sc, load, factor, hour, base_kw = year_arrays(weather, OVERRIDES)
    if weather == "heat":  # forecasts capped at the plant, as in experiment B
        cfg = {**cfg, "load": {**cfg["load"], "peak_rt": sc["events"]["heat_forecast_cap_rt"]}}
    c, H = sc["comparison"], sc["mpc"]["horizon_h"]
    warm = 24 * sc["weeks"]["warmup_days"]
    start, n = 24 * d0 - warm, warm + 24 * 7
    span = slice(start, start + n + H)
    L, F, hr = load[span], factor[span], hour[span]
    flat = cfg["tariff"]["flat_aed_per_kwh"]
    price = tou_price(hr, flat, tariff["ratio"], window)
    i = np.arange(L.size)
    period = np.where(i < warm, -1, np.where(i < n, 0, 1))  # warm-up not billed; after the week: next period
    in_win = window_mask(hr, window)
    win_period = np.where(in_win, period, -1)
    extra = [(tariff["grid"], win_period)] if tariff["grid"] else None
    plant = build_plant(cfg)
    lo, hi = c["rb_charge_h"]
    win_h = range(*window)

    def inputs(error=None):  # what a surrogate sees (as MPC: true load, its forecast error, clock, prices)
        return SurrogateInputs(L, F, price, hr, in_win, capacity_rth=plant.tank.capacity_rth, load_error=error,
                               billing_period=period)

    t0, status = time.perf_counter(), ""
    if controller == "PF":
        s = perfect_forecast(plant, L[:n], F[:n], price[:n], 0.0, demand_charge_per_kw=tariff["own"],
                             billing_period=period[:n], demand_charges=extra and [(r, p[:n]) for r, p in extra],
                             mip_rel_gap=sc["comparison"].get("pf_mip_rel_gap", sc["mpc"]["mip_rel_gap"]),
                             time_limit_s=sc["comparison"].get("pf_time_limit_s"))
        tr, status = replay(plant, L[:n], F[:n], s.tank_rt, 0.0, chillers_on=s.chillers_on), s.status
    elif controller == "MPC":
        error = clipped_errors(L, H, sigma, sc["forecast"]["rho"], seed * 1000 + d0, cfg["load"]["peak_rt"]) if sigma else None
        policy = mpc(plant, L, F, price, horizon_h=H, load_error=error, demand_charge_per_kw=tariff["own"],
                     billing_period=period, demand_charges=extra, mip_rel_gap=sc["mpc"]["mip_rel_gap"],
                     time_limit_s=c.get("mpc_time_limit_s"))
        tr = replay(plant, L[:n], F[:n], policy, 0.0)
    elif controller == "SUR":  # chiller staging as for the rules
        error = clipped_errors(L, H, sigma, sc["forecast"]["rho"], seed * 1000 + d0, cfg["load"]["peak_rt"]) if sigma else None
        policy = surrogate_policy(surrogate_model(tariff["tariff"], fold(sc, d0)), inputs(error))
        tr = replay(plant, L[:n], F[:n], staged(plant, policy, L[:n], F[:n]), 0.0)
    elif controller == "SMPC":  # same point forecast as MPC; paths drawn with the true sigma and rho
        error = clipped_errors(L, H, sigma, sc["forecast"]["rho"], seed * 1000 + d0, cfg["load"]["peak_rt"])
        policy = scenario_mpc(plant, L, F, price, scenarios=c["smpc_scenarios"], sigma_at_24h=sigma,
                              rho=sc["forecast"]["rho"], horizon_h=H, load_error=error,
                              max_load_rt=cfg["load"]["peak_rt"], demand_charge_per_kw=tariff["own"],
                              billing_period=period, demand_charges=extra, mip_rel_gap=sc["mpc"]["mip_rel_gap"],
                              time_limit_s=c.get("mpc_time_limit_s"), seed=seed * 1000 + d0)
        tr = replay(plant, L[:n], F[:n], policy, 0.0)
    else:
        if controller == "RB-TS":
            req = time_soc(hr[:n], L[:n], range(lo, hi), win_h, c["rb_rate_rt"], c["rb_soc_floor_rth"],
                           c["rb_production_ceiling_rt"])
        elif controller == "RB-T":
            req = time_only(hr[:n], range(lo, hi), win_h, c["rb_rate_rt"])
        elif controller == "RB-L":
            req = load_limiting(L[:n], c["rbl_setpoint_rt"], c["rb_rate_rt"])
        else:  # RB-P
            req = price_threshold(price[:n], flat, tariff["ratio"] * flat, c["rb_rate_rt"])
        tr = replay(plant, L[:n], F[:n], staged(plant, req, L[:n], F[:n]), 0.0)
    seconds = time.perf_counter() - t0

    sc_ = slice(warm, n)
    kw, base, p = tr.total_kw[sc_], base_kw[start + warm:start + n], price[sc_]
    w = in_win[sc_]
    # energy is scored from the start of the warm-up: cooling stored then is not free in the week
    kw_all, base_all = tr.total_kw[:n], base_kw[start:start + n]

    def bill(x_all, x):
        energy = float(x_all @ price[:n])
        demand = tariff["own"] * x.max() + tariff["grid"] * x[w].max()
        return energy, demand

    energy, demand = bill(kw_all, kw)
    b_energy, b_demand = bill(base_all, base)
    served = float((tr.load_rt - tr.unmet_rt)[:n].sum())
    discharged = float(np.clip(-tr.tank_rt[sc_], 0.0, None).sum())
    row = {
        "weather": weather, "week_start": week_start(d0),
        "window": f"{window[0]}-{window[1]}", "tariff": tariff["tariff"], "controller": controller,
        "sigma": sigma, "seed": seed,
        "cost_aed": round(energy + demand, 1), "energy_cost_aed": round(energy, 1), "demand_cost_aed": round(demand, 1),
        "base_cost_aed": round(b_energy + b_demand, 1),
        "saving_pct": round(100 * (1 - (energy + demand) / (b_energy + b_demand)), 3),
        "kwh": round(float(kw_all.sum()), 0), "kwh_per_rth": round(float(kw_all.sum()) / served, 4),
        "peak_kw": round(float(kw.max()), 0), "window_peak_kw": round(float(kw[w].max()), 0),
        "base_peak_kw": round(float(base.max()), 0), "base_window_peak_kw": round(float(base[w].max()), 0),
        "unmet_rth": round(float(tr.unmet_rt[sc_].sum()), 1),
        "discharged_rth": round(discharged, 0), "cycles": round(discharged / plant.tank.capacity_rth, 2),
        "seconds": round(seconds, 1), "solver_status": status,
    }
    return (row, tr, base, warm, inputs()) if keep else row


def week_start(d0: int) -> str:
    return (dt.date(YEAR, 1, 1) + dt.timedelta(d0)).isoformat()


KEY = ["weather", "week_start", "tariff", "controller", "sigma", "seed"]


def pending(jobs: list[tuple], done: pd.DataFrame) -> list[tuple]:
    """Jobs without a row in ``done`` (a relaunch resumes after a crash)."""

    seen = {(w, ws, t, c, float(sg), int(sd)) for w, ws, t, c, sg, sd in done[KEY].itertuples(index=False)}
    return [j for j in jobs if (j[0], week_start(j[1]), j[2]["tariff"], j[3], float(j[4]), int(j[5])) not in seen]


def jobs_for(cfg, sc, window) -> list[tuple]:
    seeds, noisy = sc["forecast"]["seeds"], [s for s in sc["forecast"]["sigma_at_24h"] if s > 0]
    jobs = []
    for weather, d0 in weeks(sc):
        for t in tariffs(cfg, sc):
            rules = RULES if t["ratio"] > 1.0 else RULES[:3]
            jobs += [(weather, d0, t, ctl, 0.0, 0, window) for ctl in rules + ["PF", "MPC"]]
            jobs += [(weather, d0, t, "MPC", sg, sd, window) for sd in seeds for sg in noisy]
    return jobs


def scenario_jobs(cfg, sc, window) -> list[tuple]:
    """Scenario MPC on the demand-charge tariffs, flat and the scenario's time-of-use ratio, noisy forecasts only."""

    seeds, noisy = sc["forecast"]["seeds"], [s for s in sc["forecast"]["sigma_at_24h"] if s > 0]
    keep = [t for t in tariffs(cfg, sc) if t["own"] or t["grid"] or t["tariff"] in sc["comparison"]["smpc_energy_tariffs"]]
    return [(w, d0, t, "SMPC", sg, sd, window) for w, d0 in weeks(sc) for t in keep for sd in seeds for sg in noisy]


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Gap to the perfect forecast per run (% of the no-tank cost), then mean and spread over weeks."""

    pf = rows[rows.controller == "PF"].set_index(["weather", "week_start", "tariff"]).cost_aed
    r = rows.join(pf.rename("pf_cost"), on=["weather", "week_start", "tariff"])
    r["gap_pct"] = 100 * (r.cost_aed - r.pf_cost) / r.base_cost_aed
    g = r.groupby(["weather", "tariff", "controller", "sigma"])
    return pd.DataFrame({
        "runs": g.size(), "saving_pct_mean": g.saving_pct.mean().round(3),
        "gap_pct_mean": g.gap_pct.mean().round(3), "gap_pct_p90": g.gap_pct.quantile(0.9).round(3),
        "gap_pct_max": g.gap_pct.max().round(3), "unmet_rth_max": g.unmet_rth.max(),
        "seconds_mean": g.seconds.mean().round(1),
    }).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="run only the first K jobs (smoke test)")
    parser.add_argument("--window", type=int, nargs=2, default=None, help="peak window override, e.g. 12 18")
    parser.add_argument("--scenario-mpc", action="store_true", help="scenario MPC runs only (own output file)")
    parser.add_argument("--train-surrogate", action="store_true", help="MPC training runs and surrogate models")
    parser.add_argument("--surrogate", action="store_true", help="surrogate runs only (own output file)")
    parser.add_argument("--sensitivity", default=None, help="one entry of [sensitivity] variants, e.g. tank.capacity_rth=7500")
    args = parser.parse_args()
    cfg, sc = year_arrays("tmy")[:2]
    window = tuple(args.window or cfg["incentive"]["peak_window_h"])
    overrides = ()
    if args.train_surrogate:
        train_surrogates(cfg, sc, window, args.workers)
        return
    if args.surrogate:
        jobs, stem = surrogate_jobs(cfg, sc, window), "comparison_sur"
    elif args.sensitivity is not None:
        if args.sensitivity not in sc["sensitivity"]["variants"]:
            raise SystemExit(f"{args.sensitivity} is not in configs/scenarios.toml [sensitivity] variants")
        overrides, win, tou = parse_variant(args.sensitivity, cfg)
        window = win or window
        jobs = sensitivity_jobs(cfg, sc, window, tou)
        stem = "sensitivity_" + args.sensitivity.replace("=", "_")
    else:
        jobs = (scenario_jobs if args.scenario_mpc else jobs_for)(cfg, sc, window)
        stem = "comparison" if args.window is None else f"comparison_window_{window[0]}_{window[1]}"
        stem += "_smpc" if args.scenario_mpc else ""
    jobs = jobs[: args.limit] if args.limit else jobs
    path = ROOT / "results" / f"{stem}.csv"
    todo = pending(jobs, pd.read_csv(path)) if path.exists() else jobs
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already in {path.name}, window {window}", flush=True)
    # each row is written as it finishes; workers restart every 20 runs (a long run leaked file handles)
    with Pool(args.workers, initializer=set_overrides, initargs=(overrides,), maxtasksperchild=20) as pool, path.open("a", newline="") as f:
        writer = None
        for i, row in enumerate(pool.imap_unordered(run, todo, chunksize=1), 1):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if f.tell() == 0:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} runs, last {row['controller']} {row['seconds']} s", flush=True)
    out = pd.read_csv(path).sort_values(KEY)
    out.to_csv(path, index=False)
    if args.scenario_mpc or args.surrogate:  # the gap needs the perfect-forecast rows of the main run
        main_rows = pd.read_csv(ROOT / "results" / "comparison.csv")
        out = pd.concat([main_rows[main_rows.controller == "PF"], out])
    summary(out).to_csv(ROOT / "results" / f"{stem}_summary.csv", index=False)

if __name__ == "__main__":
    main()
