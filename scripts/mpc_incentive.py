"""Incentive gap under forecast error: MPC over the June-September season (spec decision 10, scenario 6).

    uv run python scripts/mpc_incentive.py [--workers N]   # default 4 (shared-server limit)
    uv run python scripts/mpc_incentive.py --rule          # RB-E on the season cut (no forecast)
    uv run python scripts/mpc_incentive.py --surrogate     # SUR (event surrogate) on the season cut

Every run is scored by the same hour-by-hour replay. The no-tank baseline runs, each hour, the chiller
count that uses the least power; the firm cap is that baseline minus the cut in the peak-window hours.
MPC plans to cap - margin on the forecast load and hands the replay its tank flow and chiller count; the
replay meets the true load (adding chillers if the measured load needs them).
4 worker processes by default, 1 solver thread each; more only on a dedicated allocation.
Writes results/mpc_incentive_{cuts,tou}.csv (one row per run) and results/mpc_incentive_kw.npz (hourly kW);
--rule and --surrogate write results/season_{rule,sur}.csv (cut runs only, same columns as the cuts file).
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path
import time
import tomllib

import numpy as np

from open_energy_lab.district_cooling import forecast_error, mpc, replay
from bs2027_district_cooling.incentive import energy_cost, tou_price, window_mask
from bs2027_district_cooling.inputs import cooling_load_rt, load_weather
from bs2027_district_cooling.plant import build_plant, load_config, temperature_factor

ROOT = Path(__file__).resolve().parents[1]


def best_staging(plant, load, factor) -> np.ndarray:
    """Per hour, the chiller count that meets the load with the least power (no tank)."""

    kw = []
    for n in range(1, plant.chillers.units + 1):
        tr = replay(plant, load, factor, np.zeros_like(load), 0.0, chillers_on=np.full(load.size, n))
        ok = (tr.unmet_rt < 1e-9) & (tr.bypass_rt < 1e-9)
        kw.append(np.where(ok, tr.total_kw, np.inf))
    return 1 + np.argmin(np.array(kw), axis=0)


def clipped_errors(load, horizon_h, sigma, rho, seed, peak_rt) -> np.ndarray:
    """Forecast errors such that load x (1 + error) never exceeds the design peak."""

    error = forecast_error(load.size, horizon_h, sigma, rho, seed)
    ahead = np.lib.stride_tricks.sliding_window_view(np.append(load, np.full(horizon_h, np.nan)), horizon_h)[: load.size]
    return np.where(np.isnan(ahead), error, np.minimum(error, peak_rt / ahead - 1.0))


def setup():
    cfg = load_config()
    sc = tomllib.loads((ROOT / "configs" / "scenarios.toml").read_text())
    weather = load_weather(ROOT / "data" / "dubai_tmy.json")
    season = np.isin(weather.month, cfg["incentive"]["season_months"])
    load = cooling_load_rt(weather, cfg)[season]
    factor = temperature_factor(weather, cfg)[season]
    hour = weather.hour[season]
    in_window = window_mask(hour, tuple(cfg["incentive"]["peak_window_h"]))
    flat = cfg["tariff"]["flat_aed_per_kwh"]
    no_tank = build_plant(cfg, storage=False)
    base = replay(no_tank, load, factor, np.zeros_like(load), 0.0, chillers_on=best_staging(no_tank, load, factor))
    if base.unmet_rt.max() > 1e-6:
        raise RuntimeError("unmet cooling without a tank")
    return cfg, sc, load, factor, hour, in_window, flat, base.total_kw


def make_policy(cfg, sc, load, factor, hour, in_window, flat, base_kw, kind, sigma, value, seed):
    f, m = sc["forecast"], sc["mpc"]
    window = tuple(cfg["incentive"]["peak_window_h"])
    if sigma == 0.0:
        error = None
    elif f["clip_at_design_peak"]:
        error = clipped_errors(load, m["horizon_h"], sigma, f["rho"], seed, cfg["load"]["peak_rt"])
    else:
        error = forecast_error(load.size, m["horizon_h"], sigma, f["rho"], seed)
    if kind in ("rule", "sur"):
        return season_controller(cfg, sc, load, factor, hour, in_window, flat, base_kw, kind, error, value)
    if kind == "cut":
        price, cap, margin = np.full(load.size, flat), np.where(in_window, base_kw - sc["season"]["firm_cut_kw"], np.inf), value
    else:
        price, cap, margin = tou_price(hour, flat, value, window), None, 0.0
    return mpc(build_plant(cfg), load, factor, price, horizon_h=m["horizon_h"], load_error=error,
               power_cap_kw=cap, cap_margin_kw=margin, mip_rel_gap=m["mip_rel_gap"])


def season_controller(cfg, sc, load, factor, hour, in_window, flat, base_kw, kind, error, margin):
    """RB-E or SUR on the season cut: every season day is an event day, announced 24 h ahead (a firm contract is
    known in advance). SUR uses the event surrogates; each day is controlled by the fold model that did not train
    on it, as in the event runs."""

    from controller_comparison import staged  # these modules import this one, so imported late
    from mpc_events import doy, event_model, event_rule
    from open_energy_lab.district_cooling import SurrogateInputs, surrogate_policy

    lo, hi = cfg["incentive"]["peak_window_h"]
    cut, notice, plant = sc["season"]["firm_cut_kw"], 24, build_plant(cfg)
    if kind == "rule":
        starts = [int(t) for t in np.flatnonzero(hour == lo)]
        return event_rule(plant, load, factor, starts, notice, hi - lo, base_kw - cut, margin, sc["comparison"]["rb_rate_rt"])
    t = np.arange(load.size)
    x = SurrogateInputs(load, factor, flat, hour, in_window, capacity_rth=cfg["tank"]["capacity_rth"], load_error=error,
                        billing_period=np.full(load.size, -1), event_cut_kw=np.where(in_window, cut + margin, 0.0),
                        event_known_from=np.where(in_window, t - (hour - lo) - notice, 10**6))
    first = doy(f"{cfg['incentive']['season_months'][0]:02d}-01")  # the season arrays start on that day at 00:00
    policies = [surrogate_policy(event_model(k), x) for k in (0, 1)]
    return staged(plant, lambda t, soc: policies[season_fold(first, t)](t, soc), load, factor)


def season_jobs(kind: str, margins, noisy, seeds) -> list[tuple]:
    """Season-cut jobs for RB-E or SUR. RB-E has no forecast: one run. SUR runs every margin even with an exact
    forecast, since it only approximates MPC's tank flow and that error needs a margin too (MPC needs none there)."""

    if kind == "rule":
        return [(kind, 0.0, 0.0, 0)]
    return [(kind, 0.0, mg, 0) for mg in margins] + [(kind, sg, mg, sd) for sd in seeds for sg in noisy for mg in margins]


def season_fold(first_doy: int, t: int) -> int:
    """Surrogate fold of season hour ``t``: alternate weeks of its day, as ``mpc_events.fold`` does for a case."""

    return (first_doy + t // 24) // 7 % 2


def cut_rows(out, base_kw, in_window, flat, cut) -> list[str]:
    """One CSV row per firm-cut run: operator cost Z above the no-tank plant and delivery of the cut."""

    rows = ["sigma,seed,margin_kw,z_aed,z_aed_per_kw,firm_cut_kw,violation_hours,window_hours,shortfall_kwh,worst_shortfall_kw,unmet_rth"]
    for (kind, sg, mg, sd), (kw, unmet) in sorted(out.items()):
        if kind == "tou":
            continue
        delivered = (base_kw - kw)[in_window]
        short = np.maximum(cut - delivered, 0.0)
        z = energy_cost(kw - base_kw, np.full(kw.size, flat))
        rows.append(f"{sg},{sd},{mg:.0f},{z:.0f},{z / cut:.2f},{delivered.min():.0f},{int((short > 1.0).sum())},{int(in_window.sum())},{short.sum():.1f},{short.max():.0f},{unmet:.1f}")
    return rows


def run(job):
    cfg, sc, load, factor, hour, in_window, flat, base_kw = setup()
    policy = make_policy(cfg, sc, load, factor, hour, in_window, flat, base_kw, *job)
    start = time.perf_counter()
    trace = replay(build_plant(cfg), load, factor, policy, 0.0)
    return job, trace.total_kw, float(trace.unmet_rt.sum()), time.perf_counter() - start, float(np.mean(getattr(policy, "solve_seconds", [0.0])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rule", action="store_true", help="RB-E on the season cut, into results/season_rule.csv")
    parser.add_argument("--surrogate", action="store_true", help="SUR on the season cut, into results/season_sur.csv")
    parser.add_argument("--limit", type=int, default=0, help="run only the first K jobs (smoke test)")
    parser.add_argument("--out", type=Path, default=None, help="CSV path for --rule/--surrogate (default results/)")
    args = parser.parse_args()
    workers = args.workers
    cfg, sc, load, factor, hour, in_window, flat, base_kw = setup()
    s, seeds = sc["season"], sc["forecast"]["seeds"]
    noisy = [sg for sg in sc["forecast"]["sigma_at_24h"] if sg > 0]
    if args.rule or args.surrogate:
        kind = "rule" if args.rule else "sur"
        jobs = season_jobs(kind, s["cap_margin_kw"], noisy, seeds)
        jobs = jobs[: args.limit] if args.limit else jobs
        out = {}
        with Pool(workers) as pool:
            for job, kw, unmet, secs, _ in pool.imap_unordered(run, jobs):
                out[job] = (kw, unmet)
                print(f"{job}: {secs / 60:.1f} min, unmet {unmet:.1f} RT-h ({len(out)}/{len(jobs)})", flush=True)
        rows = cut_rows(out, base_kw, in_window, flat, s["firm_cut_kw"])
        path = args.out or ROOT / "results" / f"season_{kind}.csv"
        path.write_text("\n".join(rows) + "\n")
        print("\n".join(rows))
        return
    jobs = [("cut", 0.0, 0.0, 0)] + [("tou", 0.0, r, 0) for r in s["tou_ratios"]]
    jobs += [("cut", sg, mg, sd) for sd in seeds for sg in noisy for mg in s["cap_margin_kw"]]
    jobs += [("tou", sg, r, sd) for sd in seeds for sg in noisy for r in s["tou_ratios"]]
    out = {}
    with Pool(workers) as pool:
        for job, kw, unmet, secs, solve in pool.imap_unordered(run, jobs):
            out[job] = (kw, unmet)
            print(f"{job}: {secs / 60:.1f} min, mean solve {solve:.2f} s, unmet {unmet:.1f} RT-h ({len(out)}/{len(jobs)})", flush=True)

    np.savez_compressed(ROOT / "results" / "mpc_incentive_kw.npz", base_kw=base_kw, load_rt=load, hour=hour,
                        **{"_".join(map(str, k)): v[0] for k, v in out.items()})
    cut, days = s["firm_cut_kw"], load.size // 24
    rows = cut_rows(out, base_kw, in_window, flat, cut)
    (ROOT / "results" / "mpc_incentive_cuts.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))

    window = tuple(cfg["incentive"]["peak_window_h"])
    rows = ["sigma,seed,ratio,saving_pct,firm_cut_kw,mean_window_cut_kw,discharge_days,unmet_rth"]
    for (kind, sg, r, sd), (kw, unmet) in sorted(out.items()):
        if kind != "tou":
            continue
        price = tou_price(hour, flat, r, window)
        saving = 1.0 - energy_cost(kw, price) / energy_cost(base_kw, price)
        cuts = (base_kw - kw)[in_window].reshape(days, -1)
        rows.append(f"{sg},{sd},{r},{100 * saving:.3f},{cuts.min():.0f},{cuts.mean():.0f},{int((cuts.mean(axis=1) > 1.0).sum())},{unmet:.1f}")
    (ROOT / "results" / "mpc_incentive_tou.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
