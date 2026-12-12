"""Incentive gap under forecast error: MPC over the June-September season (spec decision 10, scenario 6).

    uv run python scripts/mpc_incentive.py [--workers N]   # default 4 (shared-server limit)

Every run is scored by the same hour-by-hour replay. The no-tank baseline runs, each hour, the chiller
count that uses the least power; the firm cap is that baseline minus the cut in the peak-window hours.
MPC plans to cap - margin on the forecast load and hands the replay its tank flow and chiller count; the
replay meets the true load (adding chillers if the measured load needs them).
4 worker processes by default, 1 solver thread each; more only on a dedicated allocation.
Writes results/mpc_incentive_{cuts,tou}.csv (one row per run) and results/mpc_incentive_kw.npz (hourly kW).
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
    if kind == "cut":
        price, cap, margin = np.full(load.size, flat), np.where(in_window, base_kw - sc["season"]["firm_cut_kw"], np.inf), value
    else:
        price, cap, margin = tou_price(hour, flat, value, window), None, 0.0
    return mpc(build_plant(cfg), load, factor, price, horizon_h=m["horizon_h"], load_error=error,
               power_cap_kw=cap, cap_margin_kw=margin, mip_rel_gap=m["mip_rel_gap"])


def run(job):
    cfg, sc, load, factor, hour, in_window, flat, base_kw = setup()
    policy = make_policy(cfg, sc, load, factor, hour, in_window, flat, base_kw, *job)
    start = time.perf_counter()
    trace = replay(build_plant(cfg), load, factor, policy, 0.0)
    return job, trace.total_kw, float(trace.unmet_rt.sum()), time.perf_counter() - start, float(np.mean(policy.solve_seconds))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    workers = parser.parse_args().workers
    cfg, sc, load, factor, hour, in_window, flat, base_kw = setup()
    s, seeds = sc["season"], sc["forecast"]["seeds"]
    noisy = [sg for sg in sc["forecast"]["sigma_at_24h"] if sg > 0]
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
    flat_price = np.full(load.size, flat)
    cut, days = s["firm_cut_kw"], load.size // 24
    rows = ["sigma,seed,margin_kw,z_aed,z_aed_per_kw,firm_cut_kw,violation_hours,window_hours,shortfall_kwh,worst_shortfall_kw,unmet_rth"]
    for (kind, sg, mg, sd), (kw, unmet) in sorted(out.items()):
        if kind != "cut":
            continue
        delivered = (base_kw - kw)[in_window]
        short = np.maximum(cut - delivered, 0.0)
        z = energy_cost(kw - base_kw, flat_price)
        rows.append(f"{sg},{sd},{mg:.0f},{z:.0f},{z / cut:.2f},{delivered.min():.0f},{int((short > 1.0).sum())},{int(in_window.sum())},{short.sum():.1f},{short.max():.0f},{unmet:.1f}")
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
