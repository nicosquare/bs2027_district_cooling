"""Incentive gap under forecast error: MPC over the June-September season (spec decision 10, scenario 6).

    uv run python scripts/mpc_incentive.py

Every run is scored by the same hour-by-hour replay (fewest chillers that cover the load), so the
no-tank baseline is a replay with no tank flow, and the firm cap is that baseline minus the cut in
the peak-window hours. MPC plans to cap - margin on the forecast load; the replay meets the true load.
4 worker processes, 1 solver thread each (shared-server limit). Writes results/mpc_incentive_*.csv.
"""

from __future__ import annotations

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
    base = replay(build_plant(cfg, storage=False), load, factor, np.zeros_like(load), 0.0)
    if base.unmet_rt.max() > 1e-6:
        raise RuntimeError("unmet cooling without a tank")
    return cfg, sc, load, factor, hour, in_window, flat, base.total_kw


def run(job):
    kind, sigma, value = job
    cfg, sc, load, factor, hour, in_window, flat, base_kw = setup()
    f, m = sc["forecast"], sc["mpc"]
    window = tuple(cfg["incentive"]["peak_window_h"])
    error = None if sigma == 0.0 else forecast_error(load.size, m["horizon_h"], sigma, f["rho"], f["seed"])
    if kind == "cut":
        price, cap, margin = np.full(load.size, flat), np.where(in_window, base_kw - sc["season"]["firm_cut_kw"], np.inf), value
    else:
        price, cap, margin = tou_price(hour, flat, value, window), None, 0.0
    policy = mpc(build_plant(cfg), load, factor, price, horizon_h=m["horizon_h"], load_error=error,
                 power_cap_kw=cap, cap_margin_kw=margin, mip_rel_gap=m["mip_rel_gap"])
    start = time.perf_counter()
    trace = replay(build_plant(cfg), load, factor, policy, 0.0)
    return job, trace.total_kw, float(trace.unmet_rt.sum()), time.perf_counter() - start, float(np.mean(policy.solve_seconds))


def main() -> None:
    cfg, sc, load, factor, hour, in_window, flat, base_kw = setup()
    s = sc["season"]
    sigmas = sc["forecast"]["sigma_at_24h"]
    jobs = [("cut", 0.0, 0.0)] + [("cut", sg, mg) for sg in sigmas if sg > 0 for mg in s["cap_margin_kw"]]
    jobs += [("tou", sg, r) for sg in sigmas for r in s["tou_ratios"]]
    out = {}
    with Pool(4) as pool:
        for job, kw, unmet, secs, solve in pool.imap_unordered(run, jobs):
            out[job] = (kw, unmet)
            print(f"{job}: {secs / 60:.1f} min, mean solve {solve:.2f} s, unmet {unmet:.1f} RT-h", flush=True)

    flat_price = np.full(load.size, flat)
    cut, days = s["firm_cut_kw"], load.size // 24
    rows = ["sigma,margin_kw,z_aed,z_aed_per_kw,firm_cut_kw,violation_hours,window_hours,excess_kwh,worst_excess_kw,unmet_rth"]
    for (kind, sg, mg), (kw, unmet) in sorted(out.items()):
        if kind != "cut":
            continue
        delivered = (base_kw - kw)[in_window]
        short = np.maximum(cut - delivered, 0.0)
        z = energy_cost(kw - base_kw, flat_price)
        rows.append(f"{sg},{mg:.0f},{z:.0f},{z / cut:.2f},{delivered.min():.0f},{int((short > 1.0).sum())},{int(in_window.sum())},{short.sum():.1f},{short.max():.0f},{unmet:.1f}")
    (ROOT / "results" / "mpc_incentive_cuts.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))

    window = tuple(cfg["incentive"]["peak_window_h"])
    rows = ["sigma,ratio,saving_pct,firm_cut_kw,mean_window_cut_kw,discharge_days,unmet_rth"]
    for (kind, sg, r), (kw, unmet) in sorted(out.items()):
        if kind != "tou":
            continue
        price = tou_price(hour, flat, r, window)
        saving = 1.0 - energy_cost(kw, price) / energy_cost(base_kw, price)
        cuts = (base_kw - kw)[in_window].reshape(days, -1)
        rows.append(f"{sg},{r},{100 * saving:.3f},{cuts.min():.0f},{cuts.mean():.0f},{int((cuts.mean(axis=1) > 1.0).sum())},{unmet:.1f}")
    (ROOT / "results" / "mpc_incentive_tou.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
