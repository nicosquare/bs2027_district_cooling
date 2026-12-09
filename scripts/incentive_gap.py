"""Incentive gap over the June-September shaving season (spec decision 10).

    uv run python scripts/incentive_gap.py                    # TMY
    uv run python scripts/incentive_gap.py --station-shaped   # wet-bulb sensitivity
    uv run python scripts/incentive_gap.py --window 18 23     # other peak window (net-load sensitivity)

1. No-tank MILP per day (flat tariff): the baseline kW.
2. Firm cuts: tank MILP per day at the flat tariff with the window kW capped at baseline - cut.
   Operator loss Z = extra energy cost; grid value Y = cut x annualised peaker cost.
3. Time-of-use sweep (price ratio x round-trip efficiency): tank saving against the no-tank
   baseline under the same prices, and the window cut the operator then delivers on its own.

4 worker processes, 1 solver thread each (shared-server limit). Writes results/incentive_gap_*.csv.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bs2027_district_cooling.incentive import (
    capacity_value_per_kw_year, energy_cost, solve_day, tou_price, window_mask,
)
from bs2027_district_cooling.inputs import cooling_load_rt, load_weather
from bs2027_district_cooling.plant import build_plant, load_config, temperature_factor
from bs2027_district_cooling.station import fetch_reports, hourly_observations, profile_by_hour, station_shaped

ROOT = Path(__file__).resolve().parents[1]


def run(job):
    key, plant, load, factor, price, cap = job
    kw, excess, status = solve_day(plant, load, factor, price, cap)
    return key, kw, float(excess.sum()), status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--station-shaped", action="store_true")
    parser.add_argument("--window", type=int, nargs=2, metavar=("START", "END"), help="peak window, local hours")
    args = parser.parse_args()

    cfg = load_config()
    inc, cap_cfg, flat = cfg["incentive"], cfg["capacity"], cfg["tariff"]["flat_aed_per_kwh"]
    weather = load_weather(ROOT / "data" / "dubai_tmy.json")
    load = cooling_load_rt(weather, cfg)
    chiller_weather = weather
    if args.station_shaped:
        obs = hourly_observations(fetch_reports(range(2021, 2026), (7, 8), ROOT / "data" / "dubai_isd_jul_aug_2021_2025.json"))
        summer = np.isin(weather.month, (7, 8))
        offset = profile_by_hour(obs["hour"], obs["wet_bulb_c"])["mean"] - profile_by_hour(weather.hour[summer], weather.wet_bulb_c[summer])["mean"]
        chiller_weather = station_shaped(weather, offset, (7, 8))
    factor = temperature_factor(chiller_weather, cfg)

    window = tuple(args.window or inc["peak_window_h"])
    hours = np.arange(24)
    in_window = window_mask(hours, window)
    days = [d for d in range(365) if weather.month[24 * d] in inc["season_months"]]
    day = {d: slice(24 * d, 24 * d + 24) for d in days}
    flat_price = np.full(24, flat)
    no_tank = build_plant(cfg, storage=False)
    tank = {eta: build_plant({**cfg, "tank": {**cfg["tank"], "round_trip_efficiency": eta}}) for eta in inc["round_trip_efficiencies"]}
    eta0 = cfg["tank"]["round_trip_efficiency"]

    with Pool(4) as pool:
        base = {k[1]: kw for k, kw, _, _ in pool.map(run, [(("base", d), no_tank, load[day[d]], factor[day[d]], flat_price, None) for d in days])}
        jobs = [
            (("cut", d, cut), tank[eta0], load[day[d]], factor[day[d]], flat_price, np.where(in_window, base[d] - cut, np.inf))
            for d in days for cut in inc["firm_cut_kw"]
        ] + [
            (("tou", d, r, eta), tank[eta], load[day[d]], factor[day[d]], tou_price(hours, flat, r, window), None)
            for d in days for r in inc["tou_ratios"] for eta in inc["round_trip_efficiencies"]
        ]
        out = {k: (kw, excess, status) for k, kw, excess, status in pool.map(run, jobs, chunksize=8)}

    base_cost = sum(energy_cost(base[d], flat_price) for d in days)
    values = {p["name"]: capacity_value_per_kw_year(p["capex"], p["fixed_om"], cap_cfg["discount_rate"], cap_cfg["life_years"]) for p in cap_cfg["peakers"]}
    aed = cap_cfg["aed_per_usd"]
    tag = ("_station_shaped" if args.station_shaped else "") + (f"_window_{window[0]}_{window[1]}" if args.window else "")
    (ROOT / "results").mkdir(exist_ok=True)

    print(f"{len(days)} days, baseline energy cost {base_cost / 1e6:.2f} M AED at the flat tariff")
    print("capacity value USD/kW-yr: " + ", ".join(f"{n} {v:.0f}" for n, v in values.items()))
    rows = ["cut_kw,firm_cut_kw,cap_excess_kwh,z_aed,z_pct,z_aed_per_kw," + ",".join(f"y_aed[{n}]" for n in values)]
    for cut in inc["firm_cut_kw"]:
        kw = {d: out[("cut", d, cut)][0] for d in days}
        z = sum(energy_cost(kw[d] - base[d], flat_price) for d in days)
        firm = min((base[d] - kw[d])[in_window].min() for d in days)
        excess = sum(out[("cut", d, cut)][1] for d in days)
        y = [cut * v * aed for v in values.values()]
        rows.append(f"{cut:.0f},{firm:.0f},{excess:.1f},{z:.0f},{100 * z / base_cost:.3f},{z / cut:.2f}," + ",".join(f"{v:.0f}" for v in y))
    (ROOT / "results" / f"incentive_gap_cuts{tag}.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))

    rows = ["ratio,eta,saving_pct,firm_cut_kw,mean_window_cut_kw,discharge_days"]
    for r in inc["tou_ratios"]:
        price = tou_price(hours, flat, r, window)
        for eta in inc["round_trip_efficiencies"]:
            kw = {d: out[("tou", d, r, eta)][0] for d in days}
            cost_base = sum(energy_cost(base[d], price) for d in days)
            saving = 1.0 - sum(energy_cost(kw[d], price) for d in days) / cost_base
            cuts = np.array([(base[d] - kw[d])[in_window] for d in days])
            rows.append(f"{r},{eta},{100 * saving:.3f},{cuts.min():.0f},{cuts.mean():.0f},{int((cuts.mean(axis=1) > 1.0).sum())}")
    (ROOT / "results" / f"incentive_gap_tou{tag}.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    statuses = {s for _, _, s in out.values()}
    print("solver statuses:", statuses)


if __name__ == "__main__":
    main()
