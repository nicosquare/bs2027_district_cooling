"""Non-delivery penalty on the season MPC firm-cut runs (no new solves).

    uv run python scripts/mpc_penalty.py

Reads results/mpc_incentive_kw.npz (scripts/mpc_incentive.py) and the [penalty] section of
configs/scenarios.toml. For each run and each peaker cost in [capacity] (plant.toml): the operator is paid
cut x capacity value, loses Z (extra energy cost) and pays the penalty on the kWh it fell short.
Writes results/mpc_penalty.csv (one row per run and peaker) and prints the margin with the lowest
Z + penalty per error level.
"""

from __future__ import annotations

from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

from bs2027_district_cooling.incentive import capacity_value_per_kw_year, shortfall_penalty, window_mask
from bs2027_district_cooling.inputs import load_weather
from bs2027_district_cooling.plant import load_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = load_config()
    sc = tomllib.loads((ROOT / "configs" / "scenarios.toml").read_text())
    pen, cap_cfg = sc["penalty"], cfg["capacity"]
    runs = np.load(ROOT / "results" / "mpc_incentive_kw.npz")
    weather = load_weather(ROOT / "data" / "dubai_tmy.json")
    month = weather.month[np.isin(weather.month, cfg["incentive"]["season_months"])]
    in_window = window_mask(runs["hour"], tuple(cfg["incentive"]["peak_window_h"]))
    base_kw, flat, cut = runs["base_kw"], cfg["tariff"]["flat_aed_per_kwh"], sc["season"]["firm_cut_kw"]
    assert month.size == base_kw.size
    values = {p["name"]: cap_cfg["aed_per_usd"] * capacity_value_per_kw_year(p["capex"], p["fixed_om"], cap_cfg["discount_rate"], cap_cfg["life_years"])
              for p in cap_cfg["peakers"]}

    rows = []
    for key in runs.files:
        if not key.startswith("cut_"):
            continue
        _, sigma, margin, seed = key.split("_")
        kw = runs[key]
        short = np.where(in_window, np.maximum(cut - (base_kw - kw), 0.0), 0.0)
        z = float(((kw - base_kw) * flat).sum())
        for name, value in values.items():
            payment = cut * value
            penalty = shortfall_penalty(short, month, value / pen["hours_divisor"], payment,
                                        pen["monthly_cap_fraction"], pen["annual_cap_fraction"])
            rows.append(dict(sigma=float(sigma), margin_kw=float(margin), seed=int(seed), peaker=name,
                             value_aed_per_kw=round(value, 1), payment_aed=round(payment), z_aed=round(z),
                             short_kwh=round(short.sum(), 1), penalty_aed=round(penalty),
                             net_aed=round(payment - z - penalty)))
    df = pd.DataFrame(rows).sort_values(["peaker", "sigma", "margin_kw", "seed"])
    df.to_csv(ROOT / "results" / "mpc_penalty.csv", index=False)

    mean = df.groupby(["peaker", "sigma", "margin_kw"], sort=False)[["z_aed", "penalty_aed", "net_aed", "payment_aed"]].mean()
    mean["cost_aed"] = mean.z_aed + mean.penalty_aed
    print(f"penalty rate = capacity value / {pen['hours_divisor']:g} h; caps {pen['monthly_cap_fraction']:g} x month, {pen['annual_cap_fraction']:g} x year")
    print(mean.astype(int).to_string())
    best = mean.reset_index().loc[lambda d: d.groupby(["peaker", "sigma"]).cost_aed.idxmin()]
    print("\nmargin with the lowest Z + penalty (mean of seeds):")
    money = ["z_aed", "penalty_aed", "net_aed", "payment_aed"]
    print(best[["peaker", "sigma", "margin_kw"] + money].astype({c: int for c in money}).to_string(index=False))


if __name__ == "__main__":
    main()
