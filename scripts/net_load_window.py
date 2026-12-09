"""Summer (June-September) net load = demand - PV by local hour, and the 5-hour peak window.

    uv run python scripts/net_load_window.py

Writes results/net_load_window.csv (untracked).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bs2027_district_cooling.inputs import load_weather
from bs2027_district_cooling.netload import best_window, demand_shape, pv_kw_per_kw
from bs2027_district_cooling.plant import load_config

ROOT = Path(__file__).resolve().parents[1]
cfg = load_config()
n, months = cfg["net_load"], cfg["incentive"]["season_months"]
tmy = ROOT / "data" / "dubai_tmy.json"
weather = load_weather(tmy)
pv = pv_kw_per_kw(tmy, n["pv_tilt_deg"], n["pv_loss_fraction"])
summer = np.isin(weather.month, months)
pv_by_hour = np.array([pv[summer & (weather.hour == h)].mean() for h in range(24)])
demand = n["system_peak_mw"] * demand_shape()

rows = ["hour,demand_mw,pv_kw_per_kw," + ",".join(f"net_mw_pv_{mw:.0f}" for mw in n["pv_mw"])]
nets = {mw: demand - mw * pv_by_hour for mw in [0.0, *n["pv_mw"]]}
rows += [f"{h},{demand[h]:.0f},{pv_by_hour[h]:.3f}," + ",".join(f"{nets[mw][h]:.0f}" for mw in n["pv_mw"]) for h in range(24)]
out = ROOT / "results" / "net_load_window.csv"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(rows) + "\n")
print("\n".join(rows))
for mw, net in nets.items():
    start, end = best_window(net, n["window_length_h"])
    print(f"PV {mw:5.0f} MW: net peak {net.max():6.0f} MW at {int(np.argmax(net)):02d}:00, window {start:02d}:00-{end:02d}:00")
