"""Diurnal summer wet-bulb: Dubai International station (NOAA ISD) against the PVGIS TMY.

    uv run python scripts/station_wet_bulb.py          # uses data/ caches
    uv run python scripts/station_wet_bulb.py --fetch  # downloads missing station data

Writes results/station_wet_bulb.csv (untracked), prints the hourly table and the sensitivity
case: chiller temperature factor night (00-05) over afternoon (12-16) and the break-even
peak/off-peak price ratio (factor ratio / round-trip efficiency), TMY against station-shaped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bs2027_district_cooling.inputs import load_weather
from bs2027_district_cooling.plant import load_config, temperature_factor
from bs2027_district_cooling.station import fetch_reports, hourly_observations, profile_by_hour, station_shaped

ROOT = Path(__file__).resolve().parents[1]
YEARS, MONTHS = range(2021, 2026), (7, 8)

parser = argparse.ArgumentParser()
parser.add_argument("--fetch", action="store_true", help="download station data if not cached")
args = parser.parse_args()

reports = fetch_reports(YEARS, MONTHS, ROOT / "data" / "dubai_isd_jul_aug_2021_2025.json", allow_network=args.fetch)
obs = hourly_observations(reports)
station = profile_by_hour(obs["hour"], obs["wet_bulb_c"])
station_dry = profile_by_hour(obs["hour"], obs["dry_bulb_c"])
weather = load_weather(ROOT / "data" / "dubai_tmy.json")
summer = np.isin(weather.month, MONTHS)
tmy = profile_by_hour(weather.hour[summer], weather.wet_bulb_c[summer])

rows = ["hour,station_wb_mean,station_wb_p10,station_wb_p90,station_db_mean,n,tmy_wb_mean,offset_k"]
rows += [
    f"{h},{station['mean'][h]:.2f},{station['p10'][h]:.2f},{station['p90'][h]:.2f},"
    f"{station_dry['mean'][h]:.2f},{station['count'][h]},{tmy['mean'][h]:.2f},{station['mean'][h] - tmy['mean'][h]:.2f}"
    for h in range(24)
]
out = ROOT / "results" / "station_wet_bulb.csv"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(rows) + "\n")
print("\n".join(rows))
for name, p in (("station", station), ("TMY", tmy)):
    lo, hi = int(np.argmin(p["mean"])), int(np.argmax(p["mean"]))
    print(f"{name}: min {p['mean'][lo]:.1f} C at {lo:02d}:00, max {p['mean'][hi]:.1f} C at {hi:02d}:00, "
          f"night 00-05 {p['mean'][:6].mean():.1f}, afternoon 12-16 {p['mean'][12:17].mean():.1f}")

config = load_config()
eta = config["tank"]["round_trip_efficiency"]
for name, w in (("TMY", weather), ("station-shaped", station_shaped(weather, station["mean"] - tmy["mean"], MONTHS))):
    f = profile_by_hour(w.hour[summer], temperature_factor(w, config)[summer])["mean"]
    ratio = f[:6].mean() / f[12:17].mean()
    print(f"{name}: chiller factor night/afternoon {ratio:.4f}, break-even price ratio {ratio / eta:.3f} at eta {eta}")
