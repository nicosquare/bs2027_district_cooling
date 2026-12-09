"""Dubai International station data (NOAA Integrated Surface Database) to check the TMY's
diurnal wet-bulb (spec decision 10).

Hourly METAR reports (FM-15) on the full hour, air and dew-point temperature with quality
codes 1 or 5 (passed all checks); relative humidity from the Magnus formula, wet-bulb
from Stull's fit, hours shifted from UTC to local time (UTC+4, no daylight saving).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np

from open_energy_lab.district_cooling import wet_bulb_stull

STATION = "41194099999"  # Dubai International
ISD_URL = "https://www.ncei.noaa.gov/access/services/data/v1"
UTC_OFFSET_H = 4


def isd_temperature_c(field: str) -> float:
    """ISD ``TMP``/``DEW`` field such as ``"+0324,1"``: tenths of a degree and a quality code.

    Missing values (``+9999``) and codes other than 1 or 5 give NaN.
    """

    value, quality = field.split(",")
    if value.lstrip("+-") == "9999" or quality not in ("1", "5"):
        return float("nan")
    return int(value) / 10.0


def relative_humidity_pct(dry_bulb_c, dew_point_c):
    """Magnus formula (Alduchov and Eskridge 1996 coefficients)."""

    a, b = 17.625, 243.04
    t, td = np.asarray(dry_bulb_c, float), np.asarray(dew_point_c, float)
    return 100.0 * np.exp(a * td / (b + td) - a * t / (b + t))


def fetch_reports(years, months, cache_path: str | Path, allow_network: bool = False) -> list[dict]:
    """Raw ISD reports for the station, cached as JSON (``data/`` is not tracked)."""

    cache = Path(cache_path)
    if cache.exists():
        return json.loads(cache.read_text())
    if not allow_network:
        raise FileNotFoundError(f"{cache} missing; rerun with allow_network=True")
    reports = []
    for year in years:
        query = urllib.parse.urlencode({
            "dataset": "global-hourly", "stations": STATION, "format": "json",
            "startDate": f"{year}-{min(months):02d}-01", "endDate": f"{year}-{max(months) + 1:02d}-01",
            "dataTypes": "TMP,DEW,REPORT_TYPE",
        })
        with urllib.request.urlopen(f"{ISD_URL}?{query}", timeout=120) as response:
            reports += [r for r in json.load(response) if int(r["DATE"][5:7]) in months]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(reports))
    return reports


def hourly_observations(reports: list[dict]) -> dict[str, np.ndarray]:
    """Full-hour METAR reports with valid temperature and dew point, on local hours."""

    rows = [
        (int(r["DATE"][11:13]), isd_temperature_c(r["TMP"]), isd_temperature_c(r["DEW"]))
        for r in reports
        if r.get("REPORT_TYPE", "").strip() == "FM-15" and r["DATE"][14:16] == "00"
    ]
    utc_hour, dry, dew = (np.array(c, dtype=float) for c in zip(*rows))
    keep = np.isfinite(dry) & np.isfinite(dew)
    rh = np.clip(relative_humidity_pct(dry[keep], dew[keep]), 1.0, 100.0)
    return {
        "hour": ((utc_hour[keep] + UTC_OFFSET_H) % 24).astype(int),
        "dry_bulb_c": dry[keep],
        "relative_humidity_pct": rh,
        "wet_bulb_c": wet_bulb_stull(dry[keep], rh),
    }


def profile_by_hour(hour, values) -> dict[str, np.ndarray]:
    """Mean, 10th and 90th percentile and count for each local hour 0..23."""

    hour, values = np.asarray(hour), np.asarray(values, float)
    groups = [values[hour == h] for h in range(24)]
    return {
        "mean": np.array([g.mean() for g in groups]),
        "p10": np.array([np.percentile(g, 10) for g in groups]),
        "p90": np.array([np.percentile(g, 90) for g in groups]),
        "count": np.array([g.size for g in groups]),
    }


def station_shaped(weather, offset_by_hour, months):
    """Sensitivity case (spec decision 10): TMY wet-bulb plus the station-minus-TMY mean
    offset for each local hour, in ``months`` only.

    Pass the result to ``temperature_factor`` only; the load model stays on the TMY it was
    calibrated to.
    """

    shift = np.where(np.isin(weather.month, months), np.asarray(offset_by_hour, float)[weather.hour], 0.0)
    return dataclasses.replace(weather, wet_bulb_c=weather.wet_bulb_c + shift)
