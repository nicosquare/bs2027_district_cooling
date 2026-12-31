"""Hourly PV output for actual years from PVGIS ``seriescalc``.

The typical-year path lives in :mod:`dclib.weather.tmy`; this one
serves single actual years (2005-2023 for PVGIS-SARAH3 in API v5.3). PVGIS
stamps each hourly value at HH:10 UTC (e.g. ``20230101:1210``); the parsed
series keeps those instants in UTC so callers decide how to align them.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
import json
from urllib.parse import urlencode
import urllib.request

import pandas as pd

from dclib.market._http import open_bounded

PVGIS_SERIES_ENDPOINT = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"
_MAX_BYTES = 20 * 1024 * 1024


def pvgis_series_url(
    *,
    latitude: float,
    longitude: float,
    year: int,
    peak_power_kw: float = 1.0,
    loss_percent: float = 14.0,
    tilt_deg: float = 35.0,
    azimuth_deg: float = 0.0,
) -> str:
    """``azimuth_deg`` follows PVGIS ``aspect``: 0 is south, -90 east, 90 west."""

    query = urlencode(
        {
            "lat": latitude,
            "lon": longitude,
            "startyear": year,
            "endyear": year,
            "pvcalculation": 1,
            "peakpower": peak_power_kw,
            "loss": loss_percent,
            "angle": tilt_deg,
            "aspect": azimuth_deg,
            "outputformat": "json",
        }
    )
    return f"{PVGIS_SERIES_ENDPOINT}?{query}"


def fetch_pvgis_series(
    *, transport: Callable[[str], bytes] | None = None, **request: float
) -> bytes:
    """Raw PVGIS JSON for the request described by :func:`pvgis_series_url`."""

    return (transport or _https_get)(pvgis_series_url(**request))


def parse_pvgis_series(payload: bytes) -> pd.Series:
    """PV power in W, indexed by the UTC instants PVGIS reports."""

    hourly = json.loads(payload)["outputs"]["hourly"]
    index = pd.DatetimeIndex(
        [datetime.strptime(row["time"], "%Y%m%d:%H%M").replace(tzinfo=UTC) for row in hourly],
        name="time_utc",
    )
    return pd.Series([float(row["P"]) for row in hourly], index=index, name="pv_w")


def _https_get(url: str) -> bytes:
    response = open_bounded(urllib.request.Request(url), timeout=120.0, max_bytes=_MAX_BYTES)
    if response.status != 200:
        raise RuntimeError(f"PVGIS returned HTTP {response.status}: {response.body[:200]!r}")
    return response.body


__all__ = ["fetch_pvgis_series", "parse_pvgis_series", "pvgis_series_url"]
