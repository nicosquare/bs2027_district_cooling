"""End-of-run tank credit, applied when results are read (the stored result files are not changed).

Cooling left in the tank at the end of a run was paid for but not used. It is credited at the cheapest the
plant could have made one more RT-h during the run: the lowest part-load slope at the run's coolest hour,
plus pumps and towers, times the flat price (the cheapest price in every tariff). Storing cooling costs at
least this much, so no controller gains by ending fuller, and an empty end stays optimal for the perfect
forecast.

- Experiment C: the end level of rule and surrogate runs comes from ``results/end_soc_check.csv``
  (``scripts/end_soc_check.py`` replays them), that of MPC and SMPC runs from ``results/end_soc_solved.csv``
  (``end_soc_check.py --solved`` re-solves them). PF gets no credit: an empty end is optimal for it.
- Experiment B: every run stores its end level; the credit is recomputed here at the capped rate.

RB-TS and RB-L rows are replaced by runs with their setting chosen out of sample
(``results/rule_settings_heldout.csv``, ``scripts/rule_settings_cv.py``).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
KEY = ["weather", "week_start", "tariff", "controller", "sigma", "seed"]
CREDITED = ("RB-", "SUR", "MPC", "SMPC")


def cap_rate(cfg, factor: np.ndarray) -> float:
    """AED per RT-h left: cheapest marginal kWh per RT-h over ``factor`` (one run) times the flat price."""

    c = cfg["chillers"]
    slope = float(np.min(np.diff(c["power_fraction"]) / np.diff(c["plr_points"])))  # convex: first segment
    kwh_per_rth = c["rated_kw_per_rt"] * float(np.min(factor)) * slope + cfg["auxiliaries"]["kw_per_rt"]
    return kwh_per_rth * cfg["tariff"]["flat_aed_per_kwh"]


def comparison(name: str) -> pd.DataFrame:
    """``results/<name>.csv`` (experiment C or sensitivity) with every run but PF credited.

    Adds ``saving_raw_pct`` and ``credit_aed``; ``saving_pct`` and ``cost_aed`` include the credit."""

    d = pd.read_csv(RES / f"{name}.csv")
    e = pd.concat([pd.read_csv(RES / f) for f in ("end_soc_check.csv", "end_soc_solved.csv")])
    e = e[e.source == name][KEY + ["end_soc_rth", "rate_cap_aed_per_rth"]]
    d = d.merge(e, on=KEY, how="left", validate="one_to_one")
    credited = d.controller.str.startswith(CREDITED)
    missing = credited & d.end_soc_rth.isna()
    assert not missing.any(), f"{name}: {missing.sum()} credited runs without an end level"
    d["credit_aed"] = (d.end_soc_rth * d.rate_cap_aed_per_rth).where(credited, 0.0)
    d["saving_raw_pct"] = d.saving_pct
    d["saving_pct"] = d.saving_pct + 100 * d.credit_aed / d.base_cost_aed
    d["cost_aed"] = d.cost_aed - d.credit_aed
    d = d.drop(columns=["end_soc_rth", "rate_cap_aed_per_rth"])
    # RB-TS and RB-L with their setting chosen on the other fold (scripts/rule_settings_cv.py), already credited
    h = pd.read_csv(RES / "rule_settings_heldout.csv")
    h = h[h.source == name]
    if len(h):
        tuned = d.controller.isin(h.controller.unique())
        assert tuned.sum() == len(h), f"{name}: {tuned.sum()} stored vs {len(h)} held-out rule runs"
        d = pd.concat([d[~tuned], h[d.columns]], ignore_index=True)
    return d


@cache
def _event_rates() -> dict:
    from mpc_events import year_arrays

    out = {}
    for weather in ("tmy", "heat"):
        cfg, sc, _, factor, *_ = year_arrays(weather)
        out[weather] = (cfg, sc, factor)
    return out


def events(name: str) -> pd.DataFrame:
    """``results/<name>.csv`` (experiment B) with ``extra_cost_aed`` credited at the capped rate.

    The stored credit used the no-tank plant's average kWh per RT-h, which includes its fixed base kW."""

    import datetime as dt

    from mpc_events import YEAR

    d = pd.read_csv(RES / f"{name}.csv")
    rates = {}
    for weather, first, days in d[["weather", "first_day", "event_days"]].drop_duplicates().itertuples(index=False):
        cfg, sc, factor = _event_rates()[weather]
        d0 = (dt.date.fromisoformat(first) - dt.date(YEAR, 1, 1)).days
        run = slice(24 * (d0 - sc["weeks"]["warmup_days"]), 24 * (d0 + days + sc["events"]["after_days"]))
        rates[(weather, first, days)] = cap_rate(cfg, factor[run])
    rate = np.array([rates[k] for k in zip(d.weather, d.first_day, d.event_days)])
    d["extra_cost_stored_aed"] = d.extra_cost_aed
    d["extra_cost_aed"] = d.extra_cost_raw_aed - d.end_soc_rth * rate
    return d
