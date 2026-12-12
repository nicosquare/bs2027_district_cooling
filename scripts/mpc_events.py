"""Demand-response events on the ordinary week (scenarios 4 and 5) under MPC with forecast error.

    uv run python scripts/mpc_events.py [--workers N]   # default 4 (shared-server limit)

The grid announces each event ``notice_h`` hours before its window opens. Until then the controller does not
know about it and plans for the flat tariff alone; from the notice on, it plans to the event cap - margin.
The cap is the no-tank baseline minus the cut in the event's window hours (as in the season runs).
The run starts ``warmup_days`` before the week from an empty tank; only the week is scored.
Writes results/mpc_events.csv (one row per run).
"""

from __future__ import annotations

import argparse
import datetime as dt
from multiprocessing import Pool
from pathlib import Path
import time
import tomllib

import numpy as np

from open_energy_lab.district_cooling import replay
from bs2027_district_cooling.incentive import energy_cost
from bs2027_district_cooling.plant import build_plant

from mpc_incentive import make_policy, setup

ROOT = Path(__file__).resolve().parents[1]
WEEK_H = 168


def event_days(window_load: np.ndarray, n: int) -> list[int]:
    """The n consecutive days (rows) with the highest total window load."""

    sums = np.convolve(window_load.sum(axis=1), np.ones(n), "valid")
    first = int(np.argmax(sums))
    return list(range(first, first + n))


def notified(policies, starts, notice_h):
    """Policy that uses ``policies[k]`` once k events are announced (events announced in order)."""

    def policy(t, soc):
        return policies[sum(s - notice_h <= t for s in starts)](t, soc)

    return policy


def week_setup():
    cfg, sc, load, factor, hour, in_window, flat, base_kw = setup()
    w = sc["weeks"]
    month, day = map(int, w["ordinary_start"].split("-"))
    first_month = cfg["incentive"]["season_months"][0]
    week0 = 24 * (dt.date(2027, month, day) - dt.date(2027, first_month, 1)).days
    start = week0 - 24 * w["warmup_days"]
    span = slice(start, week0 + WEEK_H + sc["mpc"]["horizon_h"])
    return cfg, sc, load[span], factor[span], hour[span], in_window[span], flat, base_kw[span], week0 - start


def run(job):
    days, notice, sigma, margin, seed = job
    cfg, sc, load, factor, hour, in_window, flat, base_kw, lead = week_setup()
    starts = [lead + 24 * d + cfg["incentive"]["peak_window_h"][0] for d in days]
    window = int(cfg["incentive"]["peak_window_h"][1] - cfg["incentive"]["peak_window_h"][0])
    cut = sc["events"]["cut_kw"]

    sc_cut = {**sc, "season": {**sc["season"], "firm_cut_kw": cut}}

    def policy_for(k):  # MPC that knows the first k events: cap = baseline - cut in their window hours
        known = np.zeros(load.size, bool)
        for s in starts[:k]:
            known[s:s + window] = True
        return make_policy(cfg, sc_cut, load, factor, hour, known, flat, base_kw, "cut", sigma, margin, seed)

    policy = notified([policy_for(k) for k in range(len(starts) + 1)], starts, notice)
    n = lead + WEEK_H
    t0 = time.perf_counter()
    trace = replay(build_plant(cfg), load[:n], factor[:n], policy, 0.0)
    event = np.zeros(n, bool)
    for s in starts:
        event[s:s + window] = True
    scored = slice(lead, n)
    short = np.maximum(cut - (base_kw[:n] - trace.total_kw)[event], 0.0)
    extra = energy_cost((trace.total_kw - base_kw[:n])[scored], np.full(WEEK_H, flat))
    return job, int(event.sum()), int((short > 1.0).sum()), float(short.sum()), float(short.max()), extra, float(trace.unmet_rt[scored].sum()), time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    workers = parser.parse_args().workers
    cfg, sc, load, *_, lead = week_setup()
    e, seeds = sc["events"], sc["forecast"]["seeds"]
    lo, hi = cfg["incentive"]["peak_window_h"]
    window_load = load[lead:lead + WEEK_H].reshape(7, 24)[:, lo:hi]
    jobs = []
    for n in (e["single_days"], e["repeated_days"]):
        days = tuple(event_days(window_load, n))
        for notice in e["notice_h"]:
            jobs.append((days, notice, 0.0, 0.0, 0))
            jobs += [(days, notice, sg, mg, sd) for sd in seeds for sg in sc["forecast"]["sigma_at_24h"] if sg > 0 for mg in e["cap_margin_kw"]]
    rows = ["event_days,notice_h,sigma,seed,margin_kw,event_hours,violation_hours,shortfall_kwh,worst_shortfall_kw,extra_cost_aed,unmet_rth"]
    with Pool(workers) as pool:
        for i, (job, hours, viol, short, worst, extra, unmet, secs) in enumerate(pool.imap_unordered(run, jobs), 1):
            days, notice, sg, mg, sd = job
            rows.append(f"{'-'.join(map(str, days))},{notice},{sg},{sd},{mg:.0f},{hours},{viol},{short:.1f},{worst:.0f},{extra:.0f},{unmet:.1f}")
            print(f"{job}: {secs:.0f} s, violations {viol}/{hours} ({i}/{len(jobs)})", flush=True)
    (ROOT / "results" / "mpc_events.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
