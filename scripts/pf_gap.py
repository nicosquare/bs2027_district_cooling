"""How far from optimal are the perfect-forecast runs that hit the time limit?

Re-solves every PF run of ``results/comparison.csv`` whose status is ``maxTimeLimit``, twice with the
original settings (one thread, same gap target): at the original limit and at ``--long-s`` (3 h). Each row
gives the replayed saving, the solver's bound and MIP gap, and the largest saving the bound allows:
``saving_bound_pct = saving_pct + 100 * (objective - best_bound) / base_cost``.

    uv run python scripts/pf_gap.py --workers 4      # on the compute node, detached
"""

from __future__ import annotations

import argparse
import csv
from multiprocessing import Pool

import pandas as pd

import controller_comparison as cc
from controller_comparison import ROOT, jobs_for, week_start
from mpc_events import year_arrays

OUT = ROOT / "results" / "pf_gap.csv"


def solve(task):
    job, limit = task
    seen = {}
    original = cc.perfect_forecast

    def pf(*args, **kwargs):  # same call as the comparison, with this limit; keeps the schedule
        seen["s"] = original(*args, **{**kwargs, "time_limit_s": limit})
        return seen["s"]

    cc.perfect_forecast = pf
    try:
        row = cc.run(job)
    finally:
        cc.perfect_forecast = original
    s = seen["s"]
    return {**{k: row[k] for k in ("weather", "week_start", "window", "tariff", "saving_pct", "cost_aed",
                                    "base_cost_aed", "solver_status", "seconds")},
            "time_limit_s": limit, "objective": round(s.objective, 1), "best_bound": round(s.best_bound, 1),
            "mip_gap_pct": round(100 * s.mip_gap, 4),
            "saving_bound_pct": round(row["saving_pct"] + 100 * (s.objective - s.best_bound) / row["base_cost_aed"], 3)}


def tasks(short_s: float, long_s: float) -> list[tuple]:
    cfg, sc = year_arrays("tmy")[:2]
    window = tuple(cfg["incentive"]["peak_window_h"])
    done = pd.read_csv(ROOT / "results" / "comparison.csv")
    hit = {(r.weather, r.week_start, r.tariff) for r in done[(done.controller == "PF")
                                                            & (done.solver_status == "maxTimeLimit")].itertuples()}
    jobs = [j for j in jobs_for(cfg, sc, window)
            if j[3] == "PF" and (j[0], week_start(j[1]), j[2]["tariff"]) in hit]
    assert len(jobs) == len(hit), (len(jobs), len(hit))
    return [(j, lim) for lim in (short_s, long_s) for j in jobs]  # all short solves first


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--long-s", type=float, default=3 * 3600.0)
    args = p.parse_args()
    cfg, sc = year_arrays("tmy")[:2]
    todo = tasks(float(sc["comparison"]["pf_time_limit_s"]), args.long_s)
    if OUT.exists():  # resume after a crash
        have = {(r.week_start, r.tariff, float(r.time_limit_s)) for r in pd.read_csv(OUT).itertuples()}
        todo = [t for t in todo if (week_start(t[0][1]), t[0][2]["tariff"], float(t[1])) not in have]
    print(f"{len(todo)} solves to run", flush=True)
    with Pool(args.workers, maxtasksperchild=1) as pool, OUT.open("a", newline="") as f:
        writer = None
        for i, row in enumerate(pool.imap_unordered(solve, todo, chunksize=1), 1):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if f.tell() == 0:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"{i}/{len(todo)} {row['week_start']} {row['tariff']} {row['time_limit_s']:.0f} s: "
                  f"gap {row['mip_gap_pct']} %", flush=True)


if __name__ == "__main__":
    main()
