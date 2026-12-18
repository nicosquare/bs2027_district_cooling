"""How much cooling do MPC and scenario MPC leave in the tank at the end of the scored week?

They get no end-of-run credit (scripts/credit.py). This re-runs a fixed random sample of their experiment C
runs (10 MPC runs per tariff, 12 scenario-MPC runs), records the end level and the credit it would earn at
the capped rate, and checks the rerun against the stored saving (time-limited solves may differ slightly).

    uv run python scripts/mpc_end_soc.py --workers 4      # on the compute node, detached
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

import controller_comparison as cc
from controller_comparison import ROOT, jobs_for, scenario_jobs
from credit import cap_rate
from mpc_events import year_arrays

OUT = ROOT / "results" / "mpc_end_soc.csv"


def sample(cfg, sc, window, seed: int = 20261218) -> list[tuple]:
    rng = np.random.default_rng(seed)
    mpc = [j for j in jobs_for(cfg, sc, window) if j[3] == "MPC"]
    out = []
    for tariff in dict.fromkeys(j[2]["tariff"] for j in mpc):
        group = [j for j in mpc if j[2]["tariff"] == tariff]
        out += [group[i] for i in rng.choice(len(group), 10, replace=False)]
    smpc = scenario_jobs(cfg, sc, window)
    return out + [smpc[i] for i in rng.choice(len(smpc), 12, replace=False)]


def one(job):
    row, tr, *_ = cc.run(job, keep=True)
    cfg, sc, _, factor, *_ = year_arrays(job[0])
    warm = 24 * sc["weeks"]["warmup_days"]
    rate = cap_rate(cfg, factor[24 * job[1] - warm:24 * job[1] + 24 * 7])
    end = float(tr.soc_rth[-1])
    return {**{k: row[k] for k in cc.KEY}, "saving_pct": row["saving_pct"], "end_soc_rth": round(end, 1),
            "credit_pct": round(100 * end * rate / row["base_cost_aed"], 4), "seconds": row["seconds"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    cfg, sc = year_arrays("tmy")[:2]
    jobs = sample(cfg, sc, tuple(cfg["incentive"]["peak_window_h"]))
    print(f"{len(jobs)} runs", flush=True)
    with Pool(args.workers, maxtasksperchild=5) as pool:
        out = pd.DataFrame(pool.map(one, jobs, chunksize=1))
    stored = pd.concat([pd.read_csv(ROOT / "results" / f) for f in ("comparison.csv", "comparison_smpc.csv")])
    out = out.merge(stored[cc.KEY + ["saving_pct"]], on=cc.KEY, suffixes=("", "_stored"), validate="one_to_one")
    assert len(out) == len(jobs)
    out.to_csv(OUT, index=False)
    print(out.groupby("controller").agg(end_soc_mean=("end_soc_rth", "mean"), end_soc_max=("end_soc_rth", "max"),
                                        credit_max_pct=("credit_pct", "max")).to_string())
    print("largest |rerun - stored| saving, points:", float((out.saving_pct - out.saving_pct_stored).abs().max()))


if __name__ == "__main__":
    main()
