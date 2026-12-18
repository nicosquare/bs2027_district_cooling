"""Rule settings chosen out of sample (experiment C).

The free setting of each rule (RB-TS night-charge ceiling x SOC floor, RB-L chiller set point) was chosen on
the 17 test weeks it is scored on. Here every grid value is replayed on every week, tariff and both windows;
the setting is chosen as before (best mean credited saving over flat, time-of-use 1.3 and the own-peak and
grid-peak charges at the low rate, main window) but on one fold of alternate weeks (``controller_comparison.fold``,
the surrogate's folds), and scored on the other fold. Replays only; no solver.

Writes ``results/rule_settings_grid.csv`` (every replay), ``results/rule_settings_cv.csv`` (chosen per fold) and
``results/rule_settings_heldout.csv``: every RB-TS and RB-L run of experiment C and of the sensitivity variants
replayed with the setting chosen on the other fold (full result rows, credited), which ``credit.comparison``
puts in place of the stored rows.

    uv run python scripts/rule_settings_cv.py --workers 8      # on the compute node
    uv run python scripts/rule_settings_cv.py --heldout-only    # reuse rule_settings_cv.csv
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

import controller_comparison as cc
from controller_comparison import ROOT, fold, jobs_for, parse_variant, sensitivity_jobs, set_overrides
from credit import cap_rate
from mpc_events import year_arrays

GRID = {"RB-TS": [{"rb_production_ceiling_rt": c, "rb_soc_floor_rth": f}
                  for c in np.arange(9000.0, 12001.0, 500.0) for f in (0.0, 2500.0, 5000.0)],
        "RB-L": [{"rbl_setpoint_rt": s} for s in np.arange(7000.0, 10001.0, 500.0)]}
SELECT = ["flat", "tou_1.3", "own_peak|Lazard gas peaking low", "grid_peak|Lazard gas peaking low"]
WINDOWS = {"18-22": (18, 22), "12-18": (12, 18)}


def replay(task):
    job, setting = task
    weather, d0 = job[0], job[1]
    cfg, sc, _, factor, *_ = year_arrays(weather)
    sc["comparison"].update(setting)  # this worker's cached scenario: the rules read their setting from it
    row, tr, *_ = cc.run(job, keep=True)
    warm = 24 * sc["weeks"]["warmup_days"]
    credit = float(tr.soc_rth[-1]) * cap_rate(cfg, factor[24 * d0 - warm:24 * d0 + 24 * 7])
    return {**{k: row[k] for k in cc.KEY}, "window": row["window"], **setting, "fold": fold(sc, d0),
            "saving_pct": row["saving_pct"] + 100 * credit / row["base_cost_aed"]}


def full_row(task):
    """One held-out run: the whole result row, credited, with the setting used."""

    source, job, setting = task
    weather, d0 = job[0], job[1]
    cfg, sc, _, factor, *_ = year_arrays(weather, cc.OVERRIDES)
    sc["comparison"].update(setting)
    row, tr, *_ = cc.run(job, keep=True)
    warm = 24 * sc["weeks"]["warmup_days"]
    credit = float(tr.soc_rth[-1]) * cap_rate(cfg, factor[24 * d0 - warm:24 * d0 + 24 * 7])
    return {"source": source, **row, **setting, "credit_aed": credit, "saving_raw_pct": row["saving_pct"],
            "saving_pct": row["saving_pct"] + 100 * credit / row["base_cost_aed"], "cost_aed": row["cost_aed"] - credit}


def heldout(cfg, sc, cv: pd.DataFrame, workers: int) -> None:
    def setting(ctl, d0):  # chosen on the fold the week is not in
        s = cv[(cv.controller == ctl) & (cv.train_fold == 1 - fold(sc, d0))].iloc[0]
        return {k: float(s[k]) for k in GRID[ctl][0]}

    groups = [(f"comparison{'' if w == (18, 22) else '_window_12_18'}", (), jobs_for(cfg, sc, w)) for w in WINDOWS.values()]
    for variant in sc["sensitivity"]["variants"]:
        overrides, win, tou = parse_variant(variant, cfg)
        jobs = sensitivity_jobs(cfg, sc, win or WINDOWS["18-22"], tou)
        groups.append(("sensitivity_" + variant.replace("=", "_"), overrides, jobs))
    parts = []
    for source, overrides, jobs in groups:
        tasks = [(source, j, setting(j[3], j[1])) for j in jobs if j[3] in GRID]
        with Pool(workers, initializer=set_overrides, initargs=(overrides,), maxtasksperchild=50) as pool:
            parts.append(pd.DataFrame(pool.map(full_row, tasks, chunksize=4)))
        print(f"{source}: {len(tasks)} held-out runs", flush=True)
    pd.concat(parts).to_csv(ROOT / "results" / "rule_settings_heldout.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--heldout-only", action="store_true")
    args = p.parse_args()
    cfg, sc = year_arrays("tmy")[:2]
    if args.heldout_only:
        heldout(cfg, sc, pd.read_csv(ROOT / "results" / "rule_settings_cv.csv"), args.workers)
        return
    tasks = []
    for window in WINDOWS.values():
        for job in jobs_for(cfg, sc, window):
            tasks += [(job, s) for s in GRID.get(job[3], [])]
    print(f"{len(tasks)} replays", flush=True)
    with Pool(args.workers, maxtasksperchild=50) as pool:
        g = pd.DataFrame(pool.map(replay, tasks, chunksize=8))
    g.to_csv(ROOT / "results" / "rule_settings_grid.csv", index=False)

    # check: the configured setting reproduces the stored (credited) saving of every rule run
    from credit import comparison

    stored = pd.concat([comparison("comparison"), comparison("comparison_window_12_18")])
    c = sc["comparison"]
    base = g[((g.controller == "RB-TS") & (g.rb_production_ceiling_rt == c["rb_production_ceiling_rt"])
              & (g.rb_soc_floor_rth == c["rb_soc_floor_rth"]))
             | ((g.controller == "RB-L") & (g.rbl_setpoint_rt == c["rbl_setpoint_rt"]))]
    m = base.merge(stored[cc.KEY + ["window", "saving_pct"]], on=cc.KEY + ["window"], suffixes=("", "_stored"))
    assert len(m) == len(base), (len(m), len(base))
    worst = float((m.saving_pct - m.saving_pct_stored).abs().max())
    print(f"configured settings vs stored: largest difference {worst:.4f} points", flush=True)
    assert worst < 1e-3

    out = []
    for ctl, grid in GRID.items():
        keys = list(grid[0])
        sel = g[(g.controller == ctl) & (g.weather == "tmy") & (g.window == "18-22") & g.tariff.isin(SELECT)]
        for train in (0, 1):
            means = sel[sel.fold == train].groupby(keys).saving_pct.mean()
            best = dict(zip(keys, means.idxmax() if len(keys) > 1 else (means.idxmax(),)))
            out.append({"controller": ctl, "train_fold": train, **best, "train_mean_pct": round(means.max(), 3)})
    cv = pd.DataFrame(out)
    cv.to_csv(ROOT / "results" / "rule_settings_cv.csv", index=False)
    print(cv.to_string())
    heldout(cfg, sc, cv, args.workers)


if __name__ == "__main__":
    main()
