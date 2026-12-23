"""Diagnostic: how much would an end-of-run tank credit change the tariff results?

Replays every rule and surrogate run of experiment C (main window, 12-18 window, surrogate file) and every
RB-TS run of the sensitivity variants, checks
that each replay reproduces the stored saving, and records the cooling left in the tank at the end.
Two credit rates per run, in AED per RT-h left:

- ``avg``: experiment B's rate, the no-tank plant's average kWh per RT-h over the run times the flat price;
- ``cap``: ``credit.cap_rate``, the rate the paper uses (see scripts/credit.py).

Writes ``results/end_soc_check.csv``; nothing else is changed. No solver is used.

``--solved`` re-solves every MPC and scenario-MPC run instead (experiment C, 12-18 window, sensitivity
variants; about 300 solver-hours) and appends each row to ``results/end_soc_solved.csv`` as it finishes, so a
relaunch resumes. The same check against the stored saving runs at the end.

    uv run python scripts/end_soc_check.py --workers 8      # on the compute node
    uv run python scripts/end_soc_check.py --solved --workers 4      # detached, at most 4 solves at once
"""

from __future__ import annotations

import argparse
import csv
from multiprocessing import Pool

import pandas as pd

import controller_comparison as cc
from controller_comparison import (RULES, ROOT, jobs_for, parse_variant, scenario_jobs, sensitivity_jobs, set_overrides,
                                   surrogate_jobs)
from credit import cap_rate
from mpc_events import year_arrays

SOURCES = {"comparison": None, "comparison_window_12_18": (12, 18), "comparison_sur": None}


def rates(job) -> tuple[float, float]:
    weather, d0 = job[0], job[1]
    cfg, sc, load, factor, _, base_kw = year_arrays(weather, cc.OVERRIDES)
    warm = 24 * sc["weeks"]["warmup_days"]
    run = slice(24 * d0 - warm, 24 * d0 + 24 * 7)
    avg_kwh_per_rth = float(base_kw[run].sum() / load[run].sum())
    return avg_kwh_per_rth * cfg["tariff"]["flat_aed_per_kwh"], cap_rate(cfg, factor[run])


def check(task):
    source, job = task
    row, tr, *_ = cc.run(job, keep=True)
    avg, cap = rates(job)
    return {"source": source, **{k: row[k] for k in cc.KEY}, "window": row["window"],
            "saving_pct": row["saving_pct"], "base_cost_aed": row["base_cost_aed"],
            "end_soc_rth": round(float(tr.soc_rth[-1]), 1), "rate_avg_aed_per_rth": round(avg, 4),
            "rate_cap_aed_per_rth": round(cap, 4)}


def groups(cfg, sc, solved: bool = False) -> list[tuple[str, tuple, list]]:
    """(source, plant overrides, tasks): experiment C files, then every sensitivity variant.

    Rule and surrogate runs by default; MPC and scenario-MPC runs with ``solved`` (scenario MPC last, the slowest)."""

    main_window = tuple(cfg["incentive"]["peak_window_h"])
    keep = ["MPC"] if solved else RULES + ["SUR"]
    sources = {"comparison": None, "comparison_window_12_18": (12, 18)} if solved else SOURCES
    out = []
    for source, window in sources.items():
        window = window or main_window
        jobs = surrogate_jobs(cfg, sc, window) if source == "comparison_sur" else jobs_for(cfg, sc, window)
        out.append((source, (), [(source, j) for j in jobs if j[3] in keep]))
    for variant in sc["sensitivity"]["variants"]:
        source = "sensitivity_" + variant.replace("=", "_")
        overrides, win, tou = parse_variant(variant, cfg)
        jobs = sensitivity_jobs(cfg, sc, win or main_window, tou)
        out.append((source, overrides, [(source, j) for j in jobs if j[3] in keep]))
    if solved:
        out.append(("comparison_smpc", (), [("comparison_smpc", j) for j in scenario_jobs(cfg, sc, main_window)]))
    return out


def verify(part: pd.DataFrame, source: str) -> None:
    """Each rerun must reproduce the stored saving, or the credit is applied to the wrong run."""

    stored = pd.read_csv(ROOT / "results" / f"{source}.csv")
    m = part.merge(stored[cc.KEY + ["saving_pct"]], on=cc.KEY, suffixes=("", "_stored"))
    worst = float((m.saving_pct - m.saving_pct_stored).abs().max())
    print(f"{source}: {len(part)} runs, largest saving difference vs stored {worst:.4f} points", flush=True)
    # scenario-MPC solves that hit their time limit may stop at a slightly different plan when re-solved:
    # 11 of 1,296 own-peak runs differ by up to 0.009 points (20 Dec re-solve); their end level is the rerun's
    tol = 1e-2 if source.endswith("_smpc") else 1e-3
    assert len(m) == len(part) and worst < tol, source


def solved(cfg, sc, workers: int) -> None:
    path = ROOT / "results" / "end_soc_solved.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["source"] + cc.KEY)
    for source, overrides, tasks in groups(cfg, sc, solved=True):
        todo = cc.pending([j for _, j in tasks], done[done.source == source])
        print(f"{source}: {len(tasks)} runs, {len(tasks) - len(todo)} already done", flush=True)
        if todo:
            with Pool(workers, initializer=set_overrides, initargs=(overrides,), maxtasksperchild=20) as pool, \
                    path.open("a", newline="") as f:
                writer = None
                for i, row in enumerate(pool.imap_unordered(check, [(source, j) for j in todo], chunksize=1), 1):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        if f.tell() == 0:
                            writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    if i % 50 == 0 or i == len(todo):
                        print(f"  {i}/{len(todo)}", flush=True)
        done = pd.read_csv(path)
        verify(done[done.source == source], source)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--solved", action="store_true", help="re-solve MPC and scenario MPC (results/end_soc_solved.csv)")
    args = p.parse_args()
    cfg, sc = year_arrays("tmy")[:2]
    if args.solved:
        solved(cfg, sc, args.workers)
        return
    parts = []
    for source, overrides, todo in groups(cfg, sc):
        with Pool(args.workers, initializer=set_overrides, initargs=(overrides,), maxtasksperchild=20) as pool:
            part = pd.DataFrame(pool.map(check, todo, chunksize=4))
        verify(part, source)
        parts.append(part)
    out = pd.concat(parts)
    for r in ("avg", "cap"):
        out[f"saving_{r}_pct"] = (out.saving_pct + 100 * out.end_soc_rth * out[f"rate_{r}_aed_per_rth"]
                                  / out.base_cost_aed).round(3)
    out.to_csv(ROOT / "results" / "end_soc_check.csv", index=False)
    print(out.groupby(["source", "controller"]).agg(end_soc_mean=("end_soc_rth", "mean"),
                                                   end_soc_max=("end_soc_rth", "max")).round(0).to_string())


if __name__ == "__main__":
    main()
