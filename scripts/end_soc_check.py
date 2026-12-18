"""Diagnostic: how much would an end-of-run tank credit change the tariff results?

Replays every rule and surrogate run of experiment C (main window, 12-18 window, surrogate file) and every
RB-TS run of the sensitivity variants, checks
that each replay reproduces the stored saving, and records the cooling left in the tank at the end.
Two credit rates per run, in AED per RT-h left:

- ``avg``: experiment B's rate, the no-tank plant's average kWh per RT-h over the run times the flat price;
- ``cap``: ``credit.cap_rate``, the rate the paper uses (see scripts/credit.py).

Writes ``results/end_soc_check.csv``; nothing else is changed. No solver is used.

    uv run python scripts/end_soc_check.py --workers 8      # on the compute node
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool

import pandas as pd

import controller_comparison as cc
from controller_comparison import RULES, ROOT, jobs_for, parse_variant, sensitivity_jobs, set_overrides, surrogate_jobs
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


def groups(cfg, sc) -> list[tuple[str, tuple, list]]:
    """(source, plant overrides, tasks): experiment C files, then every sensitivity variant (RB-TS only)."""

    main_window = tuple(cfg["incentive"]["peak_window_h"])
    out = []
    for source, window in SOURCES.items():
        window = window or main_window
        jobs = surrogate_jobs(cfg, sc, window) if source == "comparison_sur" else jobs_for(cfg, sc, window)
        out.append((source, (), [(source, j) for j in jobs if j[3] in RULES + ["SUR"]]))
    for variant in sc["sensitivity"]["variants"]:
        source = "sensitivity_" + variant.replace("=", "_")
        overrides, win, tou = parse_variant(variant, cfg)
        jobs = sensitivity_jobs(cfg, sc, win or main_window, tou)
        out.append((source, overrides, [(source, j) for j in jobs if j[3] in RULES]))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    cfg, sc = year_arrays("tmy")[:2]
    parts = []
    for source, overrides, todo in groups(cfg, sc):
        with Pool(args.workers, initializer=set_overrides, initargs=(overrides,), maxtasksperchild=20) as pool:
            part = pd.DataFrame(pool.map(check, todo, chunksize=4))
        # each replay must reproduce the stored saving, or the credit is applied to the wrong run
        stored = pd.read_csv(ROOT / "results" / f"{source}.csv")
        m = part.merge(stored[cc.KEY + ["saving_pct"]], on=cc.KEY, suffixes=("", "_stored"))
        worst = float((m.saving_pct - m.saving_pct_stored).abs().max())
        print(f"{source}: {len(part)} replays, largest saving difference vs stored {worst:.4f} points", flush=True)
        assert len(m) == len(part) and worst < 1e-3, source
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
