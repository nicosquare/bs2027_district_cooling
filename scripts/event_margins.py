"""Experiment B: planning margin chosen out of sample (two folds of alternate weeks).

    uv run python scripts/event_margins.py

For MPC and the surrogate, per controller, forecast error, warning and event length (all known before an event),
the margin is the smallest tested one with no missed hour in at least TARGET of the TMY cases of one fold; it is
then scored on the other fold (TMY cases and, as a stress test never used for the choice, the heat cases). If no
margin reaches the target, the largest is taken and flagged. The rule RB-E needs no margin (0 kW).
Folds are those of the event surrogate (``mpc_events.fold``: first event day // 7 % 2, day of year from 0).
Writes results/event_margins.csv (choices) and results/event_margins_runs.csv (held-out runs at their margin).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TARGET = 0.95
KEYS = ["controller", "sigma", "notice_h", "event_days"]


def load_runs() -> pd.DataFrame:
    from credit import events  # extra cost credited for the cooling left at the end (scripts/credit.py)

    e = pd.concat([events(f) for f in ("mpc_events", "events_sur", "events_rule")])
    e["fold"] = (pd.to_datetime(e.first_day).dt.day_of_year - 1) // 7 % 2
    e["ok"] = e.violation_hours == 0
    return e.reset_index(drop=True)


def choose(train: pd.DataFrame, target: float = TARGET) -> pd.DataFrame:
    """Smallest margin whose share of cases with no miss reaches ``target``, per KEYS; else the largest margin."""

    share = train.groupby(KEYS + ["margin_kw"]).ok.mean().rename("train_share").reset_index()
    hit = share[share.train_share >= target].sort_values("margin_kw").groupby(KEYS).head(1)
    top = share.sort_values("margin_kw").groupby(KEYS).tail(1)
    out = pd.concat([hit, top[~top.set_index(KEYS).index.isin(hit.set_index(KEYS).index)]])
    out["reached"] = out.train_share >= target
    return out.reset_index(drop=True)


def cross_validate(e: pd.DataFrame, target: float = TARGET) -> tuple[pd.DataFrame, pd.DataFrame]:
    fc = e[e.controller != "RB-E"]
    choices, runs = [], []
    for test_fold in (0, 1):
        c = choose(fc[(fc.weather == "tmy") & (fc.fold != test_fold)], target).assign(test_fold=test_fold)
        choices.append(c)
        held = fc[fc.fold == test_fold].merge(c[KEYS + ["margin_kw"]], on=KEYS + ["margin_kw"])
        runs.append(held)
    rule = e[(e.controller == "RB-E") & (e.margin_kw == 0)]
    return pd.concat(choices, ignore_index=True), pd.concat(runs + [rule], ignore_index=True)


def _self_check() -> None:
    t = pd.DataFrame({"controller": "MPC", "sigma": 0.1, "notice_h": 24, "event_days": 1,
                      "margin_kw": [0, 0, 500, 500, 1000, 1000], "ok": [False, False, True, False, True, True]})
    c = choose(t, 0.95)
    assert c.margin_kw.tolist() == [1000] and c.reached.all()
    c = choose(t[t.margin_kw < 1000], 0.95)
    assert c.margin_kw.tolist() == [500] and not c.reached.any()


def main() -> None:
    _self_check()
    choices, runs = cross_validate(load_runs())
    choices.to_csv(RES / "event_margins.csv", index=False)
    runs.to_csv(RES / "event_margins_runs.csv", index=False)
    g = runs.groupby(["weather", "event_days", "notice_h", "controller", "sigma"]).agg(
        ok=("ok", "mean"), cost=("extra_cost_aed", "mean"), margin=("margin_kw", "mean"))
    print(choices.sort_values(KEYS + ["test_fold"]).to_string(index=False))
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
