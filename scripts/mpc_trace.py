"""Hourly trace of one MPC season run, for diagnosis.

    uv run python scripts/mpc_trace.py cut 0.0 0      # kind, sigma, margin (cut) or ratio (tou)

Records, for every hour, what the controller planned for that hour (chillers, kW, tank flow) next to
what the replay did. Writes results/mpc_trace_<kind>_<sigma>_<value>.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import open_energy_lab.district_cooling.controllers as controllers
from open_energy_lab.district_cooling import replay
from bs2027_district_cooling.plant import build_plant

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mpc_incentive import ROOT, make_policy, setup  # noqa: E402

PLANS: list = []
_solve = controllers.perfect_forecast


def recording(*args, **kwargs):
    plan = _solve(*args, **kwargs)
    PLANS.append((plan.chillers_on[0], plan.total_kw[0], plan.tank_rt[0], args[1][0], plan.cap_excess_kw[0]))
    return plan


def main() -> None:
    kind, sigma, value = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    cfg, sc, load, factor, hour, in_window, flat, base_kw = setup()
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else sc["forecast"]["seed"]
    controllers.perfect_forecast = recording
    policy = make_policy(cfg, sc, load, factor, hour, in_window, flat, base_kw, kind, sigma, value, seed)
    cap = np.where(in_window, base_kw - sc["season"]["firm_cut_kw"], np.inf) if kind == "cut" else None
    tr = replay(build_plant(cfg), load, factor, policy, 0.0)
    plan = np.array(PLANS)
    cols = {
        "t": np.arange(load.size), "day": np.arange(load.size) // 24, "hour": hour, "window": in_window.astype(int),
        "load_rt": load, "forecast_rt": plan[:, 3], "base_kw": base_kw,
        "cap_kw": np.full(load.size, np.nan) if cap is None else cap,
        "plan_chillers": plan[:, 0], "plan_kw": plan[:, 1], "plan_tank_rt": plan[:, 2], "plan_excess_kw": plan[:, 4],
        "chillers": tr.chillers_on, "kw": tr.total_kw, "tank_rt": tr.tank_rt, "soc_rth": tr.soc_rth,
        "bypass_rt": tr.bypass_rt, "unmet_rt": tr.unmet_rt,
    }
    out = ROOT / "results" / f"mpc_trace_{kind}_{sigma}_{value:g}_seed{seed}.csv"
    np.savetxt(out, np.column_stack(list(cols.values())), delimiter=",", header=",".join(cols), comments="", fmt="%.3f")
    print("wrote", out)


if __name__ == "__main__":
    main()
