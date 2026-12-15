import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from controller_comparison import best_units, staged, tariffs, weeks  # noqa: E402
from mpc_events import year_arrays  # noqa: E402

from bs2027_district_cooling.plant import build_plant


def test_weeks_and_weekly_demand_rates() -> None:
    cfg, sc = year_arrays("tmy")[:2]
    w = weeks(sc)
    assert len(w) == 18 and w[0] == ("tmy", 151) and w[16] == ("tmy", 263) and w[-1] == ("heat", 219)
    rates = {t["tariff"]: t for t in tariffs(cfg, sc)}
    assert len(rates) == 10
    # Lazard low: 385.5 AED/kW-yr -> /12 per month -> x 7 x 12 / 365 per week
    both = rates["both|Lazard gas peaking low"]
    assert both["own"] == both["grid"] == pytest.approx(385.5 * 7 / 365, rel=1e-3)
    assert rates["own_peak|Lazard gas peaking low"]["grid"] == 0.0


def test_rules_get_the_best_staging_for_what_the_tank_can_deliver() -> None:
    cfg = year_arrays("tmy")[0]
    plant = build_plant(cfg)
    c = plant.chillers
    n = best_units(plant, 5000.0, 1.0)
    kw = c.electric_kw(n, 5000.0 / (n * c.unit_capacity_rt), 1.0)
    assert all(kw <= c.electric_kw(m, 5000.0 / (m * c.unit_capacity_rt), 1.0) + 1e-9
               for m in range(1, c.units + 1) if c.min_plr <= 5000.0 / (m * c.unit_capacity_rt) <= 1.0)
    # an empty tank cannot discharge: staging follows the load, not load - request
    policy = staged(plant, np.full(1, -3000.0), np.full(1, 9000.0), np.ones(1))
    assert policy(0, 0.0) == (-3000.0, best_units(plant, 9000.0, 1.0))


def test_a_relaunch_skips_runs_already_written() -> None:
    from controller_comparison import pending

    tou = {"tariff": "tou_1.3"}
    jobs = [("tmy", 151, tou, "MPC", 0.1, 2, (18, 22)), ("tmy", 151, tou, "MPC", 0.1, 3, (18, 22))]
    done = pd.DataFrame([{"weather": "tmy", "week_start": "2027-06-01", "tariff": "tou_1.3", "controller": "MPC",
                          "sigma": 0.1, "seed": 2}])
    assert pending(jobs, done) == jobs[1:]


def test_scenario_mpc_jobs() -> None:
    from controller_comparison import scenario_jobs

    cfg, sc = year_arrays("tmy")[:2]
    jobs = scenario_jobs(cfg, sc, (18, 22))
    assert len(jobs) == 18 * 8 * 9 and {j[3] for j in jobs} == {"SMPC"} and min(j[4] for j in jobs) > 0
