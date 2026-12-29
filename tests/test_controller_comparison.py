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


def test_sensitivity_variants_parse_and_size() -> None:
    from controller_comparison import parse_variant, sensitivity_jobs

    cfg, sc = year_arrays("tmy")[:2]
    assert parse_variant("tank.capacity_rth=7500", cfg) == ((("tank", "capacity_rth", 7500.0),), None, None)
    assert parse_variant("window=20-24", cfg) == ((), (20, 24), None)
    assert len(sensitivity_jobs(cfg, sc, (18, 22), None)) == 17 * 3 * 5
    assert len(sensitivity_jobs(cfg, sc, (18, 22), 2.0)) == 17 * 5
    for v in sc["sensitivity"]["variants"]:
        for section, key, _ in parse_variant(v, cfg)[0]:
            assert key in cfg[section]
    # an override reaches the plant and the no-tank baseline
    small = year_arrays("tmy", (("chillers", "rated_kw_per_rt", 0.476),))
    assert small[0]["chillers"]["rated_kw_per_rt"] == 0.476 and small[5].sum() < year_arrays("tmy")[5].sum()


def test_surrogate_folds_alternate_weeks_and_staging_keeps_observe() -> None:
    from controller_comparison import fold, surrogate_jobs

    cfg, sc = year_arrays("tmy")[:2]
    assert [fold(sc, d0) for _, d0 in weeks(sc)[:4]] == [0, 1, 0, 1]
    jobs = surrogate_jobs(cfg, sc, (18, 22))
    assert len(jobs) == (17 + 1) * len(sc["surrogate"]["tariffs"]) * 10  # TMY weeks and the heat week
    assert sum(j[0] == "heat" for j in jobs) == len(sc["surrogate"]["tariffs"]) * 10

    def request(t, soc):
        return 0.0

    request.observe = lambda t, kw: None
    assert staged(build_plant(cfg), request, np.ones(3), np.ones(3)).observe is request.observe


def test_event_rule_holds_the_cap_and_pays_for_its_charge() -> None:
    from mpc_events import run

    for notice in (24, 6):
        row = run(("tmy", (200,), notice, 0.0, 0.0, 0, "RB-E"))
        assert row["controller"] == "RB-E" and row["violation_hours"] == 0 and row["unmet_rth"] == 0.0
        assert row["extra_cost_aed"] > 0.0  # flat tariff: stored cooling costs energy, billed from the run start
        assert row["end_soc_rth"] >= 0.0 and row["extra_cost_aed"] <= row["extra_cost_raw_aed"]


def test_event_surrogate_inputs_carry_announced_events() -> None:
    from mpc_events import fold, run
    from open_energy_lab.district_cooling import EVENT_FEATURE_NAMES, surrogate_features

    assert fold((200,)) != fold((207,)) and fold((200,)) == fold((214,))
    _, trace, x = run(("tmy", (200,), 24, 0.0, 0.0, 0, "RB-E"), keep=True)
    names = list(x.feature_names)
    assert names[-3:] == list(EVENT_FEATURE_NAMES)
    start = 24 * 2 + 18  # the event opens after the 2 warm-up days, at 18:00
    before = dict(zip(names, surrogate_features(x, start - 25, 0.0, 0.0, 0.0)))
    after = dict(zip(names, surrogate_features(x, start - 24, 0.0, 0.0, 0.0)))
    assert before["event_cut_kw"] == 0.0 and (after["hours_to_event"], after["event_cut_kw"]) == (24, 1500.0)
