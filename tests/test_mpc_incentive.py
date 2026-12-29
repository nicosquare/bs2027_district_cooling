import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mpc_incentive import best_staging, clipped_errors, season_jobs  # noqa: E402

from open_energy_lab.district_cooling import Auxiliaries, ChillerGroup, Plant, Tank, replay


def test_clipped_errors_never_forecast_above_the_peak() -> None:
    load = np.array([90.0, 100.0, 80.0, 95.0])
    err = clipped_errors(load, 3, 0.5, 0.95, 0, peak_rt=100.0)
    for t in range(4):
        k = min(3, 4 - t)
        assert (load[t:t + k] * (1 + err[t, :k]) <= 100.0 + 1e-9).all()


def test_best_staging_uses_no_more_power_than_fewest_units() -> None:
    plant = Plant(
        chillers=ChillerGroup(units=3, unit_capacity_rt=100.0, rated_kw_per_rt=0.6,
                              plr_points=(0.2, 0.6, 1.0), power_fraction=(0.25, 0.55, 1.0), min_plr=0.2),
        tank=Tank(1.0, 0.0, 0.0, 0.0), auxiliaries=Auxiliaries(kw_per_rt=0.1, base_kw=0.0),
    )
    load = np.array([50.0, 150.0, 290.0])
    best = replay(plant, load, 1.0, np.zeros(3), 0.0, chillers_on=best_staging(plant, load, 1.0))
    fewest = replay(plant, load, 1.0, np.zeros(3), 0.0)
    assert best.unmet_rt.max() == 0.0
    assert (best.total_kw <= fewest.total_kw + 1e-9).all()
    assert best.chillers_on[1] == 3  # 150 RT: three units at half load beat two at 75 %


def test_notice_and_cases() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import tomllib
    from mpc_events import ROOT, cases, notified
    from bs2027_district_cooling.plant import load_config

    policy = notified([lambda t, s: 0, lambda t, s: 1, lambda t, s: 2], starts=[42, 66], notice_h=24)
    assert [policy(t, 0.0) for t in (17, 18, 41, 42, 66)] == [0, 1, 1, 2, 2]
    sc = tomllib.loads((ROOT / "configs" / "scenarios.toml").read_text())
    kinds = [(w, len(d)) for w, d in cases(load_config(), sc)]
    assert kinds.count(("tmy", 1)) == 122 and kinds.count(("tmy", 3)) == 120
    assert kinds.count(("heat", 1)) == 14 and kinds.count(("heat", 3)) == 12


def test_season_rule_charges_before_the_window_and_holds_the_cap() -> None:
    import tomllib
    from mpc_events import ROOT
    from mpc_incentive import season_controller
    from bs2027_district_cooling.incentive import window_mask
    from bs2027_district_cooling.plant import build_plant, load_config

    cfg = load_config()
    sc = tomllib.loads((ROOT / "configs" / "scenarios.toml").read_text())
    hour = np.arange(48) % 24
    in_window = window_mask(hour, tuple(cfg["incentive"]["peak_window_h"]))
    load, factor = np.full(48, 9000.0), np.ones(48)
    no_tank = build_plant(cfg, storage=False)
    base_kw = replay(no_tank, load, factor, np.zeros(48), 0.0, chillers_on=best_staging(no_tank, load, factor)).total_kw
    policy = season_controller(cfg, sc, load, factor, hour, in_window, 0.44, base_kw, "rule", None, 0.0)
    trace = replay(build_plant(cfg), load, factor, policy, 0.0)
    cut = sc["season"]["firm_cut_kw"]
    assert trace.tank_rt[:18].max() > 0  # charges ahead of the first evening (announced a day ahead)
    assert (trace.total_kw[in_window] <= base_kw[in_window] - cut + 1.0).all()


def test_season_fold_matches_the_event_cases() -> None:
    from mpc_events import doy, fold
    from mpc_incentive import season_fold

    first = doy("06-01")
    for day in range(122):
        assert season_fold(first, 24 * day + 19) == fold((first + day,))


def test_season_jobs_sur_tries_every_margin_with_an_exact_forecast() -> None:
    margins, noisy, seeds = [0.0, 500.0], [0.1], [1, 2]
    assert season_jobs("rule", margins, noisy, seeds) == [("rule", 0.0, 0.0, 0)]
    sur = season_jobs("sur", margins, noisy, seeds)
    assert [j for j in sur if j[1] == 0.0] == [("sur", 0.0, 0.0, 0), ("sur", 0.0, 500.0, 0)]
    assert len(sur) == len(margins) * (1 + len(noisy) * len(seeds))
