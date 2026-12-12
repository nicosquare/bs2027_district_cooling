import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mpc_incentive import best_staging, clipped_errors  # noqa: E402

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
