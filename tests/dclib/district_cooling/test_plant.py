from __future__ import annotations

import numpy as np
import pytest

from dclib.district_cooling import (
    Auxiliaries,
    ChillerGroup,
    Plant,
    Tank,
    eir_temperature_factor,
    replay,
    scale_to_peak,
    wet_bulb_stull,
)


def make_plant(loss: float = 0.0) -> Plant:
    return Plant(
        chillers=ChillerGroup(
            units=2,
            unit_capacity_rt=100.0,
            rated_kw_per_rt=0.5,
            plr_points=(0.3, 0.5, 1.0),
            power_fraction=(0.45, 0.6, 1.0),
            min_plr=0.3,
        ),
        tank=Tank(capacity_rth=200.0, max_charge_rt=100.0, max_discharge_rt=100.0, loss_per_hour=loss),
        auxiliaries=Auxiliaries(kw_per_rt=0.1, base_kw=5.0),
    )


def test_balance_and_soc_bounds_hold_for_arbitrary_requests() -> None:
    rng = np.random.default_rng(0)
    plant = make_plant(loss=0.005)
    load = rng.uniform(0.0, 260.0, 200)
    trace = replay(plant, load, 1.0, rng.uniform(-150.0, 150.0, 200), initial_soc_rth=100.0)
    balance = trace.production_rt - trace.tank_rt + trace.unmet_rt - trace.load_rt - trace.bypass_rt
    np.testing.assert_allclose(balance, 0.0, atol=1e-9)
    assert trace.soc_rth.min() >= -1e-9 and trace.soc_rth.max() <= 200.0 + 1e-9
    assert (trace.unmet_rt >= -1e-9).all() and (trace.bypass_rt >= -1e-9).all()
    running = trace.chillers_on > 0
    assert (trace.plr[running] >= 0.3 - 1e-9).all() and (trace.plr <= 1.0 + 1e-9).all()


def test_tank_loses_the_hourly_fraction() -> None:
    trace = replay(make_plant(loss=0.01), [100.0], 1.0, [0.0], initial_soc_rth=100.0)
    assert trace.soc_rth[0] == pytest.approx(99.0)


def test_round_trip_efficiency_applies_on_charge_and_caps_charge_at_room() -> None:
    plant = make_plant()
    lossy = Plant(plant.chillers, Tank(200.0, 100.0, 100.0, 0.0, round_trip_efficiency=0.8), plant.auxiliaries)
    trace = replay(lossy, [0.0, 0.0, 100.0], 1.0, [100.0, 100.0, -100.0], initial_soc_rth=100.0)
    # 100 RT charged stores 80; the next hour only 20 RT-h of room is left, i.e. 25 RT charged.
    np.testing.assert_allclose(trace.tank_rt, [100.0, 25.0, -100.0])
    np.testing.assert_allclose(trace.soc_rth, [180.0, 200.0, 100.0])
    with pytest.raises(ValueError):
        Tank(200.0, 100.0, 100.0, 0.0, round_trip_efficiency=0.0)


def test_capacity_shortfall_cuts_charge_then_reports_unmet() -> None:
    trace = replay(make_plant(), [250.0, 180.0], 1.0, [0.0, 50.0], initial_soc_rth=0.0)
    assert trace.unmet_rt[0] == pytest.approx(50.0)
    assert trace.tank_rt[1] == pytest.approx(20.0) and trace.unmet_rt[1] == 0.0


def test_discharge_never_exceeds_load_or_stored_energy() -> None:
    trace = replay(make_plant(), [50.0, 150.0], 1.0, [-100.0, -100.0], initial_soc_rth=80.0)
    np.testing.assert_allclose(trace.tank_rt, [-50.0, -30.0])
    np.testing.assert_allclose(trace.production_rt, [0.0, 120.0])


def test_minimum_part_load_charges_tank_then_bypasses() -> None:
    empty = replay(make_plant(), [10.0], 1.0, [0.0], initial_soc_rth=0.0)
    full = replay(make_plant(), [10.0], 1.0, [0.0], initial_soc_rth=200.0)
    assert empty.production_rt[0] == pytest.approx(30.0) and empty.tank_rt[0] == pytest.approx(20.0)
    assert full.bypass_rt[0] == pytest.approx(20.0) and full.tank_rt[0] == 0.0


def test_electric_power_matches_hand_calculation() -> None:
    trace = replay(make_plant(), [100.0, 100.0], [1.1, 1.0], [0.0, 0.0], 0.0, chillers_on=[1, 2])
    assert trace.chiller_kw[0] == pytest.approx(100.0 * 0.5 * 1.1)
    assert trace.chiller_kw[1] == pytest.approx(200.0 * 0.5 * 0.6)  # two units at PLR 0.5
    np.testing.assert_allclose(trace.auxiliary_kw, [15.0, 15.0])


def test_eir_temperature_factor_uses_wet_bulb_plus_approach() -> None:
    np.testing.assert_allclose(eir_temperature_factor([25.0], (0, 0, 0, 1, 0, 0), 6.7, 4.0), [29.0])
    assert eir_temperature_factor(30.0, (0.5, 0.1, 0, 0, 0, 0), 5.0, 4.0) == pytest.approx(1.0)


def test_scale_to_peak() -> None:
    np.testing.assert_allclose(scale_to_peak([1.0, 2.0, 4.0], 11000.0), [2750.0, 5500.0, 11000.0])


def test_rejects_non_convex_part_load_curve() -> None:
    with pytest.raises(ValueError, match="convex"):
        ChillerGroup(2, 100.0, 0.5, (0.3, 0.5, 1.0), (0.3, 0.7, 1.0), 0.3)


def test_wet_bulb_stull_matches_the_paper_example() -> None:
    # Stull (2011): T = 20 C, RH = 50 % gives Tw = 13.7 C.
    assert wet_bulb_stull(20.0, 50.0) == pytest.approx(13.7, abs=0.05)


def test_wet_bulb_stays_below_dry_bulb_and_meets_it_near_saturation() -> None:
    t = np.array([15.0, 30.0, 45.0, 30.0])
    tw = wet_bulb_stull(t, [10.0, 40.0, 10.0, 99.0])
    assert (tw <= t).all()
    assert tw[3] == pytest.approx(30.0, abs=0.7)  # within Stull's stated error


def test_wet_bulb_rejects_impossible_humidity() -> None:
    with pytest.raises(ValueError, match="0-100"):
        wet_bulb_stull(30.0, 101.0)
    with pytest.raises(ValueError, match="finite"):
        wet_bulb_stull([30.0, np.nan], 50.0)
