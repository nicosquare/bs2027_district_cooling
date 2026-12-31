from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dclib.district_cooling import (
    Auxiliaries,
    ChillerGroup,
    Plant,
    Tank,
    forecast_error,
    load_limiting,
    mpc,
    scenario_mpc,
    perfect_forecast,
    price_threshold,
    replay,
    time_only,
    time_soc,
)

HOURS = np.arange(48) % 24
LOAD = 120.0 + 60.0 * np.sin(2 * np.pi * (HOURS - 9) / 24)
TOU = np.where((HOURS >= 12) & (HOURS < 18), 0.3, 0.1)


def make_plant(efficiency: float = 0.9, plr_points=(0.3, 0.5, 1.0), power_fraction=(0.45, 0.6, 1.0)) -> Plant:
    return Plant(
        chillers=ChillerGroup(
            units=2, unit_capacity_rt=100.0, rated_kw_per_rt=0.5,
            plr_points=plr_points, power_fraction=power_fraction, min_plr=0.3,
        ),
        tank=Tank(200.0, 100.0, 100.0, 0.0, round_trip_efficiency=efficiency),
        auxiliaries=Auxiliaries(kw_per_rt=0.1, base_kw=5.0),
    )


def test_rule_requests() -> None:
    np.testing.assert_allclose(time_only([1, 10, 14], range(0, 6), range(12, 18), 50.0), [50.0, 0.0, -50.0])
    np.testing.assert_allclose(load_limiting([100.0, 150.0, 260.0], 150.0, 80.0), [50.0, 0.0, -80.0])
    np.testing.assert_allclose(price_threshold([0.1, 0.2, 0.3], 0.1, 0.3, 40.0), [40.0, 0.0, -40.0])
    with pytest.raises(ValueError):
        price_threshold([0.1], 0.3, 0.3, 40.0)


def test_time_soc_keeps_the_floor_and_the_charge_ceiling() -> None:
    policy = time_soc(HOURS, LOAD, range(0, 6), range(12, 18), rate_rt=100.0, soc_floor_rth=50.0, production_ceiling_rt=150.0)
    trace = replay(make_plant(), LOAD, 1.0, policy, initial_soc_rth=60.0)
    assert trace.soc_rth.min() >= 50.0 - 1e-9
    night = np.isin(HOURS, range(0, 6))
    assert (trace.production_rt[night] <= 150.0 + 1e-9).all()
    assert (trace.tank_rt[night] > 0.0).any() and (trace.tank_rt[HOURS >= 12] <= 0.0).all()


def test_policy_and_array_requests_replay_the_same() -> None:
    requests = time_only(HOURS, range(0, 6), range(12, 18), 80.0)
    by_array = replay(make_plant(), LOAD, 1.0, requests, 100.0)
    by_policy = replay(make_plant(), LOAD, 1.0, lambda t, soc: requests[t], 100.0)
    np.testing.assert_allclose(by_policy.soc_rth, by_array.soc_rth)


def test_perfect_forecast_schedule_replays_to_its_own_cost() -> None:
    plant = make_plant()
    schedule = perfect_forecast(plant, LOAD, 1.0, TOU, 100.0, mip_rel_gap=1e-2)
    trace = replay(plant, LOAD, 1.0, schedule.tank_rt, 100.0, chillers_on=schedule.chillers_on)
    assert schedule.status == "optimal"
    assert float(trace.total_kw @ TOU) == pytest.approx(schedule.objective, rel=1e-6)
    np.testing.assert_allclose(trace.soc_rth, schedule.soc_rth, atol=1e-6)
    assert trace.unmet_rt.sum() == pytest.approx(0.0, abs=1e-6) and trace.soc_rth[-1] >= 100.0 - 1e-6


def test_perfect_forecast_reports_bound_and_gap() -> None:
    schedule = perfect_forecast(make_plant(), LOAD, 1.0, TOU, 100.0, mip_rel_gap=1e-2)
    assert schedule.best_bound <= schedule.objective + 1e-6
    assert 0.0 <= schedule.mip_gap <= 1e-2 + 1e-9
    assert schedule.mip_gap == pytest.approx((schedule.objective - schedule.best_bound) / abs(schedule.objective))


def test_flat_price_with_lossy_tank_never_shifts() -> None:
    # Constant kW/RT (linear part-load curve, fixed weather): any stored RT-h costs 1/eta - 1 more.
    linear = make_plant(efficiency=0.9, plr_points=(0.3, 1.0), power_fraction=(0.3, 1.0))
    schedule = perfect_forecast(linear, LOAD, 1.0, 0.2, 100.0, mip_rel_gap=1e-6)
    assert np.clip(-schedule.tank_rt, 0.0, None).sum() == pytest.approx(0.0, abs=1e-6)
    shifted = perfect_forecast(linear, LOAD, 1.0, TOU, 100.0, mip_rel_gap=1e-6)
    assert np.clip(-shifted.tank_rt, 0.0, None).sum() > 50.0


def test_demand_charge_and_power_cap() -> None:
    plant, day, load = make_plant(), HOURS[:24], LOAD[:24]
    energy_only = perfect_forecast(plant, load, 1.0, 0.1, 100.0, mip_rel_gap=1e-2)
    with_charge = perfect_forecast(plant, load, 1.0, 0.1, 100.0, demand_charge_per_kw=50.0, mip_rel_gap=1e-2)
    assert with_charge.total_kw.max() < energy_only.total_kw.max() - 1.0
    cap = np.where((day >= 13) & (day < 16), 0.7 * energy_only.total_kw.max(), np.inf)
    capped = perfect_forecast(plant, load, 1.0, 0.1, 100.0, power_cap_kw=cap, mip_rel_gap=1e-2)
    assert (capped.total_kw <= cap + 1e-6).all() and capped.cap_excess_kw.sum() == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        perfect_forecast(plant, LOAD, 1.0, 0.1, 100.0, threads=11)


def test_forecast_error_grows_with_lead_and_is_seeded() -> None:
    errors = forecast_error(4000, 48, sigma_at_24h=0.1, seed=3)
    assert errors.shape == (4000, 48)
    assert errors[:, 23].std() == pytest.approx(0.1, rel=0.05)
    assert errors[:, 0].std() < errors[:, 23].std() < errors[:, 47].std()
    np.testing.assert_array_equal(errors, forecast_error(4000, 48, sigma_at_24h=0.1, seed=3))
    assert not np.array_equal(errors, forecast_error(4000, 48, sigma_at_24h=0.1, seed=4))
    np.testing.assert_array_equal(forecast_error(5, 24, sigma_at_24h=0.0), 0.0)


def test_mpc_with_exact_forecast_matches_perfect_forecast() -> None:
    # 12 h (06:00-18:00) keeps the toy MILP fast; the horizon covers all of it.
    plant, load, hours, price = make_plant(), LOAD[6:18], HOURS[6:18], TOU[6:18]

    def cost(trace) -> float:
        return float((trace.total_kw * price).sum())

    best = perfect_forecast(plant, load, 1.0, price, 100.0, final_soc_rth=0.0, mip_rel_gap=1e-2)
    by_schedule = replay(plant, load, 1.0, best.tank_rt, 100.0, chillers_on=best.chillers_on)
    policy = mpc(plant, load, 1.0, price, horizon_h=12, mip_rel_gap=1e-2)
    by_mpc = replay(plant, load, 1.0, policy, 100.0)
    assert len(policy.solve_seconds) == 12
    assert cost(by_mpc) == pytest.approx(cost(by_schedule), rel=2e-2)
    assert (by_mpc.tank_rt[hours >= 12] < 0.0).any()


def test_policy_staging_is_a_floor_raised_by_the_measured_load() -> None:
    plant, load = make_plant(), np.array([60.0, 150.0, 60.0])
    by_count = {0: 2, 1: 1, 2: 0}  # hour 1 asks for 1 unit but 150 RT needs 2
    trace = replay(plant, load, 1.0, lambda t, soc: (0.0, by_count[t]), 0.0)
    np.testing.assert_array_equal(trace.chillers_on, [2, 2, 1])
    assert trace.unmet_rt.max() == 0.0
    assert trace.total_kw[0] > replay(plant, load[:1], 1.0, lambda t, soc: 0.0, 0.0).total_kw[0]


def test_mpc_cap_margin_absorbs_load_error() -> None:
    plant, load, price = make_plant(), LOAD[6:18], np.full(12, 0.1)
    cap = np.where((HOURS[6:18] >= 12) & (HOURS[6:18] < 16), 110.0, np.inf)
    errors = forecast_error(12, 12, sigma_at_24h=0.1, seed=1)

    def excess(margin: float) -> float:
        policy = mpc(plant, load, 1.0, price, horizon_h=12, load_error=errors, power_cap_kw=cap, cap_margin_kw=margin, mip_rel_gap=1e-2)
        trace = replay(plant, load, 1.0, policy, 100.0)
        return float(np.clip(trace.total_kw - cap, 0.0, None).sum())

    assert excess(20.0) < excess(0.0)
    errors = np.zeros_like(errors)
    assert excess(0.0) == pytest.approx(0.0, abs=1e-6)  # exact forecast: the replay follows the plan's staging
    with pytest.raises(ValueError):
        mpc(plant, load, 1.0, price, horizon_h=12, load_error=errors[:, :10])


def test_peak_floor_makes_a_lower_peak_free() -> None:
    plant, load = make_plant(), LOAD[:24]
    energy_only = perfect_forecast(plant, load, 1.0, 0.1, 100.0, mip_rel_gap=1e-6)
    floored = perfect_forecast(plant, load, 1.0, 0.1, 100.0, demand_charge_per_kw=50.0,
                               peak_floor_kw={(0, 0): energy_only.total_kw.max() + 1.0}, mip_rel_gap=1e-6)
    assert floored.objective - 50.0 * (energy_only.total_kw.max() + 1.0) == pytest.approx(energy_only.objective, rel=2e-3)


def test_replay_reports_metered_kw_to_the_policy() -> None:
    plant, seen = make_plant(), {}

    def policy(t, soc):
        return 0.0

    policy.observe = lambda t, kw: seen.__setitem__(t, kw)
    trace = replay(plant, LOAD[:6], 1.0, policy, 0.0)
    np.testing.assert_allclose([seen[t] for t in range(6)], trace.total_kw)


def test_mpc_demand_charge_lowers_the_metered_peak() -> None:
    # 6 h horizon over 12 h: the peak is controlled hour by hour from the metered peak so far.
    plant, load, price = make_plant(), LOAD[6:18], np.full(12, 0.1)

    def peak(charge: float) -> float:
        policy = mpc(plant, load, 1.0, price, horizon_h=6, demand_charge_per_kw=charge, mip_rel_gap=1e-3)
        return float(replay(plant, load, 1.0, policy, 100.0).total_kw.max())

    assert peak(50.0) < peak(0.0) - 1.0
    with pytest.raises(ValueError):
        mpc(plant, load, 1.0, price, billing_period=np.zeros(3))


def test_window_demand_charge_lowers_the_window_peak_only() -> None:
    plant, load = make_plant(), LOAD[:24]
    window = np.where((HOURS[:24] >= 12) & (HOURS[:24] < 16), 0, -1)
    energy_only = perfect_forecast(plant, load, 1.0, 0.1, 100.0, mip_rel_gap=1e-4)
    charged = perfect_forecast(plant, load, 1.0, 0.1, 100.0, demand_charges=[(50.0, window)], mip_rel_gap=1e-4)
    in_window = window == 0
    assert charged.total_kw[in_window].max() < energy_only.total_kw[in_window].max() - 1.0
    assert charged.objective == pytest.approx(
        float(0.1 * charged.total_kw.sum() + 50.0 * charged.total_kw[in_window].max()), rel=1e-3)
    policy = mpc(plant, load, 1.0, 0.1, horizon_h=6, demand_charges=[(50.0, window)], mip_rel_gap=1e-3)
    by_mpc = replay(plant, load, 1.0, policy, 100.0)
    assert by_mpc.total_kw[in_window].max() < energy_only.total_kw[in_window].max() - 1.0


def test_scenario_mpc_with_identical_paths_matches_mpc() -> None:
    # sigma 0: every path is the point forecast, so the scenario plan is the deterministic plan
    plant, load, price = make_plant(), LOAD[:36], np.full(36, 0.1)
    det = replay(plant, load[:24], 1.0, mpc(plant, load, 1.0, price, horizon_h=12, mip_rel_gap=1e-4, time_limit_s=60.0), 100.0)
    sce = replay(plant, load[:24], 1.0, scenario_mpc(plant, load, 1.0, price, scenarios=3, sigma_at_24h=0.0,
                                                    horizon_h=12, mip_rel_gap=1e-4, time_limit_s=60.0), 100.0)
    assert sce.total_kw.sum() == pytest.approx(det.total_kw.sum(), rel=1e-3)
    with pytest.raises(ValueError):
        scenario_mpc(plant, load, 1.0, price, scenarios=0, sigma_at_24h=0.1)
    with pytest.raises(ValueError):
        scenario_mpc(plant, load, 1.0, price, scenarios=2, sigma_at_24h=0.1, billing_period=np.zeros(3))


@pytest.mark.slow
def test_scenario_mpc_lowers_the_demand_charge_bill_under_forecast_error() -> None:
    # seeded case: 20 % error, a demand charge; planning against 10 paths beats trusting one forecast
    plant, load, price = make_plant(), LOAD[:36], np.full(36, 0.1)
    err = forecast_error(36, 12, 0.2, 0.95, seed=0)

    def bill(policy) -> float:
        kw = replay(plant, load[:24], 1.0, policy, 100.0).total_kw
        return float(0.1 * kw.sum() + 50.0 * kw.max())

    det = bill(mpc(plant, load, 1.0, price, horizon_h=12, load_error=err, demand_charge_per_kw=50.0, mip_rel_gap=1e-3))
    sce = bill(scenario_mpc(plant, load, 1.0, price, scenarios=10, sigma_at_24h=0.2, horizon_h=12, load_error=err,
                            demand_charge_per_kw=50.0, mip_rel_gap=1e-3, seed=0))
    assert sce < det - 50.0
