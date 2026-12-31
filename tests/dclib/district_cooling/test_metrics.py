from __future__ import annotations

import pytest

from dclib.district_cooling import replay, summary, window_metrics

from .test_plant import make_plant


def test_summary_matches_hand_values() -> None:
    plant = make_plant()
    # Hour 0 charges 100 at night, hour 2 discharges 100 against a 250 RT load.
    trace = replay(plant, [100.0, 100.0, 250.0], 1.0, [100.0, 0.0, -100.0], initial_soc_rth=0.0)
    out = summary(trace, [0.1, 0.1, 0.2], plant.tank, demand_charge_per_kw=1.0)
    # kW: hour 0 = 200*0.5 + 25 = 125; hour 1 = 50 + 15 = 65; hour 2 = 200*0.5*g(0.75)=0.8 -> 80 + 20 = 100
    assert out["total_kwh"] == pytest.approx(125.0 + 65.0 + 100.0)
    assert out["chiller_kwh"] == pytest.approx(100.0 + 50.0 + 80.0)
    assert out["plant_kw_per_rt"] == pytest.approx(290.0 / 450.0)
    assert out["cost"] == pytest.approx(12.5 + 6.5 + 20.0 + 125.0)
    assert out["cost_per_rth"] == pytest.approx(164.0 / 450.0)
    assert out["peak_kw"] == pytest.approx(125.0)
    assert out["tank_throughput_rth"] == pytest.approx(100.0)
    assert out["tank_cycles"] == pytest.approx(0.5)
    assert out["unmet_rth"] == 0.0


def test_window_metrics_against_no_storage_baseline() -> None:
    plant = make_plant()
    load = [100.0, 200.0, 200.0, 100.0]
    baseline = replay(plant, load, 1.0, [0.0] * 4, initial_soc_rth=100.0)
    trace = replay(plant, load, 1.0, [0.0, -100.0, 0.0, 100.0], initial_soc_rth=100.0)
    out = window_metrics(trace, baseline, start=1, end=3, cap_kw=70.0, rebound_hours=1)
    # Baseline kW: 65, 125, 125, 65. Trace: 65, 65, 125, 125.
    assert out["shifted_kwh"] == pytest.approx(60.0)
    assert out["mean_reduction_kw"] == pytest.approx(30.0)
    assert out["sustained_hours"] == 1.0
    assert out["rebound_kw"] == pytest.approx(60.0)
