import numpy as np
import pytest

from bs2027_district_cooling.incentive import (
    capacity_value_per_kw_year, capital_recovery_factor, solve_day, tou_price, window_mask,
)
from bs2027_district_cooling.plant import build_plant, load_config


def test_capacity_value_annualises_capex() -> None:
    # 8 % over 30 years: CRF 0.08883 (standard annuity tables).
    assert capital_recovery_factor(0.08, 30) == pytest.approx(0.08883, abs=1e-5)
    assert capacity_value_per_kw_year(1000.0, 10.0, 0.08, 30) == pytest.approx(98.83, abs=0.01)


def test_window_and_tou_price() -> None:
    hours = np.arange(24)
    assert window_mask(hours, (12, 17)).sum() == 5
    price = tou_price(hours, 0.44, 1.5, (12, 17))
    assert price[11] == pytest.approx(0.44) and price[12] == pytest.approx(0.66) and price[17] == pytest.approx(0.44)


def test_firm_cut_holds_and_costs_energy_under_flat_tariff() -> None:
    cfg = load_config()
    hours = np.arange(24)
    load = 6000.0 + 2000.0 * np.sin(np.pi * hours / 24)
    factor, price = np.ones(24), np.full(24, 0.44)
    base, _, _ = solve_day(build_plant(cfg, storage=False), load, factor, price, mip_rel_gap=1e-3)
    window = window_mask(hours, (12, 17))
    kw, excess, _ = solve_day(build_plant(cfg), load, factor, price, np.where(window, base - 1000.0, np.inf), mip_rel_gap=1e-3)
    assert excess.sum() < 1e-6
    assert (base - kw)[window].min() >= 1000.0 - 1e-3
    assert (kw * price).sum() > (base * price).sum()


def test_shortfall_penalty_rate_and_caps() -> None:
    from bs2027_district_cooling.incentive import shortfall_penalty

    month = np.array([6, 6, 7, 7])
    short = np.array([10.0, 0.0, 0.0, 1000.0])
    assert shortfall_penalty(short, month, 2.0, 1e6, 0.0, 0.0) == 2020.0  # no caps
    # payment 1200/yr over 2 months: monthly cap 2 x 600 = 1200 binds in July (2000 -> 1200)
    assert shortfall_penalty(short, month, 2.0, 1200.0, 2.0, 0.0) == 1220.0
    assert shortfall_penalty(short, month, 2.0, 1200.0, 2.0, 1.0) == 1200.0  # annual cap
