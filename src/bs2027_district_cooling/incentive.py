"""Incentive gap (spec decision 10): what a firm cut in the plant's peak-window demand costs the
operator under the flat tariff (Z) against what it is worth to the grid as avoided peaking
capacity (Y), and the time-of-use price ratio at which the operator would cut on its own.

Each summer day is a 24 h perfect-forecast MILP starting and ending with an empty tank, so
days are independent and can be solved in parallel.
"""

from __future__ import annotations

import numpy as np

from open_energy_lab.district_cooling import perfect_forecast


def capital_recovery_factor(rate: float, years: int) -> float:
    return rate / (1.0 - (1.0 + rate) ** -years)


def capacity_value_per_kw_year(capex_per_kw: float, fixed_om_per_kw_year: float, rate: float, years: int) -> float:
    """Annualised cost of new peaking capacity: capex x CRF + fixed O&M."""

    return capex_per_kw * capital_recovery_factor(rate, years) + fixed_om_per_kw_year


def window_mask(hour, window: tuple[int, int]) -> np.ndarray:
    """Hours ``start <= h < end`` (local clock)."""

    hour = np.asarray(hour)
    return (hour >= window[0]) & (hour < window[1])


def tou_price(hour, off_peak: float, ratio: float, window: tuple[int, int]) -> np.ndarray:
    """Off-peak price everywhere, ``ratio`` x off-peak inside the window."""

    return np.where(window_mask(hour, window), ratio * off_peak, off_peak)


def energy_cost(kw, price) -> float:
    return float(np.sum(np.asarray(kw) * np.asarray(price)))


def solve_day(plant, load_rt, factor, price, power_cap_kw=None, mip_rel_gap: float = 1e-4):
    """One day, empty tank at start and end; returns hourly kW, excess over the cap and status."""

    s = perfect_forecast(
        plant, load_rt, factor, price, 0.0, final_soc_rth=0.0,
        power_cap_kw=power_cap_kw, threads=1, mip_rel_gap=mip_rel_gap,
    )
    if s.unmet_rt.max() > 1e-6:
        raise RuntimeError("unmet cooling in a day solve")
    return s.total_kw, s.cap_excess_kw, s.status



def shortfall_penalty(short_kwh, month, rate_per_kwh: float, payment_per_year: float,
                      monthly_cap_fraction: float, annual_cap_fraction: float) -> float:
    """Non-delivery penalty over one season: ``rate_per_kwh`` x kWh short, capped per month at
    ``monthly_cap_fraction`` x that month's payment and per year at ``annual_cap_fraction`` x the
    year's payment (GB Capacity Market structure). A cap fraction of 0 switches that cap off.
    """

    short_kwh, month = np.asarray(short_kwh, dtype=float), np.asarray(month)
    months = np.unique(month)
    # shortcut: the payment is spread evenly over the season's months (GB weights months by demand); upgrade if a weighting is sourced.
    monthly_cap = monthly_cap_fraction * payment_per_year / months.size
    total = 0.0
    for m in months:
        p = rate_per_kwh * short_kwh[month == m].sum()
        total += min(p, monthly_cap) if monthly_cap_fraction > 0 else p
    return min(total, annual_cap_fraction * payment_per_year) if annual_cap_fraction > 0 else total
