"""KPIs computed from a district-cooling replay trace (hourly step)."""

from __future__ import annotations

import numpy as np

from .plant import Replay, Tank


def summary(
    trace: Replay, price_per_kwh, tank: Tank, demand_charge_per_kw: float = 0.0
) -> dict[str, float]:
    """Energy, efficiency, cost, peak, unmet cooling and tank use for one replay."""

    price = np.broadcast_to(np.asarray(price_per_kwh, dtype=float), trace.load_rt.shape)
    produced = trace.production_rt.sum()
    served = (trace.load_rt - trace.unmet_rt).sum()
    chiller_kwh = trace.chiller_kw.sum()
    total_kwh = trace.total_kw.sum()
    peak_kw = trace.total_kw.max()
    cost = float(trace.total_kw @ price) + demand_charge_per_kw * peak_kw
    discharged = np.clip(-trace.tank_rt, 0.0, None).sum()
    usable = tank.capacity_rth * (tank.soc_max - tank.soc_min)
    return {
        "chiller_kwh": float(chiller_kwh),
        "auxiliary_kwh": float(trace.auxiliary_kw.sum()),
        "total_kwh": float(total_kwh),
        "plant_kw_per_rt": float(total_kwh / produced) if produced else float("nan"),
        "chiller_kw_per_rt": float(chiller_kwh / produced) if produced else float("nan"),
        "cost": cost,
        "cost_per_rth": cost / served if served else float("nan"),
        "peak_kw": float(peak_kw),
        "unmet_rth": float(trace.unmet_rt.sum()),
        "bypass_rth": float(trace.bypass_rt.sum()),
        "tank_throughput_rth": float(discharged),
        "tank_cycles": float(discharged / usable) if usable else float("nan"),
    }


def window_metrics(
    trace: Replay, baseline: Replay, start: int, end: int, cap_kw: float, rebound_hours: int
) -> dict[str, float]:
    """Compare a trace with a baseline (e.g. no storage) over hours [start, end).

    sustained_hours counts consecutive hours from ``start`` at or below ``cap_kw``;
    rebound_kw is the largest excess over the baseline in the ``rebound_hours`` after.
    """

    if not 0 <= start < end <= trace.load_rt.size or rebound_hours < 0:
        raise ValueError("need 0 <= start < end <= len(trace) and rebound_hours >= 0")
    kw, base = trace.total_kw, baseline.total_kw
    within = kw[start:end] <= cap_kw + 1e-9
    sustained = int(np.argmin(within)) if not within.all() else int(within.size)
    after = slice(end, min(end + rebound_hours, kw.size))
    excess = kw[after] - base[after]
    return {
        "shifted_kwh": float((base[start:end] - kw[start:end]).sum()),
        "mean_reduction_kw": float((base[start:end] - kw[start:end]).mean()),
        "sustained_hours": float(sustained),
        "rebound_kw": float(max(0.0, excess.max())) if excess.size else 0.0,
    }
