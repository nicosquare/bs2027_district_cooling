from pathlib import Path

import numpy as np
import pytest

from bs2027_district_cooling.netload import best_window, demand_shape, pv_kw_per_kw

TMY = Path(__file__).resolve().parents[1] / "data" / "dubai_tmy.json"


def test_demand_shape_peaks_at_14() -> None:
    shape = demand_shape()
    assert shape.max() == 1.0 and int(np.argmax(shape)) == 14 and shape.min() > 0.8


def test_best_window_finds_highest_consecutive_hours() -> None:
    hourly = np.zeros(24)
    hourly[19:22] = 1.0
    assert best_window(hourly, 3) == (19, 22)
    assert best_window(np.arange(24.0), 5) == (19, 24)


@pytest.mark.skipif(not TMY.exists(), reason="data/dubai_tmy.json is not cached on this machine")
def test_pv_is_zero_at_night_and_peaks_near_noon() -> None:
    pv = pv_kw_per_kw(TMY, 25.0, 0.14)
    by_hour = pv.reshape(365, 24).mean(axis=0)
    assert pv.size == 8760 and by_hour[:5].max() == 0.0 and by_hour[20:].max() == 0.0
    assert 11 <= int(np.argmax(by_hour)) <= 13 and 0.4 < by_hour.max() < 0.85
