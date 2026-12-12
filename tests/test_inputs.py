import numpy as np



def test_warmer_keeps_moisture_and_calibrated_load_keeps_the_heat() -> None:
    from bs2027_district_cooling.inputs import Weather, cooling_load_rt, warmer
    from bs2027_district_cooling.plant import load_config

    hours = np.arange(8760)
    tmy = Weather(30.0 + 8.0 * np.sin(2 * np.pi * hours / 8760 - 1.5) + 4.0 * np.sin(2 * np.pi * (hours % 24 - 9) / 24),
                  np.full(8760, 50.0), np.zeros(8760), 1 + np.minimum(hours // 744, 11), hours % 24)  # 31-day months
    tmy = warmer(tmy, 0.0)  # fills wet-bulb
    hot = warmer(tmy, 2.0)
    assert np.allclose(hot.dry_bulb_c, tmy.dry_bulb_c + 2.0)
    assert (hot.relative_humidity_pct < tmy.relative_humidity_pct).all()
    assert (hot.wet_bulb_c > tmy.wet_bulb_c).all() and (hot.wet_bulb_c - tmy.wet_bulb_c < 2.0).all()
    cfg = load_config()
    assert np.allclose(cooling_load_rt(tmy, cfg, calibrated_on=tmy), cooling_load_rt(tmy, cfg))
    assert cooling_load_rt(hot, cfg, calibrated_on=tmy).max() > cfg["load"]["peak_rt"]
