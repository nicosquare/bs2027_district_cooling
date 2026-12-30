"""Numbers and tables of the paper, read from the untracked results of the approved runs.

    uv run python scripts/paper_numbers.py

Writes paper/paper-notes/numbers.tex (one macro per number, each with its source file) and the tables
paper/tables/tab*.tex. The text uses \\res{key}; an unknown key stops the LaTeX build, so no number in the
paper can be typed by hand without a source.
"""

from __future__ import annotations

from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, PAPER = ROOT / "results", ROOT / "paper"
CFG = tomllib.loads((ROOT / "configs" / "plant.toml").read_text())
SC = tomllib.loads((ROOT / "configs" / "scenarios.toml").read_text())
LOW, HIGH = "Lazard gas peaking low", "EIA CT aeroderivative"
TARIFF_KEYS = {"flat": "flat", "tou_1.1": "tou11", "tou_1.3": "tou13", "tou_1.5": "tou15",
               f"grid_peak|{LOW}": "gridL", f"grid_peak|{HIGH}": "gridH", f"own_peak|{LOW}": "ownL",
               f"own_peak|{HIGH}": "ownH", f"both|{LOW}": "bothL", f"both|{HIGH}": "bothH"}
SIGMA_KEYS = {0.0: "0", 0.05: "5", 0.1: "10", 0.2: "20"}
lines: list[str] = []


def fmt(x: float, nd: int) -> str:
    """Thin-space thousands, minus sign in math mode."""

    s = f"{abs(x):,.{nd}f}".replace(",", "\\,")
    return f"$-${s}" if x < 0 and float(f"{abs(x):.{nd}f}") != 0 else s


def define(key: str, value: float | str, nd: int = 2, source: str = "") -> str:
    text = value if isinstance(value, str) else fmt(value, nd)
    lines.append(f"\\defres{{{key}}}{{{text}}} % {source}")
    return text


def section(title: str) -> None:
    lines.append(f"\n% --- {title}")


def tmy(name: str) -> pd.DataFrame:
    from credit import comparison  # runs credited for the cooling left at the end

    d = comparison(name)
    return d[d.weather == "tmy"]


# ---------------------------------------------------------------- plant and set-up (configs)
def setup_numbers() -> None:
    section("plant and set-up: configs/plant.toml, configs/scenarios.toml")
    c, t, s = CFG["chillers"], CFG["tank"], "configs/plant.toml"
    define("plant/units", c["units"], 0, s)
    define("plant/unitRT", c["unit_capacity_rt"], 0, s)
    define("plant/capRT", c["units"] * c["unit_capacity_rt"], 0, s)
    define("plant/kwrt", c["rated_kw_per_rt"], 2, s)
    define("plant/minplr", c["min_plr"], 2, s)
    assert c["plr_points"][0] == c["min_plr"], "part-load curve must start at the minimum PLR"
    define("plant/minplrRatio", c["power_fraction"][0] / c["min_plr"], 2, s + " power per RT at min PLR / full load")
    define("plant/aux", CFG["auxiliaries"]["kw_per_rt"], 2, s)
    define("plant/chw", CFG["temperatures"]["chw_supply_c"], 1, s)
    define("plant/approach", CFG["temperatures"]["approach_k"], 1, s)
    define("plant/tankRTh", t["capacity_rth"], 0, s)
    define("plant/flowRT", t["max_charge_rt"], 0, s)
    define("plant/lossPct", 100 * t["loss_per_hour"], 2, s)
    define("plant/eta", t["round_trip_efficiency"], 2, s)
    define("plant/peakRT", CFG["load"]["peak_rt"], 0, s)
    define("plant/lf", CFG["load"]["annual_load_factor"], 2, s)
    define("plant/dlf", CFG["load"]["summer_daily_load_factor"], 2, s)
    define("plant/price", CFG["tariff"]["flat_aed_per_kwh"], 2, s)
    define("plant/breakeven", 1 / t["round_trip_efficiency"], 2, "1/eta, " + s)
    win = CFG["incentive"]["peak_window_h"]
    define("set/winStart", f"{win[0]:02d}:00", source=s)
    define("set/winEnd", f"{win[1]:02d}:00", source=s)
    define("set/winH", win[1] - win[0], 0, s)
    f, m, cmp, e = SC["forecast"], SC["mpc"], SC["comparison"], SC["events"]
    s = "configs/scenarios.toml"
    define("set/rho", f["rho"], 2, s)
    define("set/seeds", len(f["seeds"]), 0, s)
    define("set/horizon", m["horizon_h"], 0, s)
    define("set/mpcGap", 100 * m["mip_rel_gap"], 1, s + " (percent)")
    define("set/pfGap", 100 * cmp["pf_mip_rel_gap"], 2, s + " (percent)")
    define("set/pfLimit", cmp["pf_time_limit_s"], 0, s)
    define("set/mpcLimit", cmp["mpc_time_limit_s"], 0, s)
    define("set/paths", cmp["smpc_scenarios"], 0, s)
    define("set/weeks", cmp["weeks"], 0, s)
    define("set/warmup", SC["weeks"]["warmup_days"], 0, s)
    define("set/heatOffset", SC["weeks"]["heat_offset_c"], 1, s)
    define("set/ruleRate", cmp["rb_rate_rt"], 0, s)
    define("set/ruleCeiling", cmp["rb_production_ceiling_rt"], 0, s)
    define("set/rblSet", cmp["rbl_setpoint_rt"], 0, s)
    define("set/chargeStart", f"{cmp['rb_charge_h'][0]:02d}:00", source=s)
    define("set/chargeEnd", f"{cmp['rb_charge_h'][1]:02d}:00", source=s)
    define("set/cutkW", e["cut_kw"], 0, s)
    define("set/cutMW", e["cut_kw"] / 1000, 1, s)
    define("set/heatCap", e["heat_forecast_cap_rt"], 0, s)
    define("set/marginMax", max(e["cap_margin_kw"]), 0, s)
    define("set/heatDays", e["heat_days"], 0, s)
    define("set/firmCut", SC["season"]["firm_cut_kw"], 0, s)
    section("load model and annual check: data/dubai_tmy.json through src/bs2027_district_cooling")
    from bs2027_district_cooling.inputs import (calibrate_load, cooling_driver, cooling_load_rt, load_weather,
                                                warmer)
    from bs2027_district_cooling.plant import annual_check

    tmy_w = load_weather(ROOT / "data" / "dubai_tmy.json", year=2027)
    ld = CFG["load"]
    b, k = calibrate_load(cooling_driver(tmy_w, ld["indoor_c"], ld["indoor_rh_pct"]), tmy_w.month,
                          ld["annual_load_factor"], ld["summer_daily_load_factor"])
    s = "inputs.calibrate_load on the TMY"
    define("load/base", b, 2, s)
    define("load/swing", k, 3, s)
    load = cooling_load_rt(tmy_w, CFG)
    define("load/flh", load.sum() / load.max(), 0, "inputs.cooling_load_rt, full-load hours")
    define("load/mRTh", load.sum() / 1e6, 1, "inputs.cooling_load_rt, million RT h per year")
    define("load/minRT", load.min(), 0, "inputs.cooling_load_rt")
    define("load/indoor", ld["indoor_c"], 0, "configs/plant.toml")
    define("load/indoorRH", ld["indoor_rh_pct"], 0, "configs/plant.toml")
    heat = cooling_load_rt(warmer(tmy_w, SC["weeks"]["heat_offset_c"]), CFG, calibrated_on=tmy_w)
    define("load/heatPeak", heat.max(), 0, "inputs.cooling_load_rt on the warmer TMY")
    a = annual_check(tmy_w, CFG)
    define("check/kwhrth", a["plant_kw_per_rt"], 3, "plant.annual_check, no tank, fewest chillers")
    define("check/target", a["target_kwh_per_rth"], 2, "configs/plant.toml [calibration]")
    define("check/gapPct", 100 * (a["target_kwh_per_rth"] - a["plant_kw_per_rt"]) / a["target_kwh_per_rth"], 0,
           "plant.annual_check")
    nl = CFG["net_load"]
    define("net/pvMW", nl["pv_mw"][0], 0, "configs/plant.toml [net_load], PV in operation")
    define("net/sysPeakMW", nl["system_peak_mw"], 0, "configs/plant.toml [net_load]")
    cap = CFG["capacity"]
    define("set/wacc", 100 * cap["discount_rate"], 1, "configs/plant.toml (percent)")
    define("set/life", cap["life_years"], 0, "configs/plant.toml")
    define("set/aedusd", cap["aed_per_usd"], 4, "configs/plant.toml")


# ---------------------------------------------------------------- experiment A
def experiment_a() -> None:
    section("experiment A: results/mpc_penalty.csv, results/mpc_incentive_cuts.csv, results/mpc_incentive_tou.csv")
    p = pd.read_csv(RES / "mpc_penalty.csv")
    p["cost"] = p.z_aed + p.penalty_aed
    per = p.groupby(["sigma", "peaker", "margin_kw"])[["z_aed", "penalty_aed", "cost"]].mean().reset_index()
    pay = p.groupby("peaker").payment_aed.first()
    value = p.groupby("peaker").value_aed_per_kw.first()
    src = "results/mpc_penalty.csv"
    for sigma, key in SIGMA_KEYS.items():
        low = per[(per.sigma == sigma) & (per.peaker == LOW)].sort_values("cost").iloc[0]
        define(f"A/Z/{key}", low.z_aed, 0, src + " mean of seeds, margin with least Z+penalty (low peaker)")
        define(f"A/pen/{key}", low.penalty_aed, 0, src)
        define(f"A/cost/{key}", low.cost, 0, src)
        define(f"A/margin/{key}", low.margin_kw, 0, src)
    define("A/Ylow", pay[LOW], 0, src)
    define("A/Yhigh", pay[HIGH], 0, src)
    define("A/YperkWlow", value.min(), 0, src)
    define("A/YperkWhigh", value.max(), 0, src)
    # Y / Z for the same peaker (its penalty rate), cheapest margin; smallest and largest over error and peaker
    best = per.groupby(["sigma", "peaker"]).cost.min().reset_index()
    best["ratio"] = best.peaker.map(pay) / best.cost
    define("A/ratioMin", best.ratio.min(), 0, src + " min over error and peaker of Y / (Z + penalty)")
    define("A/ratioMax", best.ratio.max(), 0, src + " max over error and peaker of Y / (Z + penalty)")
    rule = pd.read_csv(RES / "season_rule.csv").iloc[0]  # RB-E on the Season cut, no forecast
    define("A/rule/Z", rule.z_aed, 0, "results/season_rule.csv")
    define("A/rule/missed", rule.violation_hours, 0, "results/season_rule.csv, window hours short")
    define("A/rule/ratioLow", pay[LOW] / rule.z_aed, 0, "Y (low peaker) / RB-E Z")
    define("A/rule/ratioHigh", pay[HIGH] / rule.z_aed, 0, "Y (high peaker) / RB-E Z")
    # SUR on the Season cut: margin = cheapest that misses no hour (no penalty then, as for MPC's A/Z keys)
    sur = pd.read_csv(RES / "season_sur.csv").groupby(["sigma", "margin_kw"])[["z_aed", "violation_hours"]].mean()
    src = "results/season_sur.csv"
    define("A/sur/missed0", sur.loc[(0.0, 0.0)].violation_hours, 0, src + ", exact forecast, no margin")
    ok0 = sur.loc[0.0][sur.loc[0.0].violation_hours == 0].z_aed
    define("A/sur/margin0", ok0.idxmin(), 0, src + ", cheapest margin with no miss, exact forecast")
    for sigma, key in ((0.0, "0"), (0.05, "5")):
        ok = sur.loc[sigma][sur.loc[sigma].violation_hours == 0].z_aed
        mpc_best = per[(per.sigma == sigma) & (per.peaker == LOW)].sort_values("cost").iloc[0]
        assert mpc_best.penalty_aed == 0
        define(f"A/sur/extra{key}", 100 * (ok.min() / mpc_best.z_aed - 1), 0, src + " vs A/Z, cheapest no-miss margin")
    # the text says: at 10 % SUR misses at every margin, MPC not; at 20 % both miss at every margin
    miss = lambda d, s: d.loc[s].violation_hours.min()  # noqa: E731
    mpcv = pd.read_csv(RES / "mpc_incentive_cuts.csv").groupby(["sigma", "margin_kw"])[["violation_hours"]].mean()
    assert miss(sur, 0.1) > 0 and miss(mpcv, 0.1) == 0 and miss(sur, 0.2) > 0 and miss(mpcv, 0.2) > 0
    # Season table: per error, the cheapest margin with no miss, else the margin that misses fewest (mean of seeds)
    def choice(runs):
        m = runs.groupby(["sigma", "margin_kw"])[["z_aed", "violation_hours"]].mean().reset_index()
        return m.sort_values(["violation_hours", "z_aed"]).groupby("sigma").first()

    pick = {k: choice(pd.read_csv(RES / f)) for k, f in (("MPC", "mpc_incentive_cuts.csv"), ("SUR", "season_sur.csv"))}
    assert pick["MPC"].z_aed[0.0] == float(per[(per.sigma == 0) & (per.peaker == LOW)].z_aed.min())
    missed = lambda h: "0" if h == 0 else f"{h:.1f}"  # noqa: E731
    body = [f"{100 * sg:.0f} & " + " & ".join(f"{pick[k].z_aed[sg] / 1e3:.1f} & {missed(pick[k].violation_hours[sg])}"
                                               for k in ("MPC", "SUR")) + " \\\\" for sg in SIGMA_KEYS]
    body += ["\\hline", f"\\multicolumn{{5}}{{@{{}}l}}{{\\cRBE{{}}, no forecast: \\Zop{{}} = {rule.z_aed / 1e3:.1f}, "
             f"{missed(rule.violation_hours)} hours missed}} \\\\"]
    write_table("tab09-season", "\\caseSeason{} case: the plant operator's cost \\Zop{} (thousand AED) and the window "
                "hours missed, mean over seeds, at the cheapest margin that misses none, else fewest. The grid's value "
                "\\Ygrid{} is \\res{A/Ylow} to \\res{A/Yhigh}\\,AED.", "tab:season", "@{}l*{4}{>{\\raggedleft\\arraybackslash}X}@{}",
                "& \\multicolumn{2}{c}{\\MPC} & \\multicolumn{2}{c}{\\cSUR} \\\\ Forecast error (\\%) & \\Zop{} & "
                "Missed & \\Zop{} & Missed", body, x=True)
    cuts = pd.read_csv(RES / "mpc_incentive_cuts.csv")
    define("A/ZperkW", cuts[(cuts.sigma == 0)].z_aed_per_kw.iloc[0], 1, "results/mpc_incentive_cuts.csv")
    define("A/windowHours", cuts.window_hours.iloc[0], 0, "results/mpc_incentive_cuts.csv")
    define("A/seasonH", 24 * 122, 0, "June-September, 122 days (scripts/mpc_incentive.py season)")
    define("A/runs", len(cuts) + len(pd.read_csv(RES / "mpc_incentive_tou.csv")), 0, "rows of mpc_incentive_cuts/tou")
    tou = pd.read_csv(RES / "mpc_incentive_tou.csv")
    g = tou.groupby(["ratio", "sigma"]).agg(saving=("saving_pct", "mean"), cut=("mean_window_cut_kw", "mean"),
                                           firm=("firm_cut_kw", "min"))
    src = "results/mpc_incentive_tou.csv"
    define("A/tou13/saving0", g.loc[(1.3, 0.0), "saving"], 2, src)
    define("A/tou13/saving20", g.loc[(1.3, 0.2), "saving"], 2, src)
    define("A/tou13/cut", g.loc[(1.3, 0.0), "cut"], 0, src)
    define("A/tou13/firm0", g.loc[(1.3, 0.0), "firm"], 0, src)
    define("A/tou13/firm20", g.loc[(1.3, 0.2), "firm"], 0, src + " smallest over seeds")
    define("A/tou11/cut", g.loc[(1.1, 0.0), "cut"], 0, src)
    define("A/tou11/saving", g.loc[(1.1, 0.0), "saving"], 2, src)


# ---------------------------------------------------------------- experiment C
def comparison() -> dict:
    section("experiment C: results/comparison.csv, comparison_smpc.csv, comparison_sur.csv (TMY means)")
    base = tmy("comparison")
    extra = pd.concat([tmy("comparison_smpc"), tmy("comparison_sur")])
    all_ = pd.concat([base, extra])
    m = all_.groupby(["tariff", "controller", "sigma"]).saving_pct.mean()
    for (tariff, ctl, sigma), v in m.items():
        define(f"C/{TARIFF_KEYS[tariff]}/{ctl}/{SIGMA_KEYS[sigma]}", v, 2,
               "results/comparison*.csv, mean over 17 TMY weeks (and 3 seeds)")
    pf = base[base.controller == "PF"].groupby("tariff").saving_pct.mean()
    share = lambda tariff, ctl, sigma: 100 * m[(tariff, ctl, sigma)] / pf[tariff]  # noqa: E731
    for tariff, ctl, sigma in [("tou_1.3", "MPC", 0.2), ("tou_1.3", "MPC", 0.1), ("tou_1.3", "SUR", 0.1),
                               ("tou_1.3", "RB-TS", 0.0), ("tou_1.3", "RB-T", 0.0),
                               (f"grid_peak|{HIGH}", "RB-T", 0.0), (f"grid_peak|{HIGH}", "MPC", 0.1),
                               (f"grid_peak|{HIGH}", "SMPC", 0.1), (f"grid_peak|{LOW}", "RB-T", 0.0),
                               (f"grid_peak|{LOW}", "MPC", 0.1), (f"grid_peak|{LOW}", "SMPC", 0.1),
                               (f"grid_peak|{LOW}", "SUR", 0.1), (f"grid_peak|{LOW}", "SUR", 0.0)]:
        define(f"C/share/{TARIFF_KEYS[tariff]}/{ctl}/{SIGMA_KEYS[sigma]}", share(tariff, ctl, sigma), 0,
               "mean saving / PF mean saving, percent")
    rules = [c for c in m.index.get_level_values("controller").unique() if c.startswith("RB-")]
    best_rule = lambda tariff: max(m[(tariff, r, 0.0)] for r in rules if (tariff, r, 0.0) in m)  # noqa: E731
    define("C/share/tou13/bestRule/0", 100 * best_rule("tou_1.3") / pf["tou_1.3"], 0, "best rule's mean saving / PF, percent")
    for rate in (HIGH, LOW):
        t = f"both|{rate}"
        define(f"C/ratio/{TARIFF_KEYS[t]}/SMPC/10", m[(t, "SMPC", 0.1)] / best_rule(t), 1,
               "scenario MPC at 10 % error / best rule, mean saving")
    # weeks in which MPC loses money under the own-peak charge
    own = base[(base.tariff == f"own_peak|{HIGH}") & (base.controller == "MPC")]
    for sigma in (0.05, 0.2):
        define(f"C/ownH/MPC/loseShare/{SIGMA_KEYS[sigma]}", 100 * (own[own.sigma == sigma].saving_pct < 0).mean(), 0,
               "results/comparison.csv, share of runs with saving < 0")
    rbt = base[(base.tariff == f"own_peak|{HIGH}") & (base.controller == "RB-T")]
    define("C/ownH/RBT/peak", rbt.peak_kw.mean(), 0, "results/comparison.csv")
    define("C/ownH/base/peak", rbt.base_peak_kw.mean(), 0, "results/comparison.csv")
    # scenario MPC beats MPC: share of paired runs (demand-charge tariffs)
    sm = tmy("comparison_smpc")
    pair = sm.merge(base[base.controller == "MPC"], on=["week_start", "tariff", "sigma", "seed"], suffixes=("", "_m"))
    dc = pair[pair.tariff.str.contains("peak|both")]
    for sigma in (0.05, 0.1, 0.2):
        x = dc[dc.sigma == sigma]
        define(f"C/smpcBeats/{SIGMA_KEYS[sigma]}", 100 * (x.saving_pct > x.saving_pct_m).mean(), 0,
               "comparison_smpc.csv vs comparison.csv, demand-charge runs")
    # absolute savings and bills
    pfrows = base[base.controller == "PF"]
    for tariff in ("flat", "tou_1.3", f"grid_peak|{HIGH}"):
        x = pfrows[pfrows.tariff == tariff]
        define(f"C/pfAED/{TARIFF_KEYS[tariff]}", (x.base_cost_aed - x.cost_aed).mean(), 0, "results/comparison.csv")
    define("C/billMin", base.base_cost_aed.min() / 1000, 0, "results/comparison.csv, thousand AED per week")
    define("C/billMax", base.base_cost_aed.max() / 1000, 0, "results/comparison.csv, thousand AED per week")
    # time-limited PF runs
    lim = base[(base.controller == "PF") & base.solver_status.astype(str).str.contains("limit", case=False)]
    define("C/pfLimited", len(lim), 0, "results/comparison.csv, solver_status")
    assert lim.tariff.str.contains("own_peak|both").all()  # the text says so
    # heat week
    from credit import comparison as credited

    heat = credited("comparison")
    heat = heat[(heat.weather == "heat") & (heat.controller == "PF")].set_index("tariff").saving_pct
    define("C/heat/pf/gridH", heat[f"grid_peak|{HIGH}"], 2, "results/comparison.csv, heat week")
    define("C/heat/pf/tou13", heat["tou_1.3"], 2, "results/comparison.csv, heat week")
    own = f"own_peak|{HIGH}"
    hs = credited("comparison_sur")
    hs = hs[(hs.weather == "heat") & (hs.tariff == own)].groupby("sigma").saving_pct.mean()
    hm = credited("comparison")
    hm = hm[(hm.weather == "heat") & (hm.tariff == own) & (hm.controller == "MPC")].groupby("sigma").saving_pct.mean()
    define("C/heat/sur/ownH/10", hs[0.1], 2, "results/comparison_sur.csv, heat week, no model saw a heat week")
    # the Limitations text says: SUR nearly idle, loses less than MPC at the same error, below MPC with an exact forecast
    assert abs(hs[0.1]) < 0.1 and hm[0.1] < hs[0.1] < hm[0.0]
    # runs
    define("C/runs", len(pd.read_csv(RES / "comparison.csv")), 0, "rows of results/comparison.csv")
    define("C/smpcRuns", len(pd.read_csv(RES / "comparison_smpc.csv")), 0, "rows")
    define("C/surRuns", len(pd.read_csv(RES / "comparison_sur.csv")), 0, "rows")
    define("C/winRuns", len(pd.read_csv(RES / "comparison_window_12_18.csv")), 0, "rows")
    # surrogate against RB-TS and MPC week by week (ToU 1.3, 10 % error)
    sur = tmy("comparison_sur")
    x = sur[(sur.tariff == "tou_1.3") & (sur.sigma == 0.1)].merge(
        base[(base.tariff == "tou_1.3") & (base.controller == "RB-TS")][["week_start", "saving_pct"]],
        on="week_start", suffixes=("", "_r"))
    define("C/surBeatsRBTS", 100 * (x.saving_pct > x.saving_pct_r).mean(), 0, "comparison_sur vs RB-TS, ToU 1.3, 10 %")
    mt = base[(base.controller == "MPC") & base.tariff.isin(["tou_1.3", "tou_1.5"])]
    define("C/mpcTouAllPositive", 100 * (mt.saving_pct > 0).mean(), 0, "share of MPC ToU 1.3/1.5 runs with saving > 0")
    for ctl, sigma in (("PF", 0.0), ("MPC", 0.1), ("RB-T", 0.0), ("RB-TS", 0.0)):
        y = base[(base.tariff == f"grid_peak|{LOW}") & (base.controller == ctl) & (base.sigma == sigma)]
        define(f"C/gridL/winCut/{ctl.replace('-', '')}", (y.base_window_peak_kw - y.window_peak_kw).mean(), 0,
               "results/comparison.csv, no-tank minus run window peak, kW")
    # 12-18 window
    w12 = tmy("comparison_window_12_18")
    nt = w12.drop_duplicates(["week_start"])
    define("W/basePeakInWindow", 100 * (nt.base_window_peak_kw >= nt.base_peak_kw).mean(), 0,
           "share of weeks whose no-tank weekly peak falls in 12:00-18:00")
    for ctl in ("PF", "RB-T"):
        y = w12[(w12.tariff == f"grid_peak|{HIGH}") & (w12.controller == ctl)]
        define(f"W/gridH/winCut/{ctl.replace('-', '')}", (y.base_window_peak_kw - y.window_peak_kw).mean(), 0,
               "results/comparison_window_12_18.csv")
    w = w12.groupby(["tariff", "controller", "sigma"]).saving_pct.mean()
    for (tariff, ctl, sigma), v in w.items():
        define(f"W/{TARIFF_KEYS[tariff]}/{ctl}/{SIGMA_KEYS[sigma]}", v, 2, "results/comparison_window_12_18.csv")
    return {"means": m, "pf": pf}


def measures_table() -> None:
    """Other measures at 10 % error (rules: no forecast), ToU 1.3 and grid-peak low, TMY means."""

    rows = pd.concat([tmy("comparison"), tmy("comparison_smpc"), tmy("comparison_sur")])
    order = [("PF", 0.0), ("MPC", 0.1), ("SMPC", 0.1), ("SUR", 0.1), ("RB-T", 0.0), ("RB-TS", 0.0), ("RB-L", 0.0),
             ("RB-P", 0.0)]
    body = []
    for tariff, label in (("tou_1.3", "\\tToU"), (f"grid_peak|{LOW}", "\\tGridL")):
        body.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{label}}}}} \\\\")
        d = rows[rows.tariff == tariff]
        for ctl, sigma in order:
            x = d[(d.controller == ctl) & (d.sigma == sigma)]
            if x.empty:
                continue
            body.append(" & ".join([
                f"\\c{ctl.replace('-', '')}", fmt(x.saving_pct.mean(), 2), fmt(x.kwh_per_rth.mean(), 3),
                fmt((x.base_window_peak_kw - x.window_peak_kw).mean(), 0), fmt(x.cycles.mean(), 2),
                fmt(x.unmet_rth.sum(), 0), fmt(x.seconds.mean(), 1)]) + " \\\\")
    write_table("tab07-measures", "Measures of performance per controller (\\nWeeks{} \\TMY weeks; \\MPC, "
                "\\cSMPC{} and \\cSUR{} at 10\\,\\% forecast error, mean of \\res{set/seeds} seeds; rules and "
                "\\cPF{} use no forecast). Window cut: no-tank minus controller peak in \\winText{} (kW). "
                "Cycles: discharged cooling over tank capacity per week. Runtime: wall-clock seconds per "
                "9-day run.", "tab:measures",
                "lrrrrrr", "Controller & \\mSaving{} (\\%) & \\mKwRt{} & Window cut (kW) & \\mCycles{} & "
                "\\mUnmet{} (\\RTh) & \\mRuntime{} (s)", body, wide=True)


def comparison_table(means) -> None:
    m, pf = means["means"], means["pf"]
    tariffs = ["flat", "tou_1.1", "tou_1.3", "tou_1.5", f"grid_peak|{LOW}", f"grid_peak|{HIGH}", f"own_peak|{LOW}",
               f"own_peak|{HIGH}", f"both|{LOW}", f"both|{HIGH}"]
    names = {"flat": "\\tFlat", "tou_1.1": "\\tToUr{1.1}", "tou_1.3": "\\tToUr{1.3}", "tou_1.5": "\\tToUr{1.5}",
             f"grid_peak|{LOW}": "\\tGridL", f"grid_peak|{HIGH}": "\\tGridH", f"own_peak|{LOW}": "\\tOwnL",
             f"own_peak|{HIGH}": "\\tOwnH", f"both|{LOW}": "\\tBothL", f"both|{HIGH}": "\\tBothH"}
    body = []
    for t in tariffs:
        get = lambda c, s: fmt(m[(t, c, s)], 2) if (t, c, s) in m else "--"  # noqa: E731
        cells = [names[t], fmt(pf[t], 2)]
        cells += [get("MPC", s) for s in (0.0, 0.05, 0.1, 0.2)]
        cells += [get("SMPC", s) for s in (0.05, 0.1, 0.2)]
        cells += [get("SUR", s) for s in (0.0, 0.1, 0.2)]
        cells += [get(r, 0.0) for r in ("RB-T", "RB-TS", "RB-L", "RB-P")]
        body.append(" & ".join(cells) + " \\\\")
    head = ("\\multirow{2}{*}{Tariff} & \\multirow{2}{*}{\\cPF} & \\multicolumn{4}{c}{\\MPC, error (\\%)} & "
            "\\multicolumn{3}{c}{\\cSMPC, error (\\%)} & \\multicolumn{3}{c}{\\cSUR, error (\\%)} & "
            "\\multicolumn{4}{c}{Rules (no forecast)} \\\\\n & & 0 & 5 & 10 & 20 & 5 & 10 & 20 & 0 & 10 & 20 & "
            "\\cRBT & \\cRBTS & \\cRBL & \\cRBP")
    write_table("tab04-comparison", "Mean \\mSaving{} against the no-tank plant (\\% of the no-tank bill) over the "
                "\\nWeeks{} \\TMY summer weeks, by tariff, controller and day-ahead forecast error (mean of "
                "\\res{set/seeds} seeds). \\cSMPC{} was run on the flat, \\tToU{} and demand-charge tariffs at "
                "5--20\\,\\%; --: not run.", "tab:comparison",
                "l" + "r" * 15, head, body, wide=True)


# ---------------------------------------------------------------- experiment B
def events() -> None:
    section("experiment B: results/mpc_events.csv, events_rule.csv, events_sur.csv")
    from credit import events as credited  # end-of-run credit at the capped rate (scripts/credit.py)

    mp, su, ru = (credited(f) for f in ("mpc_events", "events_sur", "events_rule"))
    a = pd.concat([mp, su, ru])
    a["ok"] = a.violation_hours == 0
    define("B/mpcRuns", len(mp), 0, "rows of results/mpc_events.csv")
    define("B/ruleRuns", len(ru), 0, "rows of results/events_rule.csv")
    define("B/surRuns", len(su), 0, "rows of results/events_sur.csv")
    define("B/unmet", float((a.unmet_rth > 0).sum()), 0, "runs with unmet cooling, all three files")
    # every run the paper reports: tariff, SMPC, SUR, window, event, Season and sensitivity files
    runs = ["comparison", "comparison_smpc", "comparison_sur", "comparison_window_12_18", "mpc_events",
            "events_rule", "events_sur", "mpc_incentive_cuts", "mpc_incentive_tou"]
    runs += sorted(f.stem for f in RES.glob("sensitivity_*.csv") if not f.stem.endswith("_summary"))
    every = pd.concat([pd.read_csv(RES / f"{f}.csv", usecols=["unmet_rth"]) for f in runs])
    define("C/total", len(every), 0, "rows of all run files")
    define("C/unmet", float((every.unmet_rth > 1e-6).sum()), 0, "runs with unmet cooling, all run files")
    define("B/negCost", float((a.extra_cost_aed < 0).sum()), 0, "runs with negative extra cost, all three files")
    cases = mp[["weather", "first_day", "event_days"]].drop_duplicates()
    for w in ("tmy", "heat"):
        for n in (1, 3):
            define(f"B/cases/{w}/{n}", float(((cases.weather == w) & (cases.event_days == n)).sum()), 0,
                   "distinct cases in results/mpc_events.csv")
    # MPC and SUR with error: margin chosen out of sample (scripts/event_margins.py, target 95 % on the other fold)
    from event_margins import TARGET, cross_validate, load_runs

    choices, held = cross_validate(load_runs())
    define("B/cvTarget", 100 * TARGET, 0, "scripts/event_margins.py")
    for ctl in ("MPC", "SUR"):
        for sigma in (0.1, 0.2):
            for notice in (24, 6):
                for n in (1, 3):
                    c = choices[(choices.controller == ctl) & (choices.sigma == sigma) & (choices.notice_h == notice)
                                & (choices.event_days == n)]
                    key = f"B/cvMargin/{ctl}/{SIGMA_KEYS[sigma]}/{notice}/{n}"
                    lo, hi = c.margin_kw.min() / 1000, c.margin_kw.max() / 1000
                    define(key, f"{lo:g}" if lo == hi else f"{lo:g}--{hi:g}", source="results/event_margins.csv, MW, two folds")
                    define(key + "/reached", "yes" if c.reached.all() else "no", source="target reached on both folds")
    mbody = []
    for ctl in ("MPC", "SUR"):
        for sigma in (0.05, 0.1, 0.2):
            cells = [f"\\c{ctl}" if sigma == 0.05 else "", f"{100 * sigma:g}\\,\\%"]
            for notice in (24, 6):
                for n in (1, 3):
                    c = choices[(choices.controller == ctl) & (choices.sigma == sigma) & (choices.notice_h == notice)
                                & (choices.event_days == n)]
                    lo, hi = c.margin_kw.min() / 1000, c.margin_kw.max() / 1000
                    cells.append((f"{lo:g}" if lo == hi else f"{lo:g}/{hi:g}") + ("" if c.reached.all() else "$^*$"))
            mbody.append(" & ".join(cells) + " \\\\")
    write_table("tab08-margins", "Planning margin (MW) chosen on one fold of weeks and used on the other: the smallest "
                "tested margin (0, 0.5, 1, 1.5, 2\\,MW) with no \\mMissed in \\res{B/cvTarget}\\,\\% of the ordinary "
                "cases of the training fold; two values: the two folds differ. $^*$: target not reached on at least one "
                "fold, largest margin used.", "tab:margins", "llrrrr",
                "& & \\multicolumn{2}{c}{24\\,h warning} & \\multicolumn{2}{c}{6\\,h warning} \\\\\n"
                "Controller & Error & 1 day & 3 days & 1 day & 3 days", mbody)
    cols = [("RB-E", 0.0, 0.0, "rule"), ("MPC", 0.0, 0.0, "mpc0"), ("MPC", 0.1, None, "mpc10"),
            ("SUR", 0.1, None, "sur10"), ("MPC", 0.2, None, "mpc20"), ("SUR", 0.2, None, "sur20")]
    body, costs = [], {}
    labels = {("tmy", 1): "Ordinary, 1 day", ("tmy", 3): "Ordinary, 3 days", ("heat", 1): "Heat wave, 1 day",
              ("heat", 3): "Heat wave, 3 days"}
    for (w, n), label in labels.items():
        for notice in (24, 6):
            cells = [label if notice == 24 else "", f"{notice}\\,h"]
            for ctl, sigma, margin, key in cols:
                src = held if margin is None else a[a.margin_kw == margin]
                x = src[(src.controller == ctl) & (src.sigma == sigma) & (src.weather == w)
                        & (src.event_days == n) & (src.notice_h == notice)]
                ok, cost = 100 * x.ok.mean(), x.extra_cost_aed.mean()
                costs[(key, w, n, notice)] = cost
                define(f"B/{key}/{w}/{n}/{notice}/ok", ok, 0, "share of cases with no missed hour")
                define(f"B/{key}/{w}/{n}/{notice}/cost", cost, 0, "mean extra cost, AED, credited")
                define(f"B/{key}/{w}/{n}/{notice}/rebound", x.rebound_kw.mean(), 0,
                       "mean of the largest kW above the no-tank plant after the last event")
                define(f"B/{key}/{w}/{n}/{notice}/short", x.shortfall_kwh.mean(), 0, "mean shortfall, kWh per case")
                cells.append(f"{fmt(ok, 0)} / {fmt(cost, 0)}")
            body.append(" & ".join(cells) + " \\\\")
    for key in ("mpc10", "sur10"):  # ordinary weeks, day-ahead: share of the rule's extra cost
        r = [100 * costs[(key, "tmy", n, 24)] / costs[("rule", "tmy", n, 24)] for n in (1, 3)]
        define(f"B/costShare/{key}/min", min(r), 0, "extra cost / RB-E extra cost, ordinary weeks, 24 h, percent")
        define(f"B/costShare/{key}/max", max(r), 0, "extra cost / RB-E extra cost, ordinary weeks, 24 h, percent")
    head = ("Case & Warning & \\cRBE & \\MPC{} 0\\,\\% & \\MPC{} 10\\,\\% & \\cSUR{} 10\\,\\% & \\MPC{} 20\\,\\% & "
            "\\cSUR{} 20\\,\\%")
    write_table("tab05-events", "Demand-response events: share of cases with no \\mMissed{} (\\%) / mean "
                "\\mExtraCost{} per case (AED). Cut \\res{set/cutMW}\\,MW below the no-tank plant over "
                "\\winText{}. \\cRBE{} and \\MPC{} with an exact forecast at 0 margin; \\MPC{} and \\cSUR{} with "
                "forecast error at the margin chosen on the other fold of weeks (smallest margin with no missed hour in "
                "\\res{B/cvTarget}\\,\\% of the ordinary cases; Table~\\ref{tab:margins}); heat cases never used for the choice.", "tab:events", "llrrrrrr", head, body, wide=True)
    h6 = a[(a.weather == "heat") & (a.notice_h == 6)]
    for n in (1, 3):
        g = h6[h6.event_days == n].groupby(["controller", "sigma", "margin_kw"]).ok.mean()
        define(f"B/heat6/max/{n}", 100 * g.max(), 0, "best share with no miss, heat, 6 h, any controller/error/margin")
    ratios = []
    for w in ("tmy", "heat"):
        for n in (1, 3):
            r = a[(a.controller == "RB-E") & (a.margin_kw == 0) & (a.weather == w) & (a.event_days == n) & (a.notice_h == 24)]
            m0 = a[(a.controller == "MPC") & (a.sigma == 0) & (a.margin_kw == 0) & (a.weather == w)
                   & (a.event_days == n) & (a.notice_h == 24)]
            ratios.append(r.extra_cost_aed.mean() / m0.extra_cost_aed.mean())
    define("B/ruleOverMpc0/min", min(ratios), 1, "RB-E / exact-forecast MPC mean extra cost, 24 h cases")
    define("B/ruleOverMpc0/max", max(ratios), 1, "RB-E / exact-forecast MPC mean extra cost, 24 h cases")
    # ex-post smallest working margin is used by the fitted tree; record the MPC margin effect
    for sigma in (0.1, 0.2):
        for margin in (0.0, 1000.0, 2000.0):
            x = mp[(mp.weather == "tmy") & (mp.notice_h == 24) & (mp.event_days == 1) & (mp.sigma == sigma)
                   & (mp.margin_kw == margin)]
            define(f"B/mpcMargin/{SIGMA_KEYS[sigma]}/{int(margin)}", 100 * (x.violation_hours == 0).mean(), 0,
                   "results/mpc_events.csv, ordinary 1-day, 24 h")


# ---------------------------------------------------------------- sensitivity
SENS = [("Base case", None), ("Chiller kW/RT $-$15\\,\\%", "chillers.rated_kw_per_rt_0.476"),
        ("Chiller kW/RT +15\\,\\%", "chillers.rated_kw_per_rt_0.644"),
        ("Auxiliary kW/RT $-$15\\,\\%", "auxiliaries.kw_per_rt_0.1275"),
        ("Auxiliary kW/RT +15\\,\\%", "auxiliaries.kw_per_rt_0.1725"),
        ("Tank 7\\,500\\,\\RTh", "tank.capacity_rth_7500"), ("Tank 22\\,500\\,\\RTh", "tank.capacity_rth_22500"),
        ("Design peak 9\\,350\\,RT", "load.peak_rt_9350"), ("Design peak 11\\,550\\,RT", "load.peak_rt_11550"),
        ("Round trip 0.80", "tank.round_trip_efficiency_0.8"), ("Round trip 0.70", "tank.round_trip_efficiency_0.7"),
        ("Loss 0.04\\,\\%/h", "tank.loss_per_hour_0.0004"), ("Loss 0.16\\,\\%/h", "tank.loss_per_hour_0.0016"),
        ("Window 16:00--20:00", "window_16-20"), ("Window 20:00--24:00", "window_20-24"),
        ("Window 18:00--20:00", "window_18-20"), ("Window 17:00--23:00", "window_17-23"),
        ("\\tToUr{1.2}", "tou_1.2"), ("\\tToUr{2.0}", "tou_2.0")]


def sensitivity() -> None:
    section("sensitivity: results/sensitivity_*.csv; base case from results/comparison.csv")
    base = tmy("comparison")
    body = []
    for label, variant in SENS:
        if variant is None:
            d = base[base.tariff.isin(["tou_1.3", f"grid_peak|{LOW}"]) & (
                (base.controller.isin(["PF", "RB-TS"])) | ((base.controller == "MPC") & (base.sigma == 0.1)))]
        else:
            d = tmy(f"sensitivity_{variant}")
        cells = [label]
        for tariff in (["tou_1.3", f"grid_peak|{LOW}"] if not (variant or "").startswith("tou_") else
                       [variant, None]):
            for ctl in ("PF", "MPC", "RB-TS"):
                if tariff is None:
                    cells.append("")
                    continue
                v = d[(d.tariff == tariff) & (d.controller == ctl)].saving_pct.mean()
                key = f"S/{variant or 'base'}/{TARIFF_KEYS.get(tariff, tariff)}/{ctl}"
                define(key, v, 2, f"results/sensitivity_{variant}.csv" if variant else "results/comparison.csv")
                cells.append(fmt(v, 2))
        body.append(" & ".join(cells) + " \\\\")
    eff = [v for _, v in SENS if v and v.startswith(("chillers", "auxiliaries"))]
    deltas = []
    for v in eff:
        d = tmy(f"sensitivity_{v}")
        for tariff in ("tou_1.3", f"grid_peak|{LOW}"):
            for ctl in ("PF", "MPC", "RB-TS"):
                b = base[(base.tariff == tariff) & (base.controller == ctl) & ((base.sigma == 0.1) | (ctl != "MPC"))]
                deltas.append(abs(d[(d.tariff == tariff) & (d.controller == ctl)].saving_pct.mean() - b.saving_pct.mean()))
    define("S/effMaxDelta", max(deltas), 2, "largest change of a mean saving under chiller/auxiliary +-15 %, points")
    gaps = []
    for r in ("1.1", "1.3", "1.5"):
        x = base[base.tariff == f"tou_{r}"]
        gaps.append(x[x.controller == "PF"].saving_pct.mean() - x[(x.controller == "MPC") & (x.sigma == 0.1)].saving_pct.mean())
    for v in ("tou_1.2", "tou_2.0"):
        x = tmy(f"sensitivity_{v}")
        gaps.append(x[x.controller == "PF"].saving_pct.mean() - x[x.controller == "MPC"].saving_pct.mean())
    define("S/touMaxGap", max(gaps), 2, "largest PF - MPC(10 %) gap over ToU ratios 1.1-2.0, points")
    head = ("\\multirow{2}{*}{Variant} & \\multicolumn{3}{c}{\\tToU} & \\multicolumn{3}{c}{\\tGridL} \\\\\n"
            " & \\cPF & \\MPC & \\cRBTS & \\cPF & \\MPC & \\cRBTS")
    write_table("tab06-sensitivity", "One factor at a time: mean \\mSaving{} (\\%) over the \\nWeeks{} \\TMY "
                "weeks; \\MPC{} at 10\\,\\% forecast error (mean of \\res{set/seeds} seeds). For the \\tToUr{1.2} and "
                "\\tToUr{2.0} rows the left block is that tariff.", "tab:sensitivity", "lrrrrrr", head, body)


# ---------------------------------------------------------------- complexity and regime tree
def complexity() -> None:
    section("complexity: runtimes from results/comparison*.csv (ToU 1.3, TMY)")
    rows = pd.concat([tmy("comparison"), tmy("comparison_smpc"), tmy("comparison_sur")])
    d = rows[rows.tariff == "tou_1.3"]
    hours = 24 * (SC["weeks"]["warmup_days"] + 7)
    pf = d[d.controller == "PF"].saving_pct.mean()
    # Forecast, solver at each decision, other inputs, settings chosen on the other fold of weeks.
    spec = [("PF", 0.0, "Exact", "Yes", "--", "--"),
            ("MPC", 0.1, "48\\,h", "Yes", "Metered peak", "Margin \\margin{}"),
            ("SMPC", 0.1, "48\\,h", "Yes", "Metered peak, error spread", "--"),
            ("SUR", 0.1, "48\\,h", "No", "Trained on \\MPC{} runs", "Margin \\margin{}"),
            ("RB-T", 0.0, "--", "No", "Clock", "--"),
            ("RB-TS", 0.0, "--", "No", "Clock, tank, load", "Ceiling"),
            ("RB-L", 0.0, "--", "No", "Load", "Set point"),
            ("RB-P", 0.0, "--", "No", "Price", "--")]
    body = []
    for ctl, sigma, forecast, solver, other, tuned in spec:
        x = d[(d.controller == ctl) & (d.sigma == sigma)]
        per = x.seconds.mean() / (1 if ctl == "PF" else hours)
        key = ctl.replace("-", "")
        sec = f"{x.seconds.mean():.1f}/run" if ctl == "PF" else (
            f"{per:.3f}" if per >= 0.001 else "$<$0.001")
        define(f"K/{key}/sec", sec, source="results/comparison*.csv seconds / hourly decisions (PF: per run)")
        sh = 100 * x.saving_pct.mean() / pf
        define(f"K/{key}/share", sh, 0, "mean saving / PF saving, ToU 1.3")
        body.append(f"\\c{key} & {forecast} & {solver} & {other} & {tuned} & {sec} \\\\")
    rbe = "\\cRBE & -- & No & Warning, load, cap & -- & $<$0.001 \\\\"
    body = body[4:] + [rbe] + body[:4]  # rule-based first, as in Methods
    write_table("tab02-controllers", "What each controller needs to run. Tuned: the controller's free parameter, "
                "chosen out of sample. Time: s per hourly decision (\\cPF: one solve per run).", "tab:controllers",
                "lll>{\\raggedright\\arraybackslash}Xlr",
                "Controller & Forecast & Solver & Other inputs & Tuned & Time (s)", body, x=True)
    section("regime tree: results/regime_tree.txt")
    text = (RES / "regime_tree.txt").read_text()
    for block, key in (("tariffs", "tariffs"), ("sensitivity", "sens"), ("events", "events")):
        line = next(l for l in text.splitlines() if l.startswith(f"== {block}"))
        acc = float(line.split("accuracy ")[1].split(",")[0])
        maj = float(line.split("majority label ")[1])
        define(f"T/{key}/acc", 100 * acc, 0, "results/regime_tree.txt")
        define(f"T/{key}/maj", 100 * maj, 0, "results/regime_tree.txt")
    from regime_tree import event_rows, sensitivity_rows, tariff_rows  # same labels as the trees

    sr = sensitivity_rows()
    for eta in (0.8, 0.7):
        x = sr[(sr.round_trip == eta) & (sr.tariff == "tou_1.3")].label
        define(f"T/sens/tou/eta{int(eta * 10)}/mpc", 100 * (x == "MPC").mean(), 0, "regime_tree.sensitivity_rows, ToU 1.3")
    ev = event_rows().label.value_counts(normalize=True)
    for lab in ("SUR", "MPC", "RB-E", "none"):
        define(f"T/events/share/{lab.replace('-', '')}", 100 * ev.get(lab, 0.0), 0, "regime_tree.event_rows labels")
    t_all = tariff_rows()
    b = t_all[(t_all.grid_peak_charge == 1) & (t_all.own_peak_charge == 1) & (t_all.window_h == 4)]
    for sigma in (0.1, 0.2):
        define(f"T/both/{SIGMA_KEYS[sigma]}/smpc", 100 * (b[b.forecast_error == sigma].label == "SMPC").mean(), 0,
               "regime_tree.tariff_rows, both charges")

    t = tariff_rows()
    g = t[(t.grid_peak_charge == 1) & (t.window_h == 4) & (t.own_peak_charge == 0)]
    for sigma in (0.05, 0.1, 0.2):
        x = g[g.forecast_error == sigma].label
        define(f"T/grid/{SIGMA_KEYS[sigma]}/smpc", 100 * (x == "SMPC").mean(), 0, "regime_tree.tariff_rows")
        define(f"T/grid/{SIGMA_KEYS[sigma]}/rules", 100 * x.str.startswith("RB").mean(), 0, "regime_tree.tariff_rows")


# ---------------------------------------------------------------- output
def write_table(name: str, caption: str, label: str, cols: str, head: str, body: list[str], wide: bool = False,
                x: bool = False) -> None:
    env = "table*" if wide else "table"
    tab = ("tabularx}{\\columnwidth" if x else "tabular")  # x: X columns fill the column width
    size = "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}" if wide else "\\scriptsize\\setlength{\\tabcolsep}{2pt}"
    out = [f"% Generated by scripts/paper_numbers.py from results/; do not edit by hand.",
           f"\\begin{{{env}}}[t]", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\centering" + size,
           f"\\begin{{{tab}}}{{{cols}}}", "\\hline", head + " \\\\", "\\hline", *body, "\\hline",
           f"\\end{{{tab.split('}')[0]}}}", f"\\end{{{env}}}", ""]
    (PAPER / "tables").mkdir(exist_ok=True)
    (PAPER / "tables" / f"{name}.tex").write_text("\n".join(out))
    tables_md[name] = (caption, head, body)


# ---------------------------------------------------------------- Markdown supplement
tables_md: dict[str, tuple[str, str, list[str]]] = {}
SUPPLEMENT_IN, SUPPLEMENT = ROOT / "docs" / "supplement.md.in", ROOT / "docs" / "supplement.md"


def macros() -> dict[str, str]:
    """Plain-text bodies of the argument-free \\newcommand macros in paper-notes/symbols.tex."""

    import re

    text = (PAPER / "paper-notes" / "symbols.tex").read_text()
    return {m.group(1): m.group(2) for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", text, re.M)}


def to_md(tex: str, res: dict[str, str], mac: dict[str, str]) -> str:
    """LaTeX snippet of a caption or table cell to Markdown text (the subset the generated tables use)."""

    import re

    out = tex
    for _ in range(4):  # macros may expand to other macros
        out = re.sub(r"\\res\{([^}]*)\}", lambda m: res[m.group(1)], out)
        out = re.sub(r"\\tToUr\{([^}]*)\}", r"ToU<sub>\1</sub>", out)
        out = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])", lambda m: mac.get(m.group(1), "\\" + m.group(1)), out)
    out = re.sub(r"Table~\\ref\{tab:(\w+)\}", r"the \1 table", out)
    out = re.sub(r"\\ensuremath\{(.*?)\}(?=\s|$|[.,;)])", r"$\1$", out)
    out = re.sub(r"\\text(?:sf|bf|it)\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\textsubscript\{([^}]*)\}", r"<sub>\1</sub>", out)
    for a, b in (("\\xspace", ""), ("$-$", "\u2212"), ("$^*$", "*"), ("\\,", "\u2009"), ("\\%", "%"),
                 ("~", " "), ("--", "\u2013"), ("{}", "")):
        out = out.replace(a, b)
    return out.strip()


def md_header(head: str, res: dict[str, str], mac: dict[str, str]) -> list[str]:
    """One flat header row from a one- or two-row LaTeX header with \\multirow and \\multicolumn."""

    import re

    rows = [r.strip() for r in head.split("\\\\\n")]
    top: list[str] = []
    for cell in rows[0].split(" & "):
        cell = cell.strip()
        if m := re.match(r"\\multicolumn\{(\d+)\}\{\w+\}\{(.*)\}$", cell):
            top += [m.group(2)] * int(m.group(1))
        else:
            top.append(re.sub(r"\\multirow\{\d+\}\{\*\}\{(.*)\}$", r"\1", cell))
    if len(rows) > 1:
        low = [c.strip() for c in rows[1].split("&")]
        top = [f"{t} {b}" if t and b else (b or t) for t, b in zip(top, low)]
    return [to_md(c, res, mac) for c in top]


def md_table(name: str, res: dict[str, str], mac: dict[str, str]) -> str:
    caption, head, body = tables_md[name]
    cols = md_header(head, res, mac)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in body:
        cells = [to_md(c, res, mac) for c in r.removesuffix("\\\\").split(" & ")]
        cells = [c[:1].upper() + c[1:] for c in cells]  # table cells start with a capital
        rows.append("| " + " | ".join(cells) + " |")
    return to_md(caption, res, mac) + "\n\n" + "\n".join(rows)


def write_supplement() -> None:
    """Fill docs/supplement.md.in: {{res:key}} with a number, {{table:name}} with a generated table."""

    import re

    if not SUPPLEMENT_IN.exists():
        return
    res = {m.group(1): m.group(2) for m in (re.match(r"\\defres\{([^}]*)\}\{(.*)\} %", l) for l in lines) if m}
    mac = macros()
    fill = {"res": lambda k: to_md(res[k], res, mac), "table": lambda k: md_table(k, res, mac)}
    text = re.sub(r"\{\{(res|table):([^}]+)\}\}", lambda m: fill[m.group(1)](m.group(2)), SUPPLEMENT_IN.read_text())
    note = "<!-- Generated by scripts/paper_numbers.py from docs/supplement.md.in; do not edit by hand. -->\n"
    SUPPLEMENT.write_text(note + text)


def end_credit() -> None:
    section("end-of-run credit: results/end_soc_check.csv and the event files (scripts/credit.py)")
    from credit import events

    e = pd.read_csv(RES / "end_soc_check.csv")
    define("X/rateMin", e.rate_cap_aed_per_rth.min(), 2, "capped credit, AED per RT-h left")
    define("X/rateMax", e.rate_cap_aed_per_rth.max(), 2, "capped credit, AED per RT-h left")
    define("X/avgRateMin", e.rate_avg_aed_per_rth.min(), 2, "no-tank average rate (experiment B before), AED/RT-h")
    define("X/avgRateMax", e.rate_avg_aed_per_rth.max(), 2, "no-tank average rate (experiment B before), AED/RT-h")
    c = e[(e.source == "comparison") & (e.weather == "tmy")]
    for ctl in ("RB-T", "RB-TS", "RB-L", "RB-P"):
        define(f"X/endSoc/{ctl.replace('-', '')}", c[c.controller == ctl].end_soc_rth.mean(), 0,
               "mean RT-h left at the end, experiment C, TMY")
    gain = c.saving_cap_pct - c.saving_pct
    define("X/ruleGainMax", gain.groupby([c.tariff, c.controller]).mean().max(), 2, "largest mean saving added, points")
    s = pd.read_csv(RES / "end_soc_solved.csv")
    s = s[s.source.isin(["comparison", "comparison_smpc"]) & (s.weather == "tmy")]
    charge = s.tariff.str.split("|").str[0]
    mpc = s[s.controller == "MPC"]
    for name, t in (("own", "own_peak"), ("both", "both")):
        define(f"X/endSoc/MPC/{name}", mpc[charge[mpc.index] == t].end_soc_rth.mean().round(-2), 0, "MPC mean RT-h left, TMY, all errors")
    energy = mpc[charge[mpc.index].isin(["flat", "tou_1.1", "tou_1.3", "tou_1.5"])]
    define("X/endSoc/MPC/energy", energy.groupby("tariff").end_soc_rth.mean().max().round(-1), 0, "MPC largest mean RT-h left, flat/ToU")
    pts = 100 * s.end_soc_rth * s.rate_cap_aed_per_rth / s.base_cost_aed
    define("X/predGainMax", pts.groupby([s.tariff, s.controller, s.sigma]).mean().max(), 2,
           "MPC/SMPC: largest mean saving added, points")
    b = pd.concat([events(f) for f in ("mpc_events", "events_sur", "events_rule")])
    for ctl in ("MPC", "SUR", "RB-E"):
        x = b[(b.controller == ctl) & (b.weather == "tmy")]
        define(f"X/B/{ctl.replace('-', '')}/change", 100 * (x.extra_cost_aed.mean() / x.extra_cost_stored_aed.mean() - 1), 0,
               "change of mean extra cost, capped vs average-rate credit, %")


def pf_gap() -> None:
    section("perfect-forecast time limit: results/pf_gap.csv (scripts/pf_gap.py)")
    g = pd.read_csv(RES / "pf_gap.csv")
    assert len(g) == 38 and set(g.time_limit_s) == {900.0, 10800.0}
    short, long = g[g.time_limit_s == 900].set_index(["week_start", "tariff"]), g[g.time_limit_s == 10800].set_index(["week_start", "tariff"])
    define("P/gap900", short.mip_gap_pct.max(), 2, "largest MIP gap at 900 s, % of the objective")
    define("P/gap3h", long.mip_gap_pct.max(), 2, "largest MIP gap after 3 h, %")
    define("P/savingChange", (long.saving_pct - short.saving_pct).abs().max(), 3, "largest saving change 900 s -> 3 h, points")
    define("P/boundRoom", (long.saving_bound_pct - long.saving_pct).max(), 2, "largest saving the 3 h bound still allows above the run, points")


def figure_labels() -> None:
    section("figure labels: scripts/paper_figures.py constants")
    import datetime as dt
    import re

    week = re.search(r'TRACE_WEEK, TRACE_DAY, TRACE_TARIFF = "([0-9-]+)"', (ROOT / "scripts" / "paper_figures.py").read_text())
    d = dt.date.fromisoformat(week.group(1))
    define("F/traceWeek", f"{d.day} {d:%B}", 0, "paper_figures.TRACE_WEEK (fig. 3)")


def sensitivity_design() -> None:
    """The one-factor settings named in Methods, from configs/scenarios.toml, with the stated relations checked."""

    section("sensitivity design: configs/scenarios.toml [sensitivity] variants")
    vals: dict[str, list[float]] = {}
    for item in SC["sensitivity"]["variants"]:
        name, value = item.split("=")
        if name != "window":
            vals.setdefault(name, []).append(float(value))
    rel = lambda name, section, key: [round(x / CFG[section][key], 4) for x in vals[name]]  # noqa: E731
    assert rel("chillers.rated_kw_per_rt", "chillers", "rated_kw_per_rt") == [0.85, 1.15]
    assert rel("auxiliaries.kw_per_rt", "auxiliaries", "kw_per_rt") == [0.85, 1.15]
    assert rel("tank.capacity_rth", "tank", "capacity_rth") == [0.5, 1.5]
    assert rel("tank.loss_per_hour", "tank", "loss_per_hour") == [0.5, 2.0]
    peak = vals["load.peak_rt"]
    define("Sd/peakLo", peak[0], 0, "design peak, low variant, RT")
    define("Sd/peakHi", peak[1], 0, "design peak, high variant, RT")
    define("Sd/peakLoPct", 100 * (1 - peak[0] / CFG["load"]["peak_rt"]), 0, "design peak low variant, % below base")
    define("Sd/peakHiPct", 100 * (peak[1] / CFG["load"]["peak_rt"] - 1), 0, "design peak high variant, % above base")
    eta = vals["tank.round_trip_efficiency"]
    define("Sd/etaA", eta[0], 1, "round trip variant")
    define("Sd/etaB", eta[1], 1, "round trip variant")
    tou = vals["tou"]
    define("Sd/touA", tou[0], 1, "time-of-use ratio variant")
    define("Sd/touB", tou[1], 1, "time-of-use ratio variant")
    windows = [i.split("=")[1] for i in SC["sensitivity"]["variants"] if i.startswith("window=")]
    assert windows == ["16-20", "20-24", "18-20", "17-23"], windows  # as named in Methods


def rule_settings() -> None:
    section("rule settings chosen out of sample: results/rule_settings_cv.csv (scripts/rule_settings_cv.py)")
    cv = pd.read_csv(RES / "rule_settings_cv.csv")
    ts, rl = cv[cv.controller == "RB-TS"], cv[cv.controller == "RB-L"]
    define("R/ceilMin", ts.rb_production_ceiling_rt.min(), 0, "RB-TS ceiling chosen on one fold, RT")
    define("R/ceilMax", ts.rb_production_ceiling_rt.max(), 0, "RB-TS ceiling chosen on the other fold, RT")
    assert (ts.rb_soc_floor_rth == 0).all()
    define("R/setMin", rl.rbl_setpoint_rt.min(), 0, "RB-L set point chosen on one fold, RT")
    define("R/setMax", rl.rbl_setpoint_rt.max(), 0, "RB-L set point chosen on the other fold, RT")


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    setup_numbers()
    experiment_a()
    means = comparison()
    comparison_table(means)
    measures_table()
    events()
    end_credit()
    rule_settings()
    sensitivity_design()
    figure_labels()
    pf_gap()
    sensitivity()
    complexity()
    head = ["% Generated by scripts/paper_numbers.py from results/ and configs/; do not edit by hand.",
            "% \\res{key} prints a number; an unknown key stops the build.",
            "\\makeatletter",
            "\\newcommand{\\defres}[2]{\\expandafter\\def\\csname res@#1\\endcsname{#2}}",
            "\\newcommand{\\res}[1]{\\ifcsname res@#1\\endcsname\\csname res@#1\\endcsname"
            "\\else\\errmessage{No result #1 in numbers.tex}\\fi}",
            "\\makeatother"]
    (PAPER / "paper-notes").mkdir(exist_ok=True)
    (PAPER / "paper-notes" / "numbers.tex").write_text("\n".join(head + lines) + "\n")
    write_supplement()
    print(f"{len([l for l in lines if l.startswith(chr(92))])} numbers")


if __name__ == "__main__":
    main()
