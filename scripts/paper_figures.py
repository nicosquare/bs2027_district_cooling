"""Paper figures (matplotlib PGF, \\input from paper/figures/) from the results of the approved experiments.

    uv run python scripts/paper_figures.py --traces      # once: hourly traces of one grid-peak week (fig. 3)
    uv run python scripts/paper_figures.py [--only N]    # write paper/figures/fig<N>_*.pgf

Inputs are the untracked results/*.csv of experiments A-C, the sensitivity, surrogate and event runs.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "paper" / "figures"
TRACES = RES / "figure_traces.npz"
TRACE_WEEK, TRACE_DAY, TRACE_TARIFF = "2027-08-17", 228, "grid_peak|Lazard gas peaking low"
TRACE_JOBS = [("PF", 0.0, 0), ("MPC", 0.0, 0), ("MPC", 0.1, 20261209), ("RB-T", 0.0, 0)]


def trace(spec):
    from controller_comparison import run, tariffs
    from mpc_events import year_arrays

    controller, sigma, seed = spec
    cfg, sc = year_arrays("tmy")[:2]
    tariff = next(t for t in tariffs(cfg, sc) if t["tariff"] == TRACE_TARIFF)
    row, tr, base, warm, _ = run(("tmy", TRACE_DAY, tariff, controller, sigma, seed, (18, 22)), keep=True)
    assert row["week_start"] == TRACE_WEEK
    return spec, tr.total_kw[warm:], tr.soc_rth[warm:], base, row["saving_pct"]


def write_traces() -> None:
    with Pool(len(TRACE_JOBS)) as pool:
        out = pool.map(trace, TRACE_JOBS)
    data = {"base_kw": out[0][3]}
    for (ctl, sigma, _), kw, soc, _, saving in out:
        key = f"{ctl}_{sigma:g}"
        data[f"{key}_kw"], data[f"{key}_soc"], data[f"{key}_saving"] = kw, soc, saving
    np.savez(TRACES, **data)
    print({k: float(v) for k, v in data.items() if k.endswith("saving")})

COL, FULL = 3.19, 6.69  # template column and text width, inches
INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
# one colour per controller in every figure (categorical slots 1-4 in fixed order); PF is the bound, drawn in ink
STYLE = {
    "PF": dict(color=INK, linestyle="--", marker="", label="Perfect forecast"),
    "MPC": dict(color="#257de0", linestyle="-", marker="o", label="MPC"),
    "RULE": dict(color="#f47230", linestyle="-", marker="s", label="Best rule"),
    "SMPC": dict(color="#00b894", linestyle="-", marker="^", label="Scenario MPC"),
    "SUR": dict(color="#d28e05", linestyle="-", marker="D", label="Surrogate"),
}
TARIFFS = [("tou_1.3", "Time-of-use 1.3"), ("grid_peak|Lazard gas peaking low", "Grid-peak charge"),
           ("own_peak|Lazard gas peaking low", "Own-peak charge"), ("flat", "Flat")]
RULES = ["RB-T", "RB-TS", "RB-L", "RB-P"]
SIGMAS = [0.0, 0.05, 0.1, 0.2]
plt.rcParams.update({"font.size": 8, "pgf.rcfonts": False, "pgf.texsystem": "pdflatex", "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "lines.linewidth": 1.4,
                     "lines.markersize": 3.5, "legend.frameon": False, "axes.titlesize": 8})


def grid(ax):
    ax.grid(True, linewidth=0.4, color=GRID)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pgf")
    plt.close(fig)
    print("wrote", name)


def tmy(name):
    from credit import comparison  # runs credited for the cooling left at the end

    d = comparison(name)
    return d[d.weather == "tmy"]


def fig1_net_load():
    d = pd.read_csv(RES / "net_load_window.csv")
    fig, ax = plt.subplots(figsize=(COL, 1.7), constrained_layout=True)
    ax.axvspan(18, 22, color=GRID, linewidth=0)
    ax.plot(d.hour, d.demand_mw / 1000, color=MUTED, linewidth=1.0)
    ax.plot(d.hour, d.net_mw_pv_3160 / 1000, color=INK)
    ax.annotate("demand", (d.hour[11], d.demand_mw[11] / 1000), xytext=(0, 4), textcoords="offset points",
                color=MUTED, ha="center")
    ax.annotate("net of PV", (d.hour[12], d.net_mw_pv_3160[12] / 1000), xytext=(0, 5), textcoords="offset points",
                color=INK, ha="right")
    ax.text(20, ax.get_ylim()[0] + 0.2, "peak\nwindow", ha="center", va="bottom", color=MUTED)
    pk = d.net_mw_pv_3160.idxmax()  # the hour gas plants must cover; gross peaks earlier, partly served by PV
    ax.plot(d.hour[pk], d.net_mw_pv_3160[pk] / 1000, "o", color=INK, markersize=3)
    ax.annotate("net peak", (d.hour[pk], d.net_mw_pv_3160[pk] / 1000), xytext=(4, 2), textcoords="offset points",
                color=INK, ha="left", va="bottom")
    ax.set(xlabel="hour of day (August)", ylabel="DEWA load (GW)", xlim=(0, 23), xticks=range(0, 24, 3))
    grid(ax)
    save(fig, "fig1_net_load")


def season_choice(runs: pd.DataFrame) -> pd.DataFrame:
    """Per forecast error, the cheapest margin that misses no window hour (mean over seeds), or else the margin
    that misses fewest. Columns z_aed and violation_hours, indexed by sigma."""

    m = runs.groupby(["sigma", "margin_kw"])[["z_aed", "violation_hours"]].mean().reset_index()
    return m.sort_values(["violation_hours", "z_aed"]).groupby("sigma").first()


def fig2_incentive_gap():
    """Season cut: the plant operator's cost C per controller and forecast error (hollow: hours missed), against
    the grid's value V. C is the energy cost only; the penalty is left to the text."""

    pay = pd.read_csv(RES / "mpc_penalty.csv").groupby("peaker").payment_aed.first()
    rule = pd.read_csv(RES / "season_rule.csv").iloc[0]
    series = [("MPC", "MPC", season_choice(pd.read_csv(RES / "mpc_incentive_cuts.csv"))),
              ("SUR", "Surrogate", season_choice(pd.read_csv(RES / "season_sur.csv")))]
    fig, ax = plt.subplots(figsize=(COL, 1.9), constrained_layout=True)
    y = {s: k for k, s in enumerate(SIGMAS[::-1])}
    ax.axvspan(pay.min() / 1e3, pay.max() / 1e3, color=GRID, linewidth=0)
    ax.text(np.sqrt(pay.min() * pay.max()) / 1e3, len(SIGMAS) - 0.55, "grid's\nvalue $V$", color=INK, ha="center",
            va="bottom", fontsize=7)
    handles = []
    for (key, label, d), dy in zip(series, (0.12, -0.12)):
        st = STYLE[key]
        for sigma, row in d.iterrows():
            ax.plot(row.z_aed / 1e3, y[sigma] + dy, marker=st["marker"], color=st["color"], linestyle="",
                    markersize=4.5, markerfacecolor=st["color"] if row.violation_hours == 0 else "white")
        handles.append(plt.Line2D([], [], color=st["color"], marker=st["marker"], linestyle="", label=label))
    assert rule.violation_hours == 0
    ax.axvline(rule.z_aed / 1e3, color=STYLE["RULE"]["color"], linewidth=1.2)
    handles.append(plt.Line2D([], [], color=STYLE["RULE"]["color"], label="RB-E"))
    handles.append(plt.Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", linestyle="",
                              label="hours missed"))
    ax.set_xscale("log")
    ax.set(yticks=list(y.values()), yticklabels=[f"{s:.0%}" for s in y], ylabel="forecast error",
           xlabel="$C$ and $V$, thousand AED per season (log scale)",
           ylim=(-0.5, len(SIGMAS) + 0.4), xlim=(15, 2000))
    fig.legend(handles=handles, ncol=4, loc="outside upper center", handletextpad=0.3, columnspacing=0.8,
               fontsize=7)
    grid(ax)
    save(fig, "fig2_incentive_gap")


def fig3_week():
    t = np.load(TRACES)
    hours = np.arange(t["base_kw"].size)
    fig, (ax_p, ax_s) = plt.subplots(2, 1, figsize=(FULL, 2.9), sharex=True, constrained_layout=True)
    for ax in (ax_p, ax_s):
        for d in range(7):
            ax.axvspan(24 * d + 18, 24 * d + 22, color=GRID, linewidth=0)
        grid(ax)
    ax_p.plot(hours, t["base_kw"] / 1000, color=MUTED, linewidth=1.0, label="No tank")
    series = [("PF_0", "PF", "Perfect forecast"), ("MPC_0.1", "MPC", "MPC, 10\\% error"), ("RB-T_0", "RULE", "RB-T")]
    for key, style, label in series:
        st = {**STYLE[style], "marker": "", "label": f"{label} ({float(t[key + '_saving']):.2f}\\%)"}
        ax_p.plot(hours, t[key + "_kw"] / 1000, **st, linewidth=1.0)
        ax_s.plot(hours, t[key + "_soc"] / 1000, **{**st, "label": None}, linewidth=1.0)
    ax_p.set(ylabel="plant power (MW)")
    ax_s.set(xlabel=f"hour of the week from {TRACE_WEEK} (grey: 18:00--22:00)",
             xticks=range(0, 169, 24), xlim=(0, 168))
    ax_s.set_ylabel("stored (1000 RT h)")
    ax_p.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    save(fig, "fig3_week")


def comparison_means():
    base = tmy("comparison")
    out = {}
    for tariff, _ in TARIFFS:
        d = base[base.tariff == tariff]
        rules = d[d.controller.isin(RULES)].groupby("controller").saving_pct.mean()
        out[tariff] = {
            "PF": d[d.controller == "PF"].saving_pct.mean(),
            "MPC": d[d.controller == "MPC"].groupby("sigma").saving_pct.mean(),
            "RULE": (rules.idxmax(), rules.max()),
        }
        for name, ctl in (("comparison_smpc", "SMPC"), ("comparison_sur", "SUR")):
            x = tmy(name)
            x = x[x.tariff == tariff]
            if len(x):
                out[tariff][ctl] = x.groupby("sigma").saving_pct.mean()
    return out


def fig4_comparison():
    means = comparison_means()
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.9), constrained_layout=True)
    for ax, (tariff, title) in zip(axes, TARIFFS):
        m = means[tariff]
        x = np.array(SIGMAS) * 100
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.plot(x, [m["PF"]] * 4, **STYLE["PF"])
        rule, value = m["RULE"]
        ax.plot(x, [value] * 4, **{**STYLE["RULE"], "marker": "", "label": f"Best rule"})
        ax.annotate(rule, (x[-1], value), xytext=(0, 3), textcoords="offset points", ha="right", color=INK)
        for ctl in ("MPC", "SMPC", "SUR"):
            if ctl in m:
                ax.plot(m[ctl].index * 100, m[ctl].values, **STYLE[ctl])
        ax.set(title=title, xticks=x, xlabel="forecast error (\\%)")
        grid(ax)
    axes[0].set_ylabel("saving (\\% of no-tank bill)")
    handles = [plt.Line2D([], [], **STYLE[k]) for k in ("PF", "MPC", "SMPC", "SUR", "RULE")]
    fig.legend(handles=handles, ncol=5, loc="outside upper center")
    save(fig, "fig4_comparison")


def fig5_events():
    """Share of event cases with no missed hour against the safety margin, by warning, weather and length."""

    from credit import events

    rows = pd.concat([events(f) for f in ("mpc_events", "events_sur", "events_rule")])
    sigma = 0.1
    fig, axes = plt.subplots(2, 4, figsize=(FULL, 3.0), sharex=True, sharey=True, constrained_layout=True)
    panels = [("tmy", 1, "ordinary, 1 day"), ("tmy", 3, "ordinary, 3 days"), ("heat", 1, "heat wave, 1 day"),
              ("heat", 3, "heat wave, 3 days")]
    for i, notice in enumerate((24, 6)):
        for j, (weather, days, title) in enumerate(panels):
            ax = axes[i, j]
            d = rows[(rows.weather == weather) & (rows.event_days == days) & (rows.notice_h == notice)]
            for ctl, style, sg in (("MPC", "MPC", sigma), ("SUR", "SUR", sigma), ("RB-E", "RULE", 0.0)):
                x = d[(d.controller == ctl) & (d.sigma == sg)]
                share = x.groupby("margin_kw").violation_hours.apply(lambda v: (v == 0).mean() * 100)
                ax.plot(share.index / 1000, share.values, **STYLE[style])
            ax.set(ylim=(-5, 105), xticks=[0, 1, 2])
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"{notice} h warning:\nno miss (\\%)")
            if i == 1:
                ax.set_xlabel("margin (MW)")
            grid(ax)
    handles = [plt.Line2D([], [], **{**STYLE["MPC"], "label": "MPC, 10\\% error"}),
               plt.Line2D([], [], **{**STYLE["SUR"], "label": "Surrogate, 10\\% error"}),
               plt.Line2D([], [], **{**STYLE["RULE"], "label": "Rule RB-E (no forecast)"})]
    fig.legend(handles=handles, ncol=3, loc="outside upper center")
    save(fig, "fig5_events")


def fig7_complexity():
    """Mean runtime per hourly decision against the share of the perfect-forecast saving (ToU 1.3, 10 % error)."""

    tariff, sigma, hours = "tou_1.3", 0.1, 24 * 9
    base = tmy("comparison")
    d = base[base.tariff == tariff]
    pf = d[d.controller == "PF"].saving_pct.mean()
    points = {"Perfect forecast": (d[d.controller == "PF"].seconds.mean() / hours, 1.0, "PF")}
    for ctl, frame, style in (("MPC", d, "MPC"), ("SMPC", tmy("comparison_smpc"), "SMPC"),
                              ("SUR", tmy("comparison_sur"), "SUR")):
        x = frame[(frame.tariff == tariff) & (frame.controller == ctl) & (frame.sigma == sigma)]
        points[STYLE[style]["label"]] = (x.seconds.mean() / hours, x.saving_pct.mean() / pf, style)
    rb = d[d.controller == "RB-TS"]
    points["Rule (RB-TS)"] = (1e-5, rb.saving_pct.mean() / pf, "RULE")  # rules: under 0.1 ms, drawn at 10 us
    fig, ax = plt.subplots(figsize=(COL, 1.9), constrained_layout=True)
    for label, (sec, share, style) in points.items():
        st = STYLE[style]
        ax.plot(sec, share * 100, marker=st["marker"] or "o", color=st["color"], linestyle="", markersize=5)
        ax.annotate(label, (sec, share * 100), xytext=(4, -3), textcoords="offset points", color=INK)
    ax.set_xscale("log")
    ax.set(xlabel="computing time per hourly decision (s)", ylabel="share of PF saving (\\%)", xlim=(5e-6, 50),
           ylim=(0, 110))
    grid(ax)
    save(fig, "fig7_complexity")


def fig8_tornado():
    """MPC at 10 % error, ToU 1.3: saving in each one-factor variant against the base case."""

    base = tmy("comparison")
    ref = base[(base.tariff == "tou_1.3") & (base.controller == "MPC") & (base.sigma == 0.1)].saving_pct.mean()
    pairs = [("Round-trip efficiency 0.8 / 0.7", "tank.round_trip_efficiency_0.8", "tank.round_trip_efficiency_0.7"),
             ("Tank 7,500 / 22,500 RT h", "tank.capacity_rth_7500", "tank.capacity_rth_22500"),
             ("Design peak 9,350 / 11,550 RT", "load.peak_rt_9350", "load.peak_rt_11550"),
             ("Window 2 h / 6 h", "window_18-20", "window_17-23"),
             ("Tank loss 0.04 / 0.16 \\%/h", "tank.loss_per_hour_0.0004", "tank.loss_per_hour_0.0016"),
             ("Chiller kW/RT $\\pm$15 \\%", "chillers.rated_kw_per_rt_0.476", "chillers.rated_kw_per_rt_0.644"),
             ("Auxiliary kW/RT $\\pm$15 \\%", "auxiliaries.kw_per_rt_0.1275", "auxiliaries.kw_per_rt_0.1725")]

    def value(variant):
        s = pd.read_csv(RES / f"sensitivity_{variant}_summary.csv")
        return s[(s.tariff == "tou_1.3") & (s.controller == "MPC")].saving_pct_mean.iloc[0]

    fig, ax = plt.subplots(figsize=(COL, 2.0), constrained_layout=True)
    for i, (label, lo, hi) in enumerate(pairs[::-1]):
        for variant, color in ((lo, STYLE["MPC"]["color"]), (hi, STYLE["RULE"]["color"])):
            v = value(variant)
            ax.barh(i, v - ref, left=ref, color=color, height=0.6)
    ax.axvline(ref, color=INK, linewidth=0.8)
    ax.set(yticks=range(len(pairs)), yticklabels=[p[0] for p in pairs[::-1]],
           xlabel="MPC saving (\\%)")
    ax.text(ref, len(pairs) - 0.4, f"base {ref:.2f}", ha="center", va="bottom", color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=STYLE[k]["color"]) for k in ("MPC", "RULE")]
    ax.legend(handles, ["first value", "second value"], loc="lower left", fontsize=7)
    grid(ax)
    save(fig, "fig8_tornado")


FIGURES = {1: fig1_net_load, 2: fig2_incentive_gap, 3: fig3_week, 4: fig4_comparison, 5: fig5_events, 7: fig7_complexity,
           8: fig8_tornado}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", action="store_true")
    parser.add_argument("--only", type=int, default=0)
    args = parser.parse_args()
    if args.traces:
        write_traces()
        return
    for number, make in FIGURES.items():
        if args.only in (0, number) and (number != 3 or TRACES.exists()):
            make()


if __name__ == "__main__":
    main()
