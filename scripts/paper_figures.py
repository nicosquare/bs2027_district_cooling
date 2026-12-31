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
TRACE_JOBS = [("PF", 0.0, 0), ("MPC", 0.1, 20261209), ("SMPC", 0.1, 20261209), ("SUR", 0.1, 20261209), ("RB-T", 0.0, 0)]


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


def fig3_week():
    """The week folded into one day, one panel per controller: plant power (top) and stored cooling (bottom), mean over
    the 7 days with the daily range shaded (the bill is a maximum, so a range, not a std); the no-tank mean in grey;
    the dashed line is the billed peak (the week's highest window hour)."""
    t = np.load(TRACES)
    h = np.arange(25)                                   # hour 24 repeats the next day's 0:00 so each line reaches 24
    series = [("MPC_0.1", "MPC", "MPC, 10\\% error"), ("RB-T_0", "RULE", "RB-T")]  # the contrast the text uses
    fig, axes = plt.subplots(2, len(series), figsize=(COL, 2.2), sharex=True, sharey="row", constrained_layout=True)

    def days(v):
        v = np.append(v, v[-1])
        return np.array([v[24 * d:24 * d + 25] for d in range(7)])

    base = days(t["base_kw"] / 1000)
    for c, (key, style, title) in enumerate(series):
        ax_p, ax_s = axes[:, c]
        col = STYLE["MPC"]["color"]                     # one colour: each panel is one controller, named in its title
        for ax in (ax_p, ax_s):
            ax.axvspan(18, 22, color=GRID, linewidth=0)
            grid(ax)
        ax_p.plot(h, base.mean(0), color=MUTED, linewidth=0.8)
        kw = t[key + "_kw"] / 1000
        for ax, v in ((ax_p, days(kw)), (ax_s, days(t[key + "_soc"] / 1000))):
            ax.fill_between(h, v.min(0), v.max(0), color=col, alpha=0.25, linewidth=0)
            ax.plot(h, v.mean(0), color=col, linewidth=1.0)
        billed = max(kw[24 * d + 18:24 * d + 22].max() for d in range(7))
        ax_p.axhline(billed, color=INK, linewidth=0.6, linestyle="--")
        if key == "RB-T_0":                             # below the line, where RB-T's curve leaves room
            ax_p.text(7, billed - 0.15, "Billed peak", color=INK, fontsize=7, va="top")
        ax_p.set_title(f"{title} ({float(t[key + '_saving']):.2f}\\%)", color=INK)
        ax_s.set(xticks=[0, 6, 12, 18, 24], xlim=(0, 24))
    axes[0, 0].set_ylabel("Power (MW)")
    axes[1, 0].set_ylabel("Stored\n(1000 RT h)")
    fig.supxlabel("Hour of day", fontsize=8, color=INK)
    save(fig, "fig3_week")


def fig4_savings():
    """Table 4 as small multiples: mean saving against forecast error for the predictive controllers, one panel per
    demand signal (high rates), with PF (dashed) and RB-T (dotted, no forecast) as horizontal references."""
    d = pd.concat([tmy("comparison"), tmy("comparison_smpc"), tmy("comparison_sur")])
    m = d.groupby(["tariff", "controller", "sigma"]).saving_pct.mean()
    hi = "EIA CT aeroderivative"
    panels = [("tou_1.3", "ToU$_{1.3}$"), (f"grid_peak|{hi}", "Peak$_{\\mathrm{high}}$"),
              (f"own_peak|{hi}", "Max$_{\\mathrm{high}}$"), (f"both|{hi}", "Both$_{\\mathrm{high}}$")]
    fig, axes = plt.subplots(2, 2, figsize=(COL, 2.6), sharex=True, constrained_layout=True)
    for ax, (tariff, title) in zip(axes.flat, panels):
        grid(ax)
        ax.axhline(m[(tariff, "PF", 0.0)], color=INK, linewidth=0.8, linestyle="--")
        ax.axhline(m[(tariff, "RB-T", 0.0)], color=MUTED, linewidth=1.4, linestyle=":")
        ax.axhline(0, color=MUTED, linewidth=0.5)
        for ctl in ("MPC", "SMPC", "SUR"):
            v = m.xs((tariff, ctl), level=("tariff", "controller"))
            st = STYLE[ctl]
            ax.plot(100 * v.index, v.values, color=st["color"], marker=st["marker"], label=st["label"])
        ax.set_title(title, color=INK, pad=2)
        ax.set(xticks=[0, 5, 10, 20], xlim=(-1, 21))
    axes[0, 0].plot([], [], color=INK, linewidth=0.8, linestyle="--", label="Perfect forecast")
    axes[0, 0].plot([], [], color=MUTED, linewidth=1.4, linestyle=":", label="RB-T")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=7,
               handlelength=1.6, columnspacing=1.0)
    fig.supylabel("Saving (\\%)", fontsize=8, color=INK)
    fig.supxlabel("Day-ahead forecast error (\\%)", fontsize=8, color=INK)
    save(fig, "fig4_savings")


FIGURES = {1: fig1_net_load, 3: fig3_week, 4: fig4_savings}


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
