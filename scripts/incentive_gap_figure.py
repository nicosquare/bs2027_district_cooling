"""Break-even figure from results/incentive_gap_tou.csv (run scripts/incentive_gap.py first).

    uv run python scripts/incentive_gap_figure.py [--out paper/figures/incentive_gap_tou.pgf]

(a) tank saving against the no-tank plant under the same time-of-use prices, (b) mean
window cut the operator then delivers, by peak/off-peak price ratio and round-trip efficiency.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("pgf" if __name__ == "__main__" else "Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#257de0", "#f47230", "#00b894")  # categorical slots 1-3, fixed order
MARKERS = ("o", "s", "^")

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=str(ROOT / "paper" / "figures" / "incentive_gap_tou.pgf"))
args = parser.parse_args()

rows = list(csv.DictReader((ROOT / "results" / "incentive_gap_tou.csv").open()))
etas = sorted({float(r["eta"]) for r in rows}, reverse=True)
plt.rcParams.update({"font.size": 8, "pgf.rcfonts": False, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax_s, ax_c) = plt.subplots(1, 2, figsize=(6.3, 2.4), constrained_layout=True)
for eta, color, marker in zip(etas, COLORS, MARKERS):
    sel = [r for r in rows if float(r["eta"]) == eta]
    ratio = [float(r["ratio"]) for r in sel]
    label = rf"$\eta={eta:.1f}$"
    ax_s.plot(ratio, [float(r["saving_pct"]) for r in sel], color=color, marker=marker, markersize=4, linewidth=1.5, label=label)
    ax_c.plot(ratio, [float(r["mean_window_cut_kw"]) / 1000 for r in sel], color=color, marker=marker, markersize=4, linewidth=1.5, label=label)
    ax_s.axvline(1.0 / eta, color=color, linewidth=0.8, linestyle=":")
ax_s.set(xlabel="peak / off-peak price ratio", ylabel="tank saving (%)", title="(a) operator saving", ylim=(0, None))
ax_c.set(xlabel="peak / off-peak price ratio", ylabel="mean window cut (MW)", title="(b) cut delivered", ylim=(0, None))
for ax in (ax_s, ax_c):
    ax.grid(True, linewidth=0.4, color="#dddddd")
    ax.set_axisbelow(True)
ax_s.legend(frameon=False, loc="upper left")
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
