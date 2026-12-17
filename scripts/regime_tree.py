"""Check the regime map (paper fig. 6) with decision trees fitted to the run results.

    uv run python scripts/regime_tree.py

Three trees, each on the runs that share one set of candidate controllers:
- tariffs: experiment C (TMY weeks, both windows) with scenario MPC and the surrogate; label = the controller with
  the largest saving among MPC, SMPC, SUR, the four rules and an idle tank (saving 0);
- sensitivity: one factor at a time; label among MPC (10 % error), RB-TS and idle;
- events: experiment B; label = the cheapest controller with no missed hour (RB-E at 0 margin, MPC or SUR at their
  smallest margin with no miss), or "none".
Prints each tree, its accuracy on held-out weeks (two folds, alternate weeks) and the label shares. Writes
results/regime_tree.txt and each tree as TikZ (paper/figures/fig6b_<name>.tex), subtrees with one label merged.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DEPTH, LEAF = 4, 0.03  # shallow, every leaf holds at least 3 % of the rows
FIGURES = ROOT / "paper" / "figures"
NAMES = {"price_ratio": "price ratio", "own_peak_charge": "own-peak charge?", "grid_peak_charge": "grid-peak charge?",
         "high_demand_rate": "high demand rate?", "forecast_error": "forecast error", "window_h": "window (h)",
         "round_trip": "round trip", "tank_rth": "tank (RT\\,h)", "heat_wave": "heat wave?", "event_days": "event days",
         "warning_h": "warning (h)"}
LABELS = {"SMPC": "scenario MPC", "SUR": "surrogate", "idle": "idle tank", "none": "none reliable", "RB-E": "rule RB-E"}


def tariff_features(tariff: str) -> dict:
    kind = "tou" if tariff.startswith("tou") else tariff.split("|")[0]
    return {"price_ratio": float(tariff.split("_")[1]) if kind == "tou" else 1.0,
            "own_peak_charge": float(kind in ("own_peak", "both")),
            "grid_peak_charge": float(kind in ("grid_peak", "both")),
            "high_demand_rate": float("aeroderivative" in tariff)}


def best(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per key, the controller with the largest saving, or "idle" if none saves (an idle tank saves 0)."""

    frame = frame.reset_index(drop=True)
    pick = frame.loc[frame.groupby(keys).saving_pct.idxmax()].set_index(keys)
    label = pick.controller.where(pick.saving_pct > 0.0, "idle")
    return label.rename("label").reset_index()


def tariff_rows() -> pd.DataFrame:
    out = []
    for name, window in (("comparison", 4), ("comparison_window_12_18", 6)):
        c = pd.read_csv(RES / f"{name}.csv")
        extra = [pd.read_csv(RES / f) for f in ("comparison_smpc.csv", "comparison_sur.csv")] if window == 4 else []
        c = pd.concat([c, *extra])
        c = c[(c.weather == "tmy") & (c.controller != "PF")]
        rules = c[c.controller.str.startswith("RB")]
        fc = c[~c.controller.str.startswith("RB")]
        # every forecast run competes with the rules of its week and tariff (rules use no forecast)
        runs = fc[["week_start", "tariff", "sigma", "seed"]].drop_duplicates()
        both = pd.concat([fc, runs.merge(rules.drop(columns=["sigma", "seed"]), on=["week_start", "tariff"])])
        lab = best(both, ["week_start", "tariff", "sigma", "seed"])
        lab["window_h"] = window
        out.append(lab)
    rows = pd.concat(out)
    feats = pd.DataFrame([tariff_features(t) for t in rows.tariff], index=rows.index)
    return pd.concat([rows, feats], axis=1).rename(columns={"sigma": "forecast_error"})


def sensitivity_rows() -> pd.DataFrame:
    out = []
    for path in sorted(RES.glob("sensitivity_*.csv")):
        if path.stem.endswith("summary"):
            continue
        variant = path.stem.removeprefix("sensitivity_")
        s = pd.read_csv(path)
        s = s[(s.weather == "tmy") & (s.controller != "PF")]
        rb = s[s.controller == "RB-TS"]
        runs = s[s.controller == "MPC"][["week_start", "tariff", "seed"]].drop_duplicates()
        both = pd.concat([s[s.controller == "MPC"], runs.merge(rb.drop(columns=["seed"]), on=["week_start", "tariff"])])
        lab = best(both, ["week_start", "tariff", "seed"])
        lab["variant"] = variant
        out.append(lab)
    rows = pd.concat(out)
    v = rows.variant
    num = lambda prefix, default: np.where(v.str.startswith(prefix), pd.to_numeric(v.str.split("_").str[-1], errors="coerce"), default)  # noqa: E731
    rows["round_trip"] = num("tank.round_trip", 0.9)
    rows["tank_rth"] = num("tank.capacity", 15000.0)
    rows["window_h"] = np.where(v.str.startswith("window"), v.str.extract(r"(\d+)-(\d+)").astype(float).diff(axis=1)[1], 4.0)
    rows["price_ratio"] = np.where(v.str.startswith("tou_"), num("tou_", 1.3), [tariff_features(t)["price_ratio"] for t in rows.tariff])
    rows["grid_peak_charge"] = [tariff_features(t)["grid_peak_charge"] for t in rows.tariff]
    return rows


def event_rows() -> pd.DataFrame:
    e = pd.concat([pd.read_csv(RES / f) for f in ("mpc_events.csv", "events_sur.csv", "events_rule.csv")])
    keys = ["weather", "first_day", "event_days", "notice_h"]
    ok = e[e.violation_hours == 0]
    # MPC and SUR: their smallest margin with no miss, per forecast run; the rule needs no margin
    fc = ok[ok.controller != "RB-E"].sort_values("margin_kw").groupby(keys + ["controller", "sigma", "seed"]).head(1)
    rule = ok[(ok.controller == "RB-E") & (ok.margin_kw == 0)]
    runs = e[e.controller == "MPC"][keys + ["sigma", "seed"]].drop_duplicates()
    cand = pd.concat([fc, runs.merge(rule.drop(columns=["sigma", "seed"]), on=keys)]).reset_index(drop=True)
    cheapest = cand.loc[cand.groupby(keys + ["sigma", "seed"]).extra_cost_aed.idxmin()]
    rows = runs.merge(cheapest[keys + ["sigma", "seed", "controller"]], how="left").fillna({"controller": "none"})
    rows["heat_wave"] = (rows.weather == "heat").astype(float)
    return rows.rename(columns={"controller": "label", "sigma": "forecast_error", "notice_h": "warning_h"})


def tikz(model, features: list[str]) -> str:
    """The fitted tree as a TikZ picture; a subtree whose leaves all give one label is drawn as that leaf."""

    tr, classes = model.tree_, model.classes_

    def label(i):
        return classes[tr.value[i][0].argmax()]

    def labels(i):
        return {label(i)} if tr.children_left[i] == -1 else labels(tr.children_left[i]) | labels(tr.children_right[i])

    nodes, edges, leaves = [], [], [0]

    def place(i, depth):
        if len(labels(i)) == 1:
            x = leaves[0]
            leaves[0] += 1
            share = tr.value[i][0].max() / tr.value[i][0].sum()
            name = LABELS.get(label(i), label(i))
            nodes.append((i, x, depth, f"\\textbf{{{name}}}\\\\{share:.0%}".replace("%", "\\,\\%"), "a"))
            return x
        f, thr = features[tr.feature[i]], tr.threshold[i]
        xs = [place(tr.children_left[i], depth + 1), place(tr.children_right[i], depth + 1)]
        binary = f.endswith(("charge", "rate", "wave"))
        text = NAMES[f] if binary else f"{NAMES[f]} $\\leq$ {thr:.0%}".replace("%", "\\,\\%") if f == "forecast_error" else f"{NAMES[f]} $\\leq$ {thr:.3g}"
        edges.extend([(i, tr.children_left[i], "no" if binary else "yes"), (i, tr.children_right[i], "yes" if binary else "no")])
        x = sum(xs) / 2
        nodes.append((i, x, depth, text, "q"))
        return x

    place(0, 0)
    out = ["\\begin{tikzpicture}[font=\\tiny, q/.style={draw, rounded corners=2pt, fill=gray!10, align=center, inner sep=1.5pt},"
           " a/.style={draw, rounded corners=2pt, align=center, inner sep=1.5pt, text width=13mm}]"]
    out += [f"\\node[{st}] (n{i}) at ({x * 15:.1f}mm, {-d * 10:.1f}mm) {{{t}}};" for i, x, d, t, st in nodes]
    kept = {i for i, *_ in nodes}
    out += [f"\\draw[gray] (n{a}) -- node[fill=white, inner sep=0.5pt] {{{t}}} (n{b});" for a, b, t in edges
            if a in kept and b in kept]
    return "\n".join(out + ["\\end{tikzpicture}", ""])


def fit(rows: pd.DataFrame, features: list[str], week: pd.Series, title: str, out: io.StringIO, name: str) -> None:
    x, y = rows[features].to_numpy(float), rows.label.to_numpy()
    fold = (pd.to_datetime(week).dt.day_of_year // 7 % 2).to_numpy()
    acc = []
    for f in (0, 1):
        m = DecisionTreeClassifier(max_depth=DEPTH, min_samples_leaf=LEAF, random_state=0).fit(x[fold != f], y[fold != f])
        acc.append((m.predict(x[fold == f]) == y[fold == f]).mean())
    model = DecisionTreeClassifier(max_depth=DEPTH, min_samples_leaf=LEAF, random_state=0).fit(x, y)
    print(f"\n== {title}: {len(rows)} rows, held-out accuracy {np.mean(acc):.2f}, "
          f"majority label {pd.Series(y).value_counts(normalize=True).iloc[0]:.2f}", file=out)
    print(pd.Series(y).value_counts(normalize=True).round(3).to_string(), file=out)
    print(export_text(model, feature_names=features, show_weights=False), file=out)
    (FIGURES / f"fig6b_{name}.tex").write_text(f"% Fitted by scripts/regime_tree.py: {title}, held-out accuracy {np.mean(acc):.2f}\n" + tikz(model, features))


def main() -> None:
    out = io.StringIO()
    t = tariff_rows()
    fit(t, ["price_ratio", "own_peak_charge", "grid_peak_charge", "high_demand_rate", "forecast_error", "window_h"],
        t.week_start, "tariffs (experiment C, both windows)", out, "tariffs")
    s = sensitivity_rows()
    fit(s, ["round_trip", "tank_rth", "window_h", "price_ratio", "grid_peak_charge"], s.week_start,
        "sensitivity (MPC 10 %, RB-TS, idle)", out, "sensitivity")
    e = event_rows()
    fit(e, ["heat_wave", "event_days", "warning_h", "forecast_error"], e.first_day, "events (cheapest with no miss)", out, "events")
    (RES / "regime_tree.txt").write_text(out.getvalue())
    print(out.getvalue())


if __name__ == "__main__":
    main()
