"""Markdown output of scripts/paper_numbers.py: LaTeX cells and headers to Markdown."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from paper_numbers import md_header, to_md  # noqa: E402

RES = {"set/seeds": "3", "set/winStart": "18:00", "set/winEnd": "22:00"}
MAC = {"cPF": "PF\\xspace", "MPC": "MPC\\xspace", "winText": "\\res{set/winStart}--\\res{set/winEnd}\\xspace",
       "tGridL": "\\textsf{GridPeak}\\textsubscript{low}\\xspace"}


def test_to_md_expands_macros_numbers_and_symbols():
    assert to_md("\\cPF{} at 10\\,\\% over \\winText{}", RES, MAC) == "PF at 10\u2009% over 18:00\u201322:00"
    assert to_md("$-$0.03", RES, MAC) == "\u22120.03"
    assert to_md("\\tToUr{1.3} and \\tGridL", RES, MAC) == "ToU<sub>1.3</sub> and GridPeak<sub>low</sub>"
    assert to_md("mean of \\res{set/seeds} seeds", RES, MAC) == "mean of 3 seeds"


def test_md_header_flattens_multicolumn_and_multirow():
    head = ("\\multirow{2}{*}{Tariff} & \\multicolumn{2}{c}{\\MPC, error (\\%)} \\\\\n & 0 & 5")
    assert md_header(head, RES, MAC) == ["Tariff", "MPC, error (%) 0", "MPC, error (%) 5"]
    assert md_header("Case & \\cPF", RES, MAC) == ["Case", "PF"]
