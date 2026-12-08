"""Run notebooks/dubai_inputs.ipynb headlessly when the local TMY cache exists."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "dubai_inputs.ipynb"


def test_inputs_notebook_is_committed_without_outputs_and_runs() -> None:
    nbformat = pytest.importorskip("nbformat")
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    assert all(not c.get("outputs") and c.get("execution_count") is None
               for c in notebook.cells if c.cell_type == "code")
    if not (ROOT / "data" / "dubai_tmy.json").exists():
        pytest.skip("data/dubai_tmy.json is not cached on this machine")
    nbclient = pytest.importorskip("nbclient")
    notebook.cells.append(nbformat.v4.new_code_cell(
        "assert abs(check['gap_kwh_per_rth'] - (check['plant_kw_per_rt'] - 0.81)) < 1e-12\n"
        "assert abs(load_factor(load) - 0.43) < 1e-6 and check['unmet_rth'] == 0.0"
    ))
    nbclient.NotebookClient(
        notebook, timeout=600, kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
    ).execute()
