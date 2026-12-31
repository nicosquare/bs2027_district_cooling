# District-cooling thermal storage (BS2027)

Code for a Building Simulation 2027 submission on the control of district-cooling thermal storage under different
price signals. `src/dclib/` holds the plant model, the controllers (rule-based, MPC, scenario MPC, tree surrogate)
and the weather inputs; `src/bs2027_district_cooling/` the study inputs; `scripts/` the runs and the scoring;
`configs/` every plant and scenario value with its source; `docs/supplement.md` the supplementary tables.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-groups
uv run pytest
```

Weather (PVGIS TMY) is downloaded and cached under `data/` on first use; result files are written to `results/`.
