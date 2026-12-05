# District-cooling thermal storage (BS2027)

Study of predictive operation of district-cooling thermal storage for Building Simulation 2027. Built on [Open Energy Lab](https://github.com/nicosquare/open-energy-lab) (OEL), pinned as the `oel`
submodule. Reusable models, controllers and metrics belong in OEL; this repo holds the study: configs, runs,
notebooks and figures.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/nicosquare/bs2027_district_cooling.git
cd bs2027_district_cooling
git submodule update --init oel        # not recursive: OEL's own submodules are not needed
uv sync --all-groups
uv run pytest
```

To use a newer OEL, update the submodule (`git -C oel pull origin main`) and commit the new pointer.
