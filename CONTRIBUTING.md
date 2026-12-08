# Contributing to ssiv

## Development setup

```bash
git clone https://github.com/iskakovs/ssiv
cd ssiv
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

To also run the validations against ShiftShareSE and the Goldsmith-Pinkham, Sorkin and
Swift replication files (needs R), and the cross-checks against linearmodels:

```bash
bash scripts/fetch_adh.sh adh_data
bash scripts/fetch_gpss.sh gpss_data
pip install linearmodels matplotlib
SSIV_ADH_DIR=adh_data SSIV_GPSS_DIR=gpss_data pytest
```

## Ground rules

* **Implement from the papers.** Cite the equation or section you implement in the
  docstring. Do not translate code from GPL-licensed packages; use them only as a black
  box to compare results.
* **Every estimator has a test**: an exact identity, a closed form computed by hand, or a
  published result.
* Keep the dependencies to `numpy` and `pandas` (`matplotlib` is optional, for plots).
* Document new features in `docs/` (a recipe if it helps a typical design). Every Python
  block in `docs/` and the README is run by the tests. Preview the site with
  `pip install -e ".[docs]"` and `mkdocs serve`.

## Pull requests

1. Open an issue describing the change.
2. Add tests and documentation.
3. Make sure `pytest` and `ruff` pass.
4. Add a line to `CHANGELOG.md`.
