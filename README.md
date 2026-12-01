# enveda-casmi26

Work for the Kaggle competition [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
Predict ranked SMILES (up to 25) per molecule from LC-MS/MS spectra. Scored by MRR@25 on tautomer-canonical InChIKey14. Final deadline is **2026-12-14**.

- [docs/problem_statement.md](docs/problem_statement.md): task, metric, data, rules, and the state of the board
- [docs/plan.md](docs/plan.md): the 13-day plan
- [docs/log.md](docs/log.md): experiment and submission log

## Layout
```
data/raw/        competition files (git-ignored)
data/interim/    cached artefacts: train_meta.parquet, structures.parquet, *_spec.npz
src/metric.py    verbatim official metric
src/chem.py      adduct shifts, neutral mass, canonical IK14
src/prep_*.py    build cached artefacts
src/libsearch.py baseline A: spectral library search + V1 validation
refs/            pulled public notebooks, for reading only (git-ignored)
```

## Setup
```bash
python3 -m venv --system-site-packages .venv   # reuses base torch/pandas/lightgbm
.venv/bin/pip install rdkit==2026.3.3          # must match the metric pin
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw
.venv/bin/python -m src.prep_spectra --src data/raw/train.parquet --out data/interim/train_spec.npz
.venv/bin/python -m src.prep_structures
.venv/bin/python -m src.libsearch
```
Note: IPv6 is broken on this machine, so pip can stall on PyPI. If it does, download the wheel with `curl -4` and install it with `pip install --no-index`.
