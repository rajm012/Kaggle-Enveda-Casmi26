# enveda-casmi26

My work for the Kaggle competition [Enveda CASMI 2026: Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (Sep–Dec 2026).

**Task:** given the LC-MS/MS spectra of an unknown small molecule (mostly natural products), return up to 25 candidate structures (SMILES), best first. Scored by MRR@25 on the first InChIKey block.

**Result:** public leaderboard **0.531** (top of the board was 0.578). The final submission builds on the strongest public notebook (0.531) and adds three changes of my own. Each was checked on held-out molecules no model was trained on, because the public leaderboard (about 133 molecules) can't resolve changes this small.

## What I did

1. **Own pipeline from scratch** (`src/`): spectral library search, candidate retrieval from PubChem / COCONUT / LOTUS pools, a spectrum-to-fingerprint model, spectral-analog features, and a LightGBM LambdaRank reranker. It solves library compounds (0.92 MRR locally), but on the hidden test it reached only 0.27. The hidden molecules are mostly not in any spectral library.
2. **Reproduced the public stack** (`kaggle/repro/`): 0.515 → 0.520 → 0.531, and found where each layer's gain comes from.
3. **Leak-free validation** (`src/analysis/`, `scripts/eval/`): an "e180" panel of 391 molecules plus a 240-molecule natural-product panel, scored with paired bootstrap confidence intervals.
4. **Additions to the 0.531 notebook** (`kaggle/submissions/s531_ab30_k7_frag/`):
   - **Fine-tuned GLACIER** spectrum simulator on timsTOF training spectra, with an isomer-contrastive loss (`src/train/gl_ft.py`).
   - **Extra rank-1 swap rule:** move rank 2 to rank 1 when the GLACIER and ICE simulators and the neural scorers all prefer it. No wrong swaps on the e180 panel.
   - **Training-free fragmentation score:** MetFrag-style bond cutting matched against the observed peaks (`kaggle/patches/frag_patch/`). +0.007 on e180 and +0.008 on natural products. A random-peak control gives about 0, so the gain comes from the spectra.

What didn't work is written up too: see [docs/approach.md](docs/approach.md).

## Repository layout

```
src/                 own pipeline: data prep, retrieval, models, reranker, metric
src/train/           GLACIER fine-tuning
src/analysis/        leak-free evaluations (e180 panel, natural-product panel, ablations)
scripts/build/       build Kaggle notebook variants from a base notebook
scripts/eval/        evaluation drivers (run locally or in the sandbox)
scripts/sandbox/     bubblewrap sandbox for running third-party notebooks locally
scripts/kaggle/      push / prerun / submit / watch helpers for Kaggle kernels
scripts/data/        download competition inputs and public datasets
kaggle/              Kaggle kernels and dataset metadata (see kaggle/README.md)
docs/                problem statement, approach summary, plan, full experiment log
```

## Docs

- [docs/problem_statement.md](docs/problem_statement.md): task, metric, data and rules
- [docs/approach.md](docs/approach.md): what was tried, what worked, with numbers
- [docs/log.md](docs/log.md): day-by-day experiment and submission log
- [kaggle/README.md](kaggle/README.md) and [scripts/README.md](scripts/README.md): folder guides

## Setup

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install rdkit==2026.3.3            # must match the metric's pinned version
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw
.venv/bin/python -m src.prep_spectra --src data/raw/train.parquet --out data/interim/train_spec.npz
.venv/bin/python -m src.prep_structures
.venv/bin/python -m src.libsearch                 # baseline: spectral library search
```

Data, downloads and model checkpoints are not committed (`data/`, `*.pt`). Kaggle notebooks run on Kaggle; the helper scripts expect the `kaggle` CLI (or `KAGGLE_BIN`) to be configured.

## Credits

The final submission is built on public Kaggle notebooks and datasets, credited in [kaggle/README.md](kaggle/README.md). GLACIER and ICE are third-party spectrum simulators used through public Kaggle datasets.
