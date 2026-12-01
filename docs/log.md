# Experiment log

## 2026-12-01: setup and baseline A
- Data: train has 2,539,608 spectra and 275,810 IK14. The visible test (1,213 spectra, 400 molecules) is drawn from train, so it's a format placeholder only.
- Compact spectra store (`src/prep_spectra.py`): peaks ≤ precursor + 2 Da, ≥ 0.5% of base peak, top 64, sqrt and L2 normalised. 408 MB for all of train, built in about 2 minutes.
- **V1 validation** = enveda-np-examples (250 NPs, 1,184 timsTOF spectra, test-matched pipeline). Library = the rest of train. Oracle coverage is 100%: every V1 compound is also in another library.

| run | V1 MRR@25 |
|---|---|
| Baseline A: cosine library search (tol 0.01 Da, 10 ppm mass window, same polarity, mean over the molecule's spectra of the best match) | **0.9244** |
| Same, with the enveda-180 library only | 0.0000 (no chemistry overlap) |

**Takeaway:** class 1 is close to solved by library search. Public LB scores of 0.51–0.57 mean the hidden set is dominated by **class 2/3**, where the answer has no reference spectrum. The leverage is in (a) the candidate structure DB (PubChem/COCONUT/LOTUS, plus virtual derivatives for class 3) and (b) a spectrum → structure scorer that ranks candidates without reference spectra.
Next validation needed: **V2** (remove all of the structure's spectra and retrieve it from a structure DB with a learned scorer).

## 2026-12-02: reference submission
- Pulled **dennis6886/casmi26-parent-spectrum-reranking V5** (public 0.515; latest V7 = 0.497) into `kaggle/repro_0515/`, as the private kernel `oppenheimer6th/casmi26-repro-0515-v5` (T4, internet off, same 17 dataset inputs plus 1 kernel input). Metadata comes from the current version, so if an input dataset has been updated since V5 the score can drift.
- The push was blocked because both GPU batch slots are used by the Santa shards. `scripts/push_and_submit.sh` retries every 5 minutes, then waits for the run and submits. Log: `kaggle/repro_0515/push_submit.log`.

## 2026-12-02: external candidate pools (`scripts/download_external.py` → `data/external/`)
| pool | structures | in train | V1 (250 NPs) coverage |
|---|---|---|---|
| COCONUT 2.0 (prvsiyan) | 436,389 | **0%** (train removed) | 0% |
| LOTUS (qwertykeypadapple) | 149,983 | 7.8% | 81.6% |
| PubChemLite (xjoannax88) | 347,250 | 2.7% | 0% |
| ChEBI + LIPID MAPS (prvsiyan) | 62,744 | 0% (train removed) | 0% |
| merged small pools (`data/interim/pool_small.parquet`) | 849,951 | | 81.6% |
| PubChem tier (popularity-prior dataset, ~106M) | pending | | |
| Virtual NP tier vt0 (47.7M one-step derivatives) + vtlp priors | downloaded | | |

- All pool keys are **plain** InChIKey14. The metric's tautomer-canonical key differs for about 6–11% of structures, so canonicalise before deduping and matching.
- COCONUT and ChEBI are built as pure class-2 pools (train structures removed). For **V2** the candidate set = pools ∪ train structures, with the query structure's spectra removed from the library.
- `dmitriigluzdov/casmi26-identity-disjoint-validation-folds` gives ready 5-fold `fold_identity` / `fold_scaffold` per train row (scorer-key aware). Use these for V2/V3 and for training our own scorer/reranker. Public pretrained checkpoints have seen all folds, so they leak on these.
- Security: never unpickle `*.pkl` or run `*.py` from `data/external/` (untrusted).
