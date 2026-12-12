# Approach

A short summary of what was tried and what came of it. The full record, with every number and caveat, is in [log.md](log.md).

## 1. The problem in one paragraph

Each hidden molecule has 1–16 timsTOF MS/MS spectra. We return up to 25 SMILES, scored by MRR@25 on the InChIKey first block (stereo and tautomers don't count). Molecules fall into three classes: (1) in a public spectral library, (2) known structure but no public spectrum, (3) novel. Moving the answer from rank 2 to rank 1 is worth as much as finding it at rank 2 from nothing, so reranking the top of the list matters a lot.

## 2. Own pipeline (`src/`)

| Step | Module | Notes |
|---|---|---|
| Spectral library search | `libsearch.py` | 0.924 MRR when the answer has library spectra (class 1) |
| Candidate pools | `pools.py`, `build_candidates.py`, `vt.py` | PubChem tier, COCONUT, ChEBI, LOTUS, virtual NP derivatives |
| Formula filter | `formula.py` | formula annotation + fragment-explanation score |
| Spectrum → fingerprint | `train_fp.py`, `fp_score.py` | peak transformer predicting Morgan + MACCS bits |
| Spectral analogs | `analog.py` | structures of spectrally similar library compounds (MS2Query-style) |
| Reranker | `rerank.py` | LightGBM LambdaRank over ~60 features |

Validation sets that mimic the hidden classes are built in `build_v2.py` and scored in `eval_v2.py`.

**Outcome:** strong on library compounds, weak on the hidden test (public 0.17 → 0.27 across versions). Two lessons:
- Some PubChem "source" flags leaked the answer locally and hurt on the hidden test. Removing them raised public from 0.18 to 0.25.
- Popularity priors learned on library compounds don't transfer to obscure natural products.

## 3. Reproducing the public stack (`kaggle/repro/`)

The public notebooks layer many hand-tuned stages: candidate retrieval, neural spectrum scorers, the GLACIER/ICE spectrum simulators, isomer fusion and rank-1 swap rules. I reproduced 0.515, 0.520 and 0.531 on my account and diffed the notebooks cell by cell (`scripts/build/nbdiff.py`) to see which stage gives each gain. Each layer is worth about +0.002–0.005.

## 4. Leak-free evaluation

The public leaderboard has about 133 molecules, so one rank-2 → rank-1 change moves it by about ±0.004. Smaller improvements are invisible there. Two held-out beds were used instead:

- **e180 panel** (391 molecules, `src/analysis/e180_*.py`): molecules absent from every training library, run through a replica of the 0.531 notebook's final fusion stage. Rank 1 there comes from a weaker model than on the real test, so absolute numbers are not comparable to the leaderboard. Only paired differences between variants are used.
- **Natural-product panel** (240 held-out NPs, `src/analysis/np_frag_bed.py`, `scripts/eval/obscure_np_eval.py`): a second chemistry, used for training-free scorers.

Every comparison is a paired bootstrap over molecules with a 95% interval.

## 5. What went into the final submission

Built on the public 0.531 notebook (`kaggle/submissions/s531_ab30_k7_frag/`):

| Change | Evidence | Public LB |
|---|---|---|
| GLACIER fine-tuned on timsTOF spectra (`src/train/gl_ft.py`, last-step checkpoint) | e180 +0.004 [+0.0015, +0.0071] vs the first fine-tune | 0.531 |
| Second rank-1 swap rule (arm b): simulators and neural scorers all prefer rank 2, capped at 30 | e180: 0 wrong swaps up to 100 | 0.531 |
| Training-free fragmentation score as a 7th fusion member (λ 0.5) | e180 +0.007 [+0.004, +0.010]; NPs +0.008 [+0.001, +0.015]; random-peak control ≈ 0 | 0.531 |

All three tie on the public board, as expected for changes below its resolution. The second final pick is the unmodified 0.531 notebook as a hedge.

## 6. What didn't work

| Idea | Result |
|---|---|
| D2 learned reranker on top of the 0.530 notebook | public 0.491 (rank 1 locked), 0.385 (unlocked) |
| Copy of the public "apex 0.530" notebook | 0.508: runtime guards cut stages on the hidden run |
| LOTUS coverage rescue (insert missing candidates) | public 0.531, no change |
| Arm b swap rule *instead of* the existing arm a | 0.527: it dropped arm a's one good swap |
| GLACIER seed ensembles, longer fine-tune (40k steps) | e180 within ±0.001, no gain |
| Fragmentation-score variants (tolerance, penalty, weighting) | all within noise of the shipped setting |

## 7. Practical notes

- Third-party notebooks and downloaded files were only run inside a bubblewrap sandbox (`scripts/sandbox/run_public_nb.sh`).
- Kaggle runs were staged with a "prerun" (commit run on the 12 visible molecules, gated on log checks) before any submission (`scripts/kaggle/`).
