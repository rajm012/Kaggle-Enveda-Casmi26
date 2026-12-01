# Plan: 13 days (2026-12-01 → 2026-12-14)

**Goal:** get above the public 0.515 ceiling and toward the gold line (about 0.53). The public stack is a pile of hand-tuned rules, so our edge should come from **(a) a real local validation set** and **(b) a learned reranker** that fuses all the signals, instead of more knob-tuning against the public LB.

Budget: 5 subs/day × 13 days ≈ 65 submissions. Local GPU is an RTX 4050 (6 GB) and RAM is 15 GB, so heavy inference runs on Kaggle T4s.

## Phase 0: get on the board (day 1)
- [ ] Fork the best public notebook (`dennis6886/casmi26-parent-spectrum-reranking` V5 = 0.515, or `kozykappa/...-0-514`) and submit it unchanged. This gives a reference score on our account.
- [x] Pull the top public notebooks into `refs/` for study. Don't run them locally.

## Phase 1: foundations (days 1–2)
- [x] Problem doc, repo, data, cached metadata (`data/interim/train_meta.parquet`).
- [x] `src/metric.py`: exact replica of the scoring (RDKit 2026.03.3 tautomer canonicalisation → InChIKey14 → MRR@25).
- [ ] **Local validation sets** built to look like the three novelty classes:
  - [x] **V1 (class 1):** `enveda-np-examples` molecules (250, timsTOF, same pipeline as test). Query = their timsTOF spectra. Library = all other train spectra.
  - **V2 (class 2):** the same molecules, with *every* spectrum of the structure removed from the library. The answer must come from a structure database.
  - **V3 (class 3):** V2 plus the structure also removed from the candidate DB. Only analog or de novo generation can hit it.
  - Report MRR@25 per class plus a blended score (try several class mixes, since the true mix is hidden).
- [x] Baseline A: spectral library search. **V1 = 0.924**, so class 1 is nearly solved and the fight is class 2/3 (see log.md).
- [ ] Get candidate structure DBs (public Kaggle datasets: PubChem/COCONUT/LOTUS pools used by the public stack) so V2/V3 can be built.

## Phase 2: understand and decompose the public stack (days 2–4)
- [ ] Run the 0.515 notebook on Kaggle with its intermediate tables dumped: candidate lists plus every per-candidate signal (neural scorer scores, library sim, priors, ICEBERG/GLACIER sims, VT tier flags).
- [ ] Reproduce the same candidate generation for our validation molecules, so the stack's signals can be computed offline. This is the training data for Phase 3.
- [ ] Ablate on our validation set to see which layers actually help. The LB is only about 400 molecules, so ±0.003 is noise.

## Phase 3: learned reranker (days 4–9), the main bet
- [ ] Build candidate × feature tables: retrieval rank and score, each neural scorer, spectral similarity to the library (max/mean over the molecule's spectra), forward-model (ICEBERG/GLACIER) similarity, formula consistency with fragments, adduct prior, NP-likeness, PubChem popularity, VT-tier flags, parent-spectrum evidence, in-test network neighbours.
- [ ] Train **LightGBM LambdaRank** (grouped by molecule, optimising MRR/NDCG) on validation-style queries. Use a larger pseudo-validation pool: held-out timsTOF NP-like molecules from `enveda-180`, `gnps`, and others, with group-kfold by scaffold.
- [ ] Replace the hand-tuned final cascade with the ranker, and keep the public order as a feature.

## Phase 4: extra signals if time allows (days 6–11)
- [ ] Our own spectrum ↔ fingerprint contrastive scorer, fine-tuned on timsTOF data (enveda-180 + np-examples).
- [ ] Better formula inference from MS2 (fragment subformula consistency), used to prune candidates.
- [ ] Ensemble of rankers and seed bagging.

## Phase 5: finalise (days 12–13)
- [ ] Choose 2 final submissions: (1) best validated ranker, (2) a safer blend close to the public stack. Weigh the private LB risk (different spectra).
- [ ] Make sure the notebook runtime stays well under 9 h and everything works with internet off.

## Risks
- **Public LB overfitting:** 400 molecules, and many public "gains" are ±0.002. Trust local validation where it agrees.
- **Validation leakage:** np-examples compounds also appear in other libraries. Handle this with the V1/V2/V3 split.
- **Compute:** the 47.7M VT tier and the forward models are heavy. Reuse the public datasets on Kaggle rather than rebuilding them locally.
