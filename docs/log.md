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

## 2026-12-02: V2 ("known structure, no reference spectrum") baselines
Sets (`src/build_v2.py`, `src/build_candidates.py` → `data/val/`):
- **v2np**: 250 enveda-np-examples molecules (787 timsTOF spectra). All 57,273 spectra of their identity groups are removed from the library.
- **v2f0**: 1,473 fold_identity == 0 molecules (1,173 from non-Enveda libraries + 300 from enveda-180; 4,932 spectra). Library = folds 1–4.
- Candidates = PubChem tier (105.9M) ∪ COCONUT/LOTUS/PubChemLite/ChEBI ∪ train structures within ±10 ppm, deduped by plain IK14.
  v2np has 1.63M candidates (median 5.5k per molecule), answer coverage 1.000 (0.980 in PubChem). v2f0 has 11.75M (median 7.6k), coverage 0.997 (0.902 in PubChem).

| ranker (no spectra used) | v2np MRR@25 | v2f0 MRR@25 |
|---|---|---|
| random | 0.007 | 0.003 |
| pop = ln(1+substances) + ln(1+PubMed) | 0.777 (exact metric) | 0.121 |
| pop_np = pop + NP membership + 0.3·synonyms + 0.2·log LOTUS refs | **0.809** (exact) | **0.134** |

v2f0 broken down with pop_np: NP answers (n=300) **0.436**, non-NP 0.057, low-doc answers (pop < 3, n=899) **0.010**, high-doc 0.330.

**Takeaways**
- v2np is an optimistic proxy: its compounds are deliberately common (median answer pop 12.9), and the popularity prior alone puts the answer first 69% of the time.
- Hidden class-2 molecules have **no public spectra**, so they're likely less documented. Popularity collapses there (0.01 on low-doc), so a spectrum-based structure scorer is what must carry the low-doc molecules. The final ranker should blend it with pop_np and learn how much to trust each.
- Candidate prefilter idea: the answer's median documentation rank is very high, but pruning by pop would kill low-doc answers. Prune by formula consistency instead.

## 2026-12-02: reference submission scored
- `oppenheimer6th/casmi26-repro-0515-v5` scored **0.515** public, matching the source notebook. Its commit-run log shows the ICEBERG/GLACIER wheel install failing (Kaggle image is now Python 3.13, wheels are cp312), so that rerank stage is a no-op and isn't needed to reach 0.515.

## 2026-12-02: OOM incident
- At 06:33 the v2f0 formula job (whole 11.75M-row candidate table plus a 10M-entry SMILES→formula dict, 8.7 GB RSS) and fp training together exhausted the 15 GB RAM. systemd then killed the entire Claude app scope, which took down training, the formula job and the submit watcher.
- Fixes:
  - `src/formula.py` streams per molecule; workers never load the spectrum store. Parent peak is about 1.1 GB.
  - Long jobs run sequentially in a capped user service (`systemd-run --user -p MemoryMax=10G`, `scripts/chain_fp_formula.sh`) outside the app scope.

## 2026-12-02: fp_v1 spectrum→fingerprint model (`src/train_fp.py`, `runs/fp_v1/`)
- Peak transformer, 8.0M params, 6 epochs (18,750 steps × 512), 75 min on the local GPU.
- Trained on fold_identity ≠ 0 minus the v2np groups (1.60M spectra); validated on 20k fold-0 spectra.
- Val Tanimoto@0.5 by epoch: 0.451 → 0.484 → 0.501 → 0.510 → 0.515 → **0.516** (BCE 0.0415). It's plateauing, so more epochs alone won't help much.
- Not yet used for ranking.

## 2026-12-02: formula scoring (`src/formula.py` → `data/val/{name}_formula.parquet`)
- Candidate formula is RDKit CalcMolFormula. For each distinct formula in a molecule's window, `f_frag` is computed per spectrum and averaged:
  - Gaussian(2 mDa)-weighted fraction of raw fragment intensity explainable by a sub-formula of the precursor ion, with fragment H bounded by RDBE ≥ −1 and by the ion's H+1,
  - minus the same explanation rate on decoy peaks (peaks of 6 random other spectra).
- `f_score = f_frag − 0.03·|precursor ppm|`.
- The decoy correction is essential. Raw explained fraction is about 0.99 for every formula, because big CHNO formulas explain almost anything at 5 mDa.
- Grid (v2np): raw explained fraction 0.088 top-1 → decoy-corrected 0.28 → + ppm 0.36 → + raw-intensity weights 0.42.

| | v2np | v2f0 |
|---|---|---|
| formulas per molecule (median / p90) | 29 / 109 | 30 / 93 |
| answer formula rank 1 / ≤3 / ≤5 / ≤10 / ≤20 | .444 / .760 / .876 / .948 / .980 | .474 / .687 / .792 / .897 / .964 |
| pop_np MRR | 0.805 (exact 0.809) | 0.134 (exact 0.135) |
| hard filter top-10 formulas (keeps 55% of cands) | 0.772 (cov .948) | 0.144 (cov .897) |
| hard filter gap ≤ 0.3 (keeps 63–68%) | 0.812 (cov .988) | 0.149 (cov .944) |
| **soft: pop_np + 16·f_score** (`pop_np_f`) | **0.821** (exact **0.825**) | **0.164** (exact **0.167**) |

**Takeaways**
- Formula score is a useful, cheap signal: +0.016 on v2np and +0.03 on v2f0 (+23% relative).
- Use it as a soft feature, not a hard filter. Even the best hard filter drops 1–6% of answers and gains less than the soft blend.
- For shrinking candidate sets before expensive scorers (fingerprint / forward models), `gap ≤ 0.3` keeps ~65% of candidates at 94–99% coverage, and top-20 formulas keeps ~72% at 96–98%.
- Next: score candidates with fp_v1 (predicted vs candidate fingerprint), then a LightGBM LambdaRank over pop features + f_score + fp similarity.
