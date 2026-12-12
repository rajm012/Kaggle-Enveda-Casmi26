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
- Pulled **dennis6886/casmi26-parent-spectrum-reranking V5** (public 0.515; latest V7 = 0.497) into `kaggle/repro/repro_0515/`, as the private kernel `oppenheimer6th/casmi26-repro-0515-v5` (T4, internet off, same 17 dataset inputs plus 1 kernel input). Metadata comes from the current version, so if an input dataset has been updated since V5 the score can drift.
- The push was blocked because both GPU batch slots are used by the Santa shards. `scripts/kaggle/push_and_submit.sh` retries every 5 minutes, then waits for the run and submits. Log: `kaggle/repro/repro_0515/push_submit.log`.

## 2026-12-02: external candidate pools (`scripts/data/download_external.py` → `data/external/`)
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
  - Long jobs run sequentially in a capped user service (`systemd-run --user -p MemoryMax=10G`, `scripts/kaggle/chain_fp_formula.sh`) outside the app scope.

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

## 2026-12-02: fp_v1 candidate scoring (`src/fp_score.py` → `{name}_fpscore.parquet`)
- Score per candidate = Bernoulli log-likelihood of its RDKit fingerprint under the model's predicted bit probabilities, averaged over the molecule's spectra (`fp_ll`); cosine and soft Tanimoto are also kept.
- Results:
  - **v2np:** `fp_ll` alone MRR 0.157 (answer median rank 80 of ~5.5k). `pop_np_f + 0.5·z(fp_ll)` gives 0.836 (from 0.821).
  - **v2f0:** `fp_ll` alone **0.197**, better than any popularity prior (pop_np_f 0.164). Answer median rank 29 of ~7.6k. `pop_np_f + 2·z(fp_ll)` gives 0.245.

## 2026-12-02: library-match features + class-1 twins (`src/libfeat.py`)
- Per candidate: best cosine of the query spectra against that candidate's train spectra (`lib_cos`, `lib_max`), plus `lib_n` (number of library spectra).
- Class-1 twins share each V2 set's candidates but put the answer's spectra back in the library:
  - **v1np:** library = everything outside enveda-np-examples. All answers are in the library; `lib_cos` alone gives 0.912 (V1 0.924).
  - **v1f0:** library = all train except the query spectra; 67% of answers are in the library.
- In V2 no answer is in the library. 21% of pop_np's top-1 picks on v2np are library compounds whose spectra don't match. "In library but not matching ⇒ not the answer" is a real test-time signal for class-2 and class-3 molecules.

## 2026-12-02: LambdaRank reranker (`src/rerank.py`, runs/rerank_*)
- **Retrieval:** per molecule, the union of the top 300 by pop_np_f, the top 300 by fp_ll, and the top 50 library matches. Coverage: v2np 0.996, **v2f0 0.910** (pop alone 0.621, fp alone 0.778).
- **Features (61):** PubChem priors and depositor bits (spectral-library bit dropped), NP flags, formula (f_*), fingerprint scores (fp_*), library match (lib_*), and within-molecule ranks, z-scores and gaps to the best.
- **Leakage guards:** no `in_train` / `n_spec`, and no src_mask bit 1. Class-1/class-2 twins always share a CV fold.
- **Model:** LightGBM lambdarank, 400 rounds, lr 0.05, 31 leaves.

| training → evaluation | v2f0 | v1f0 | v2np | v1np |
|---|---|---|---|---|
| best simple ranker (no model) | 0.245 (pop_np_f+2z fp) | 0.543 (lib) | 0.836 | 0.912 (lib) |
| v2np only, no lib feats (5-fold) | | | 0.864 | |
| v2np only, with lib feats (5-fold) | | | 0.949 | |
| v2f0+v1f0 (5-fold CV) | 0.490 | 0.760 | | |
| v2f0+v1f0 → np sets (held out) | | | 0.923 | 0.887 |
| …without lib features | 0.431 | 0.440 | 0.651 | 0.651 |
| …without formula features | 0.471 | 0.755 | 0.914 | 0.899 |
| …without fp features (rr_fp_* kept by mistake) | 0.467 | 0.757 | 0.928 | 0.886 |
| **all four sets jointly (5-fold CV)** → `runs/rerank_all4` | **0.484** | **0.760** | **0.952** | **0.926** |
| …all four, without any fp feature (clean) | 0.370 | 0.734 | 0.941 | 0.923 |

- The spectrum model is what carries obscure molecules: fp features are worth +0.11 on v2f0 but only +0.01 on v2np.
- Fold-0-only training transfers poorly to the NP sets without library features (0.651), because fold 0 is mostly obscure compounds and the model underweights popularity. Training on all four sets jointly is necessary.
- A hard class-1 gate (`lgb + 100·lib_cos·[lib_cos ≥ τ]`) is worse for every τ (mean 0.780 → 0.677–0.770), since the model already uses library evidence better than a fixed rule.
- Top gain features (all4): lib_max, rr_fp_cos, pc_lsynonyms, pc_lsid, r_popf, r_lib, fp_rank.
- **Caveat:** V2 answers are spectral-library compounds, so they're better documented than hidden class-2 answers (Enveda NPs with no public spectra). The prior features may transfer worse than these numbers suggest.

## 2026-12-02: Kaggle packaging (`kaggle/submissions/ours_v1`, dataset `casmi26-ours-assets`)
- CPU-only notebook, which avoids the 2-GPU-session limit. RDKit 2026.03.3 comes from the `metric/rdkit-2026-3-3-wheel` dataset; the PubChem tier from `dmitriigluzdov/casmi26-pubchem-popularity-prior`.
- It runs `src.predict` end to end and falls back to a valid placeholder file on any error.
- **Kaggle v1 commit run:** 1213 public test spectra / 400 molecules, 3176 s on 4 CPUs (fp scoring of 4.6M candidates is 2350 s of that). 400 lists of 25, no fallback. Not submitted yet.

## 2026-12-02: deeper retrieval, virtual tier, spectral analogs
- **Virtual NP tier** (`src/vt.py`, ishankarnick vt0: 47.7M one-step derivatives of NP parents): the v2np answer is in the ±10 ppm VT window for only **0.8%** of molecules. Parked: no measurable value for class-2 answers, which are all PubChem compounds.
- **Retrieval depth 1000** (`rerank build --rtop 1000 --suffix _r1000`), adding the combined ranker pop_np_f + 2·z(fp_ll): v2f0 answer coverage 0.910 → **0.969**. Rows per set ~6× (v2f0 2.27M). CV training subsamples non-answer rows outside the top 300 (10%) and uses float32 to fit in 9 GB.
- **Spectral analog features** (`src/analog.py`, MS2Query-style). Library = allowed train spectra as a sparse matrix over 0.01 Da fragment and neutral-loss bins (top 32 peaks). Each query spectrum takes its top 30 same-polarity hits, and each molecule keeps 20 neighbour structures weighted by similarity. Per candidate, Morgan Tanimoto to the neighbours gives an_max (max w·tani), an_top, an_wmean and an_w1. ~7–17 min per set.

| all four sets jointly, 5-fold CV | v2f0 | v1f0 | v2np | v1np |
|---|---|---|---|---|
| all4 (depth 300) | 0.484 | 0.760 | 0.952 | 0.926 |
| **all4, depth 1000 + analog** → `runs/rerank_all4_r1000_analog` | **0.568** | **0.796** | 0.951 | **0.935** |

- an_max becomes the top gain feature (0.31), ahead of r_comb (0.22). "What do the structures of spectrally similar library compounds look like" is the strongest single signal for obscure molecules, and it works without the answer being in any library.
- **Analog v2** (`--v2`: MACCS Tanimoto, top-3 mean, kNN consensus-fingerprint cosine/log-lik → `_analog2`): CV v2f0 0.580, v1f0 0.798, v2np 0.955, v1np 0.933 (`runs/rerank_all4_r1000_analog2`). Small gain; an_k3 is the 4th-ranked feature.

## 2026-12-02: first leaderboard results, and a validation leak that broke them
| submission | public LB |
|---|---|
| reference repro (dennis6886 parent-spectrum reranking) | 0.515 |
| ours v1 (all4 reranker) | **0.171** |
| ours v2 (+ analog, depth 1000) | **0.181** |

- **The visible test.parquet is a format example drawn from the training spectra.** The rerun scores hidden Enveda timsTOF spectra, so local test lists say nothing about LB behaviour.
- **Leak found: `src_coconut`.** The COCONUT candidate dataset (prvsiyan) excludes training structures: only 21k of its 850k entries are train structures. Every validation answer is a train structure, so in validation `src_coconut=1` ⇒ never the answer. The model learned this (flipping the flag costs 4.3 score units, 2.2 SD). On test, COCONUT-pool candidates fill 0 of 10,000 top-25 slots, although 93% of molecules have one in the retrieved set and 97% of them are PubChem compounds with above-average documentation. The hidden answers are Enveda natural products, and the public 0.46–0.51 pipelines search train structures + COCONUT *first*. Our model systematically buried that pool.
- **Lesson:** any feature that encodes how the candidate pools were assembled relative to the training structures leaks in validation, because validation answers are training structures by construction. Fix: drop all `src_*` flags. NP membership stays available through `npb_*` (PubChem-side bits, independent of train membership).
- **Retrains without the leak** (both with analog v2, depth 1000):

| 5-fold CV | v2f0 | v1f0 | v2np | v1np | v2f0 NP-obscure (36) |
|---|---|---|---|---|---|
| with src_* (leaky) | 0.579 | 0.798 | 0.955 | 0.932 | 0.745 |
| **A: no src_*** → `runs/rerank_all4_r1000_an2_nosrc` | 0.521 | 0.759 | 0.910 | 0.913 | 0.283 |
| **B: no src_*, no PubChem documentation** (pc_*, dep_*, pop*, r_comb, in_pubchem) → `..._nodoc` | 0.378 | 0.725 | 0.568 | 0.889 | |

- The leak inflated validation heavily on obscure NPs, because COCONUT-pool decoys are exactly their confusers. A and B go to the LB as probes: kernels `casmi26-ours-v1` (v3 = A) and `casmi26-ours-probe` (B). Assets v4 holds both models.
- `src/subsets.py`: MRR of saved OOF scores on NP / obscure / NP-obscure answer subsets.

## 2026-12-02: pivot to the public pipeline; panel replay of analog reranking
- Decision: stop developing our standalone pipeline (LB 0.18) and improve on the public ~0.515 lineage instead.
- `src/panel_replay.py` replays a rerank of the public pipeline's main list on the NP panel benchmark (dmitriigluzdov, 250 enveda-np-examples molecules, three scenarios). It recovers SMILES for pool candidates (>92%) and scores baseline and rerank on the same restricted lists.
- **Our analog score adds nothing on top of the public list, and hurts at higher weight.** Best blends: 0.956 → 0.953 (reference elsewhere), 0.973 → 0.965 (no reference), 0.361 → 0.361 (structure removed from pool). The public ranker already uses analogue evidence, including candidates generated from spectral analogues.
- Public notebooks now at 0.517 (dennis6886 parent-spectrum reranking, newer version; josepedrosolano v66ag), and 0.516 (jcag, exp375 h1n1).

## 2026-12-02: probe LB results; local replay memory limit
| submission | public LB |
|---|---|
| ours v2 (leaky src_*) | 0.181 |
| **probe A: no src_*** | **0.247** |
| **probe B: no src_*, no PubChem documentation** | **0.268** |

- The leak fix is worth +0.066 on the hidden set. Dropping documentation features adds +0.021 more, the opposite of CV (B is far worse in CV), because validation answers are well-documented training structures while hidden answers are obscure Enveda NPs. CV is not a usable guide for anything correlated with "is a training-like structure". The best of ours is still 0.25 below the public lineage, so the pivot stands.
- Local replay of the 0.517 notebook: Engine 2 (prvsiyan two-ranker + COCONUT/ChEBI/PubChemLite pool over the full train library) runs out of *system* memory on this 15 GB machine at ~8.2 GB of its own (desktop apps hold ~6 GB, 4 GB swap already in use). Kaggle has ~30 GB. Two launcher fixes: the sandbox's `--die-with-parent` killed runs whose launching shell exited (run the scope as a blocking background job), and `PYTHON_CPU_COUNT=4` (Kaggle parity; the engine sizes its fork pools by `os.cpu_count()`). `snapshot_stages.sh` now follows the systemd scope and logs cgroup memory to `mem.log`.

## 2026-12-03: what separates 0.515 / 0.517 / 0.520, and where the hidden-set points are
**Lineage diff (cell level).** 0.515 = exp355 + ICE/GL. 0.517 (V66AG) adds an analog channel (biotransformation analogs of mass-shifted spectral neighbours, LightGBM-ranked, slots 2/4/6) and VT x analog agreement; dennis6886's reproduction adds `vt_tail_restore` (t=4). 0.520 (kozykappa) = V66AG + a formula-consensus/documentation overlay of the top 25 (`evidence_order`, mode `formula_consensus`, scale 1.35, rank 1 kept unless the challenger is from ranks 2-4) + guarded ICE+GL isomer fusion v2 (simulators inside the attributed-v4g assets). Each step is +0.002-0.003.
**The public board cannot resolve these steps.** alexchilton's 210-submission log puts 4 molecules moving rank 2 -> 1 at +0.015, i.e. ~133 public molecules (private ~267). Per-molecule reciprocal ranks are mostly 0 or 1, so the public MRR has SE ~0.04. 0.515 -> 0.520 is ~1.3 molecules; of 78 one-knob arms only 5 gained > +0.002 and 42 lost. The private board will reshuffle the 0.51x crowd; only new signals with a mechanism (forward models, extlib overlays, virtual tier, analog channel) moved it.
**Error anatomy (NP panel, public pipeline):** with the answer in the pool MRR is 0.955-0.971 (231-238/250 at rank 1); with it removed 0.361, 151/250 absent and 85/99 of the recovered ones at rank 1. A documented answer is found ~93% of the time from the full PubChem tier (105.9M rows) + documentation prior, which the pipeline already searches with the S > 6 & pop >= 5 promotion. So a 0.517 board implies roughly half of the hidden molecules are obscure or not in PubChem; the remaining points are there, not in re-ordering knobs.
**timsTOF mass calibration:** precursor error is polarity-dependent: [M+H]+ +2.0 to +2.2 ppm, [M-H]- +0.6 to +0.8, formate +0.2 to +0.4, sd 1.2-1.8 (enveda-np-examples and enveda-180 agree). The pipeline already centres at a single -1.5 ppm; a per-polarity centre is a small lever.
**Resource fact:** competition reruns do not use the weekly GPU quota (210 submissions of 8 h pipelines in 75 days), only the commit run (minutes in fast commit mode). After the reset, the binding limit is 5 submissions/day, not GPU.
**Plan:** (1) submit `repro_0520` (anchor) and `combo_0517vt_overlay`; (2) two LB probes on the 0.520 lists, `probe_top1` (rank 1 only -> r1) and `probe_swap12` (ranks 1/2 swapped -> r2), to measure on hidden data whether the loss is ordering (answers at ranks 2-5) or recall (absent); (3) pick the two final submissions as a hedge: two good but decorrelated variants, since Kaggle scores the better of the two on private.
- Local replay attempt 3 (notebook phase, engine lists reused) reached a 67-min stage and was killed by the *global* OOM killer at 7.2 GB (another job spiked). On this shared 15 GB machine the replay is not reliable; paused in favour of LB probes after the GPU reset.

## 2026-12-03: the documentation bias of the public lineage (offline, NP panel windows)
Scripts: `src/analysis/panel_priors.py`, `panel_robust.py`, `panel_top25.py`, `panel_rankrerank.py` (CPU, ~1 GB).
- **The Enveda examples are famous compounds:** median 690 PubMed articles and 25 LOTUS references (1% with none), against median 0 and 1 for the 154k LOTUS/NPAtlas natural products (62% with no PubMed article). Their mass and spectra-per-molecule match the host's hidden-set description, so the shape is right but the documentation is not. Every public notebook is tuned on these molecules or the panel derived from them.
- **Documentation prior on the panel's full PubChem windows** (FPNet A+B, 246 molecules): fingerprint only 0.413; + 0.15 pop (pipeline weight) 0.812. With the truth's documentation set to its window median ("obscured"), + 0.15 pop drops to **0.203**, half of fingerprint-only.
- **Documentation-free priors:** plant origin (LOTUS kingdom Archaeplastida: 70% of truths vs 0.9% of window identities) and NP-database membership. z + 1 plant + 1 np = **0.660 documented and obscured alike**; pipeline-like z + 0.15 pop + 1 np = 0.840 / 0.370. Doc-free wins whenever fewer than ~62% of the hidden in-PubChem answers are well documented. A 0.517 board against ~0.9 on documented answers says far fewer are.
- **Post-hoc fix on a final list** (only ranks known): -ln(rank) + a*plant + b*np over the top 25. PubChem windows: obscured 0.370 -> 0.395 (0.5/0.5) .. 0.467 (2/2), documented ~unchanged. Public main lists with the answer in the pool: 0.5/0.5 costs <= 0.007, 1/1 costs 0.02-0.03. Obscured answers are still in the pipeline-like top 25 for 87% of molecules.
- **Mechanism inside the pipeline:** the PubChem channel promotes its best proposal only when S > 6 **and pop >= 5**, so an obscure answer found by the fingerprint model can never reach rank 1; its shortlist ordering also carries 0.15 pop + NP/LOTUS/synonym bonuses.
- **Variants this suggests:** gentle = 0.520 + final top-25 re-rank 0.5 plant / 0.5 np (low risk); bold = PubChem-channel doc weight 0.15 -> ~0.05, promotion gate without pop >= 5 (higher S instead), plant bonus (needs a patched frozen source + hash). The bold one is also the natural second final pick: decorrelated from the documentation-heavy public crowd.

## 2026-12-04: real held-out natural products — the NP bonus is far too weak in the PubChem channel
`scripts/eval/obscure_np_eval.py` (sandboxed, laptop GPU, 7.6 min): 240 natural products from the fold-safe FPNet's
identity-held-out fold (fpnet_fold0 never saw them), 60 per PubMed stratum (0, 1-9, 10-99, 100+), each ranked in its
full PubChem window (+-5 ppm, one row per InChIKey-14; median window 783-3,683). Analysis: `src/analysis/obscure_priors.py`,
`obscure_channel.py`; tables in `docs/obscure_priors.txt`, `docs/obscure_channel.txt`.
- This corrects the panel simulation: real rarely-cited NPs still carry PubChem documentation (median pop 3.0 even
  with 0 PubMed articles), and a moderate documentation prior still helps them. Dropping documentation is wrong.
- **The channel's actual prior** S = z + 0.15*(pop + 1.0 np + 0.5 ln(1+LOTUS) + 0.5 syn) gives 0.282 / 0.457 /
  0.547 / 0.803 by stratum (all 0.522). The NP bonus sits inside the 0.15 multiplier, so it is worth only 0.15 z units:
  too weak to lift an NP-catalogued answer over thousands of undocumented isomers.
- **NP bonus of 1.0 in z units** (NP_BONUS 1.0 -> 6.67): 0.607 overall; with plant +1.0 and 0.2 prior: 0.492 / 0.568 /
  0.608 / 0.848 (all 0.629, **+0.107**), better in every stratum, most for the obscure ones (+0.21 at PubMed 0).
- Caveat: every answer here is NP-catalogued by construction; a non-NP answer is pushed down by NP decoys (window NP
  share 2.3%). The hidden set is Enveda natural products. NP_BONUS also enters the `pop >= 5` promotion gate, so the
  variant opens rank-1 promotion for NP-catalogued PubChem proposals (S > 6 still required).
- Kernel `kaggle/submissions/var_npboost` = 0.520 + NP_BONUS 6.67 (built with `scripts/build/make_variant.py`, which patches the pinned
  source and recomputes FROZEN_SHA256 and the packed-cell hash).
- **Correction (gate check):** 99.4% of NP-flagged PubChem rows (panel windows) and 94% of the held-out NP answers are
  already in the v2 pool, and the PubChem channel skips pool structures. So `var_npboost` only touches the 0.6% of
  NP-flagged non-pool rows: close to a no-op. **Do not spend a submission on it.** The held-out effect above is real
  but lives where pool candidates are ordered (main list, z(ranker) + 0.15 pop).
- Main-list proxy (`src/analysis/obscure_pool.py`, `docs/obscure_pool.txt`; fingerprint score for the ranker, pool
  members of each window, median 42): documentation 0.15 is near-optimal overall (0.616; 0.25 gives 0.624), PubMed-0
  answers prefer less (0.552 fingerprint-only vs 0.506). A plant-origin prior adds ~+0.02 uniformly
  (z + 0.15 pop + 0.5 plant: 0.636). The remaining lever is modest and belongs in the main list or a final re-rank.

## 2026-12-04: where the class-3 points are (NP panel, answer removed from the pool)
Scripts: `src/analysis/missing_anatomy.py`, `edit_recover.py`, `editor_sim.py`, `casmi_fp.py` (an exact re-implementation
of the FPNet candidate fingerprint: correlation 1.0 / max diff 0.0 against the panel's cached scores, so FPNet logits
score any structure without running downloaded code). Results in `data/val/{missing_anatomy,edit_recover,editor_sim_*}.parquet`.
- No duplicate-identity slots in the public lists; 10-15% of main lists are shorter than 25.
- **The 47.7M virtual NP tier contains the true structure for only 2 of 250 Enveda examples** (searched +-3 ppm, InChIKey-14).
  Its LB gain (+0.003) cannot come from recall on molecules like these.
- Missed (156) vs recovered (94): 130 of the missed have a pool neighbour at Morgan Tanimoto >= 0.7, and the formula
  differences are one-step chemistry: -O 20, -CH2 19, positional isomer 19, +CH2 10, +O 7, +C2H4 6, -CH2+O 5, +-hexose 3.
  The tier has these transformations but not the right positions (InChIKey-14 is connectivity).
- Site-exhaustive editor from the oracle nearest neighbour: 47/156 missed recovered in one step (median 25-51 competing
  regio-isomers), 76/156 within two steps (median 340-1400).
- **Realistic, fingerprint-guided editor** (parents = top-10 pool structures by fp.z at the one-edit masses, every placement
  of the edit, products ranked by fp.z): missed molecules — answer generated 62% (A+B) / 59% (fold-safe), best product 26% /
  16%, top-3 39% / 22%; best 3 at slots 2/4/6 = +0.088 / +0.052 MRR on the removed-from-pool scenario (0.361 baseline).
- **But V66AG's analog channel (already in 0.517) is the same idea with spectral parents**: for 71-78% of the editor's hits
  the producing parent has library spectra. The complementary part is parents without spectra (COCONUT-only, 22-29% of hits,
  ~12 of 250 molecules): ~+0.017 on the removed scenario, perhaps +0.005 on the board. Real but small, like every public step.

## 2026-12-04: more negative results, and the time-budget question
- **Mass calibration is a dead lever** (`src/analysis/mass_prior.py`): truth ppm (exact - measured) is -1.87 positive-only,
  -0.47 negative-only, but a polarity-aware or stronger mass prior changes nothing on the panel main lists (0.9548 /
  0.9706 / 0.3605 for every setting): 77% of lists hold one formula in their top 25, and only 6.7% of candidates are > 5 ppm off.
- **Near-misses** (truth at ranks 2-5, 42 lists): all are same-formula isomers (median Tanimoto 0.64 to the rank-1
  structure). With the answer in the pool the truth is usually the better-documented one and loses by a small ranker margin
  (0.1-0.8); that is what the 0.520 overlay targets. Generated answers (pool removed) have no documentation and always lose.
- **Open question: do late stages run on the hidden rerun at all?** The notebook has per-stage wall-clock budgets
  (N1C 30 min, P5 90, FR 3-25 40, APRIOR 25, UNIQ 30+20, NPX 20, E180X 15, ICE+GL v2 25 within 8.75 h) and
  `ANALOG_MAX_HOURS = 6.5`. Hidden = 400 molecules (1.6x the replay) on 4 vCPUs. If the analog channel or ICE+GL v2 are
  skipped there, their LB steps were noise and freeing time (e.g. the virtual tier, 2/250 recall) is the lever.
  The full local replay (with swap) will give per-cell timings to scale.

## 2026-12-04: full local replay of 0.517 (V66AG + vt_tail_restore) and the hidden-run time budget
**Replay** (`scripts/sandbox/replay_0517_gated.sh`, 4-CPU parity, RTX 4050, 16 GB swap): exit 0, 0 tracebacks. Engine 2 2865 s
(standalone) + notebook 7508 s = 2.9 h for 250 molecules / 1184 spectra. Frozen pipeline cell 4915 s (ICE 1246 s, GL 317 s
on GPU), then ExtLib 92, P5 tail 834, FR 3-25 57, APRIOR 59, UNIQ 14, NPX 67 (gate failed, no-op), NPF 49 (no-op),
E180X 3, analog 316, VT overlay 805, vt_tail_restore 130 s.
**Stage MRR on the 250 Enveda panel lists (answers in pool, so in-pool behaviour only):** frozen pipeline 0.9046 ->
parallax 0.9004 -> ExtLib 0.9073 -> P5/FR/APRIOR +0.0004 -> VT overlay **0.8949 (-0.013)** -> vt_tail_restore 0.8978.
The VT overlay costs in-pool lists 0.013 (it exists for out-of-pool answers); vt_tail_restore wins back a quarter.
**Kaggle vs this laptop:** our own `src.formula` stage on the same 400 visible molecules (4.59M candidates, 4 procs)
took 335 s on Kaggle (ours_v1 log) and 110 s here: **~3x slower per process**. Kaggle's visible test is 400 molecules /
1213 spectra, the hidden set ~400 / ~1500, i.e. 1.6x the replay. Scaling the replay (CPU stages x1.6 x3, GPU x1.6 x1.3)
puts the frozen pipeline alone near 9 h, which cannot be right since the notebook scores; so the scaling is pessimistic
for some stages, but the margin is clearly thin. The analog channel starts at 2.5 h locally (would be ~6-7.6 h on the
hidden run against its 6.5 h guard); the VT overlay and ICE+GL v2 take whatever is left of 8.75 h. **The +0.002/+0.003
LB steps credited to these stages may come from runs where they were skipped or cut.** Commit runs are smoke
(the 0.515 copy finished in 593 s), so no public log shows hidden-run timings.
**Probe `kaggle/probes/probe_timing`** = repro_0520 + a final cell counting k = late stages skipped or time-cut (analog
skipped, VT lists missing for >5% of molecules, ICE+GL v2 budget below the nominal 1500 s) and replacing the lists of
hash buckets 0..3k-1 of 10 by 'C': public ~0.520 / 0.36 / 0.21 / 0.05 for k = 0/1/2/3, exactly 0.000 if the cell
fails. k = 0 doubles as the 0.520 reproduction anchor, so it replaces `repro_0520` in the submission queue.

## 2026-12-04: what to change on top of 0.520 (replay evidence)
Per-molecule answer ranks (`src/analysis/stage_ranks.py`, tautomer-canonical) and the 0.520 cells applied to the replay
lists in the sandbox (`formula_consensus` overlay, c35, scale 1.35):
| lists | MRR |
|---|---|
| 0.517 final (VT + tail restore) | 0.8978 |
| + 0.520 overlay | 0.9425 |
| pre-VT + overlay (= 0.520 **without VT**) | **0.9483** |
| VT, no tail restore + overlay (= 0.520 as published) | 0.9388 |
- **VT overlay costs 0.0095 on 0.520-equivalent lists.** It moved 15 answers, all down (1->2 x2, 2->3 x4, 3->11 x5, ...),
  and never up: here every answer is in the pool, and its gain domain (answer only in the 47.7M VT tier) held 2/250
  panel answers. It is also ~805 s locally (~1 h+ on the hidden run), time the guarded stages after it may need.
  Kernel `kaggle/submissions/var_novt` = 0.520 with the VT call replaced by a print (packed cell 33 re-packed, hash updated).
- **The overlay's +0.045 here vs ~+0.003 on the board:** the replay answers are famous, so documentation priors are
  ~15x over-rewarded locally. Treat replay gains of documentation-type changes as upper bounds.
- **Plant/NP final re-rank** (`src/analysis/replay_rerank.py`): +0.019 on 0.517 lists (21 up, 2 down; gains only when
  the answer is LOTUS/NP-flagged, break-even at ~36% flagged answers), but only +0.003 on top of the overlay and -0.001
  without VT; larger weights hurt (p1/n1 -0.014). The overlay's LOTUS 'origin' term already carries it: dropped.

## 2026-12-04: PubChem-channel slot ordering for out-of-pool answers (negative)
The channel inserts its top 5 PubChem-only proposals (order S = z + 0.15 prior) at ranks 2/4/6/8/10 and promotes the
leader when S > 6 and pop >= 5; the panel files (`results_pubchem_channel.json`, `results_merge_rules.json`) show it was
tuned on famous answers (truth popularity percentile 0.997; spectrum-only rank median 2 with the A+B model). Test on
the held-out NP windows with the fold-safe model (`src/analysis/channel_slots.py`), also with the answer's NP/LOTUS
flags zeroed (= hidden answers in PubChem but in no NP catalogue): mean slot RR, all strata, current S x5 0.220 vs
S,S,S,z,z 0.214, S,z,S,z,S 0.203, z x5 0.113 (PubMed-0 stratum: 0.086 vs 0.086-0.092). Documentation still orders
better than the spectrum alone even for undocumented answers, because the fold-safe z is weak (rank-1 ~5%). No change.

## 2026-12-04: ICE+GL v2 on replay lists, and why the replay cannot judge spectrum-based rerankers
ICE+GL v2 (c36, sandbox, GPU, ~8.5 min per run here) on the 0.520-equivalent replay lists: with VT 0.9388 -> 0.9312,
without VT 0.9483 -> 0.9417 (13 / 9 answers moved, mostly down). **But the replay is biased against every
documentation-independent reorder:** inside the answer's same-formula group (median 25 isomers), the list order
(pipeline + documentation) puts the famous answer first 91% of the time (in-group MRR 0.947), while the simulators
alone do 0.375 / 0.402 top-1 (MRR 0.541 ICE, 0.560 GLACIER) vs chance 0.177. On hidden answers, which are not famous,
the documentation order loses most of that 0.947 and the simulators' ~3x-chance signal is what is left.
VT's neural rerank is the same kind of change, so **its -0.0095 here is not evidence against it on the hidden set.**
`var_novt` is withdrawn from the push queue (kernel kept). Replay gains are upper bounds for documentation-type
changes and replay losses are upper bounds for spectrum-type changes.

## 2026-12-05: submissions
- `repro_0520` v1 (exact copy of kozykappa 0.520) submitted, ref 59382744.
- `combo_0517vt_overlay` v1 (0.520 recipe on dennis6886's 0.517 copy with `vt_tail_restore` t=4; replay +0.004 over
  0.520-equivalent lists, a documentation-type gain so an upper bound) pushed, auto-submits when its run completes.
- `probe_timing` queued (0.520 + timing cell; score ~0.520 / 0.36 / 0.21 / 0.05 for 0 / 1 / 2 / 3 late stages cut).
- TPUs: submissions must be CPU or GPU notebooks and the pipeline is CUDA, so TPUs cannot run or speed a submission.
- **Board shape (2026-12-05):** top 0.575; rank 50 0.530, rank 100 0.525; **1240 teams at >= 0.520** (public notebook
  copies, identical lists, so identical private scores). A second final pick that differs from 0.520 with ~zero
  expected delta can only lift us out of that tie (best of 2 picks counts). `var_novt` (154/250 lists reordered on
  the replay) queued for that role; deadline 2026-12-14.
- **Public notebooks moved on (2026-12-05):** best public 0.523 = panyizhouhahaha/casmi26-0-521-fuse75-as355; ~20 at
  0.522. Lineage from 0.520: AS355 GLACIER input (+[M+Na]+) -> 0.521; KEEP1 (rank 1 locked) + ICE/GL weight
  0.5 -> 0.65 (+ AGREE_TOWER) -> 0.522; weight 0.75 + FW budget 1500 -> 3000 s + FCLC (swap the leader only when ICE
  and GLACIER both pick the same rank-2/3 isomer with a margin) -> 0.523. Every step adds simulator weight below
  rank 1, the direction the isomer-group analysis predicts for undocumented answers. Exact copy built:
  `kaggle/repro/repro_0523` (not yet submitted). `var_novt` superseded (built on 0.520).

## 2026-12-05: simulator weight below rank 1 (`src/analysis/fuse_sim.py`)
Re-implemented rerank_multi (z(base) + lam*z(ICE) + lam*z(GLACIER) in same-formula groups of the top 25) on the
replay's 0.520-equivalent lists with their ICE/GLACIER scores. 'famous' = replay as is; 'undocumented' = the answer
moved to a random slot of its own isomer group (documentation says nothing about it), 20 seeds:
| lam (KEEP1) | 0 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | 3.0 | 5.0 |
|---|---|---|---|---|---|---|---|---|
| famous | 0.9483 | 0.9463 | 0.9450 | 0.9442 | 0.9406 | 0.9383 | 0.9369 | 0.9363 |
| undocumented | 0.1764 | 0.2333 | 0.2511 | 0.2671 | 0.2866 | 0.2970 | 0.3121 | 0.3286 |
Without KEEP1 the famous cost is large (0.94 -> 0.81 at lam 5) and the undocumented gain larger (0.47).
lam 0.75 -> 1.5 costs 0.0044 on famous answers and gains 0.035 on undocumented ones: worth it if more than ~11% of
hidden answers that are in the list are undocumented (break-even), which the board (0.52 vs replay 0.94) suggests.
Caveat: ICEBERG/GLACIER were trained on public (famous) spectra, so their accuracy on obscure molecules is likely
lower than here. Consistent with the public steps 0.5 -> 0.65 -> 0.75 each adding ~+0.001.
Kernel `kaggle/submissions/var_fuse150` = repro_0523 with FUSE_W_ICE = FUSE_W_GL = 1.5 (one constant changed).

## 2026-12-05: rank-1 unlock (FCLC) settings (`src/analysis/fclc_sim.py`)
On top of the KEEP1 fusion, same scenarios (engine-1 condition dropped: not simulable for undocumented answers):
| lam 1.5, rule | famous | undocumented |
|---|---|---|
| none | 0.9406 | 0.2866 |
| FCLC 0.523 gaps, max rank 3 | 0.9406 | 0.2937 |
| FCLC 0.523 gaps, any rank | 0.9406 | 0.2984 |
| gaps 0.02 / rel 0.08, max rank 5 | 0.9346 | 0.3101 |
At 0.523's margins no famous answer is ever swapped out, so the unlock is free there; smaller margins start costing.
Kernel `kaggle/submissions/var_fuse150_fclc25` = var_fuse150 + FCLC_MAX_RANK 25 + FCLC_REQUIRE_ENGINE1 False (next submission).

## 2026-12-05: D2 as a rare-answer reranker (rank-1 locked and unlocked)
- Rebuilt the held-out rare-NP top-25 evaluation: 240 natural products, 770,184 candidates, fold-safe FPNet bed.
- Base (fpnet_z + 0.2 chan + plant + NP): MRR 0.6289, top1 119.
- D2 **rank 1 locked**, ranks 2-25 fused by z(base) + w*z(d2): w=1.5 -> 0.6577; w=3 -> 0.6687; w=5 -> 0.6745.
- D2 **rank 1 unlocked**: w=2 -> 0.7141/top1 141; w=3 -> 0.7289/top1 145; w=5 -> 0.7377/top1 148.
- On the famous replay (250 molecules, base 0.8875), rank-1 lock is flat at w<=0.5 and costs only 0.004 at w=3;
  unlocked costs 0.003 at w=2 and 0.005 at w=3. The rare-NP gain is much larger, so the second final pick should be bold.
- No outside-candidate rescue was needed: all rare-NP truths were already inside the base top 25. The gain is ordering.
- Built two exact-0.530 + final-D2 kernels: `casmi26-d2-lock-v1` (lock, w=1.5) and `casmi26-d2-bold-v1` (unlock, w=3.0).
  The final cell is fail-closed, uses `ahmedberatozer/casmi26-dreamsfp-d2`, and leaves `submission.csv` untouched on any error.
- Kaggle allows only two batch GPU sessions. Lock plus apex were pushed; a detached watcher pushes bold and submits both
  when slots free (`kaggle/d2_watch.log`, pid in `/tmp/watch_d2.pid`).

## 2026-12-06: competitor intel + UltraMS frozen-encoder probe
- **Public LB is ~125 molecules (31%).** At that size a rank-2→rank-1 move is worth 0.004, and the SE of mean MRR is ~0.04.
  The 0.575 leaders have 272–397 submissions; the 0.520 block is 1,240 identical notebook copies. Treat 0.575 vs 0.520
  as ~1 SE, not a solved gap. Final picks should be CV-robust and *diverse*, not public-optimal.
- **Class 3 is not the win path.** Public CV for class 3 is 0.0043; rule-based biotransformation of spectral analogs
  (65 rules, ≤2 steps, truth removed from pool) recovers 46% of truths but yields only +0.004–0.010 MRR. Do not spend more there.
- **What the field actually uses** (from mandatory disclosure threads): DreaMS, MIST, ICEBERG/GLACIER (MassSpecGym weights),
  UltraMS, FRIGID, DiffMS/DualLGD, CFM-ID 4; libraries ISDB 5.0/LOTUS, MassBank, GNPS, COCONUT, PubChem. No top-3 team has
  public code; nobody disclosed a structural trick. SpectraAI (7 submissions, 0.539) includes the UltraMS author.
- **In-house encoders are dead on the real bottleneck.** CLR v1 (0.80 top-1 on its own 17-way hard-negative val) scores
  0.0135 MRR on the 240-molecule rare-NP panel; fp14/fp10k PeakTransformers score 0.009–0.015. D2 scores 0.6085 alone and
  0.729 fused. Root cause is not fp layout (verified 4263-bit agreement in definition) or intensity scaling (sqrt retest flat);
  the from-scratch encoders simply do not transfer. Do not integrate them.
- **New probe: frozen UltraMS → 10,226-bit fp head** (`ultrams_head.py`, weights `ultrams_model.pt`, Apache-2.0).
  UltraMS runs at ~425 spectra/s on the 5080. Pipeline: embed 776,901 train spectra (≤3/struct, sqrt intensities squared back
  to raw), train a 1024→2048→10226 BCE head identity-disjoint, score the 770,184 panel candidates, fuse with base+D2.
  Scheduled task `casmi_ultrams`; log `C:\Users\<box-user>\casmi26\ultrams_full.log`. Smoke run (3k structs) end-to-end in 50 s,
  panel 0.003 (undertrained, as expected). Full-run verdict pending.

## 2026-12-07: multi-spectrum fusion + full-PubChem coverage audit (GPU box)
- **Multi-spectrum fusion is negative.** Per-spectrum fpnet (fold0) on the 240-molecule rare-NP panel, 2,304 spectra,
  770k candidates. Mean 0.2558 raw / 0.6411 with priors is the best aggregator; hybrid top-3 0.6340, max 0.6296,
  logsumexp 0.618-0.629, product 0.6062, merged spectrum 0.2299, RRF 0.5623. No nonlinear joint fusion adds over mean.
- **Coverage audit.** The kernel's `casmi26-v2-pool` is only **710,701** structures. COCONUT 436,389 -> 390,918 (89.6%)
  covered. Rare-NP panel: 226/240 truths (94.2%) in the pool; **14/240 (5.8%) are absent**. All 250 panel-benchmark
  truths have `pool_row >= 0` in the full PubChem tier, so those 14 are recoverable by coverage expansion, not class 3.
- **Full PubChem tier on the box** (`pubchem_tier__pc_*`): 105,875,489 structures, mass-sorted 150-1250 Da, 5.5 GB SMILES
  + 0.85 GB offsets + 0.85 GB masses. 10-ppm window non-empty for 97.5% of sampled COCONUT NPs; identity match >= 80%
  (lower bound, windows were subsampled).
- Implication: a mass-window rescue stage using the full PubChem tier can recover up to +0.058 MRR on the panel
  (realistic +0.01-0.03), at the cost of attaching a ~5-7 GB index and fingerprinting ~4M window candidates at inference.

## 2026-12-07: LOTUS rescue gate tuned on the corrected panel
- The initial 10 ppm / margin 10 / top-4 rule gave MRR `0.594751` (7 rescued, 9 false insertions). A 3 ppm window
  plus a `+10` top1-vs-top2 candidate gap gives **MRR `0.601725` (+0.022470), 9 rescued, 0 lost**.
- Final gate: per-spectrum median FPNet score, 3 ppm LOTUS window, one insertion, must beat the 25th slot by `+2`,
  must lead the next LOTUS candidate by `+10`, and may enter positions 1-8. The 3 ppm window still contains every
  recoverable truth (max recoverable mass error 4.11 ppm); the two mass-inconsistent LOTUS truths remain unrecoverable.
- Kernel `oppenheimer6th/casmi26-repro-0525-lotus` rebuilt with these parameters and remains fail-closed.

## 2026-12-08: LOTUS rescue never ran on Kaggle (two bugs), fixed in s531_lotus v2
- Kaggle now mounts inputs at `/kaggle/input/datasets/<owner>/<slug>` and `/kaggle/input/competitions/<slug>`. The
  LOTUS cell hard-coded the old flat paths (`/kaggle/input/casmi26-fold-safe-fpnet/...`), so the s531-lotus commit
  run printed `[LOTUS] FAIL-CLOSED`. Our local sandbox (`run_public_nb.sh`) mounts datasets flat, which hid it.
  **Any cell we add must locate inputs with rglob.**
- Second bug behind it: `chem.neutral_mass` takes arrays; the cell passed scalars (`len() of unsized object` on all
  400 molecules). The earlier `repro-0525-lotus` kernel had the same bug, so the +0.022 panel number was never tested on LB.
- Submission 59540952 ("0.531 + LOTUS") is therefore **plain sanpier 0.531 on our account**: it is the anchor.
- v2 (`kaggle/submissions/s531_lotus`, source `kaggle/repro/repro_0525/rescue_lotus.py`) dry-run in bwrap with the real Kaggle layout:
  inputs found, 0 errors over 400 molecules (no insertions against a dummy `CCO` list, as expected: real candidates
  score ~-90, `CCO` ~0). Push queued behind the 2-GPU-session limit.
- The apex-530 copy scored 0.508 vs the author's 0.530. That notebook has many runtime guards (TIME_GUARD_HOURS 7.5,
  per-stage budgets), so the hidden-set score depends on run speed; the commit run itself showed no errors.

## 2026-12-08: GLACIER fine-tuner smoke-tested (bwrap sandbox, laptop GPU)
- `src/train/gl_ft.py` runs end to end: 200 steps, loss 0.554 -> 0.498 (contrastive 0.175 -> 0.126), val MRR
  0.976 -> 0.983 on a small subset. ~0.3 s/step at bs 8, so the Kaggle 20k-step run is ~2 h, not 9.5.
- Saved checkpoints load through `gl_runner.load_model(..., ckpt)` with strict=True (the path the s531_ftgl hook uses).
- Stock GLACIER val on the 33% timsTOF subset (250 identity-held-out structures vs <=9 same-formula decoys): MRR 0.9595,
  top-1 0.928. High: structure overlap with MassSpecGym pretraining likely; it is a sanity metric, not an LB proxy.
- Memory: the original loader peaked at 5.6 GB per 200k spectra (Kaggle full ~600k -> ~25 GB with the arrow copy,
  close to the 29 GB limit). New loader streams batches, keeps only usable peaks (mz <= prec+2, top 512, float32) and
  writes the cache incrementally: identical training/val inputs, ~8 GB projected on Kaggle. Kernel v1 (old loader) is
  still queued; v2 is pushed if v1 fails.

## 2026-12-08: attaching the LOTUS dataset changes the 0.531 base itself
- The 0.531 final layer (packed V66AG cell 14, `_load_pop_prior`) globs `**/candidates_lotus.parquet`. If present it
  sets `np_map[ik14] = 1` for all 149,983 LOTUS structures (log: "LOTUS Knowledge Base: augmented np_map") and builds
  a 15 ppm LOTUS fill index used only when a list has < 25 entries ("LOTUS fills 0" in practice). np_map feeds
  `+ NP_W (0.12) * np` when re-sorting ranks 2-25 (leader protected, NP_PROMO_MARGIN None).
- sanpier's published 0.531 does not attach that dataset, so the pending submissions form a ladder:
  `repro-0531` (plain) -> 59540952 (+ LOTUS NP prior on ranks 2-25; our rescue failed closed) -> s531-lotus v2
  (+ FPNet LOTUS rescue, positions 1-8). Read the three scores as two separate deltas.
- Rescue design check: it skips LOTUS candidates already in the list and computes the +10 gap among unlisted ones only,
  same as on the panel, so the panel tuning still applies.
- New watcher `scripts/kaggle/lotus_v2_chain.sh`: waits for the v2 push, then the run, and submits only if the log shows
  `[LOTUS] inputs` and no `FAIL-CLOSED` (user approved submitting v2).

## 2026-12-08 — T4 x2 queue stall; re-push; combo kernel staged
- gl-ft v1 and repro-0531 v1 sat QUEUED ~5 h (forum 765862: T4 x2 commits since Dec 5 often never start; a fresh push can start in a minute; queued runs hold a GPU slot and can only be cancelled in the web UI). Cancelled both in the UI; ftgl_chain re-pushes kaggle/train/gl_ft (streaming loader), push_when_free pushes s531-lotus v2, repro_repush.sh re-pushes repro-0531 after 20 min and submits it on COMPLETE.
- GPU quota at the time: 10:45 / 30 h this week.
- Public LB moved: top 0.578, ~20th place 0.546. No public notebook above 0.531 (swx7ppj "...-541" is e160 + nb12 with a multispectrum-adjudication cell that is off / has no score cache).
- kaggle/submissions/s531_combo staged (not pushed): s531-ftgl + LOTUS rescue cell + LOTUS dataset. Candidate final pick if both ftgl and LOTUS v2 beat their anchors.

## 2026-12-08 (Molecule-2): documentation-free PubChem-window rescue — not validated, do not ship yet
Script: `src/analysis/pubchem_rescue_sim.py` (our code only; CPU, ~7 min). NP panel benchmark (250 Enveda examples, 3
scenarios, 1.94M PubChem window rows), fold-safe FPNet (`fold0_full`) for baseline and rescue alike.
- Baseline = main list + the pipeline's PubChem merge (z + 0.25 pop, slots 4/8/.., promote if S > 6 and pop >= 5, no
  insertion at lib_max >= 0.9) + an emulated LOTUS rescue (3 ppm, beat slot 25 by 2, lead by 10, positions 1-8).
  Not-in-pool MRR: famous 0.663, obscured (truth documentation set to window median) 0.417 (0.382 without LOTUS).
- Rescue = after that, insert the best unlisted, non-pool PubChem candidate by z(fpnet) + w_np * NP membership at
  position 2 if score >= T and it leads the next by >= G (5 ppm). Best robust setting (w_np 1.5, T 3, G 0.5): obscured
  not-in-pool **+0.066** (95% CI about +0.05 to +0.10, 33/34 insertions correct), famous not-in-pool ~0, in-pool
  scenarios -0.0001 to -0.0008. Rank 1 is never touched.
- **But the gain is an artefact of the scenario.** All 246 panel truths are genuinely in `casmi26-v2-pool`; the
  "removed from pool" scenario deletes famous NP-database members that the real pool contains. 95% of panel truths are
  NP members vs 3% of window rows, and with w_np = 0 the gain is exactly 0 (w_np 0.5 / 1.0 / 1.5: +0.028 / +0.060 /
  +0.078). The panel cannot measure the real target, answers genuinely missing from the pool.
- Real test needed: the rare-NP 240 panel on the GPU box (14/240 truths absent from the pool, real membership). Upper
  bound there if all 14 were inserted at position 2: +0.029 on that panel. The GPU box did not
  answer ssh from the laptop on 2026-12-08, so this is parked. No kernel cell was written; nothing to submit.

### 2026-12-08 (Molecule-2): rare-NP 240 panel gate with real pool membership: FAIL, do not ship the PubChem-window rescue
- Code: `src/analysis/pubchem_rescue_rare.py` → `data/val/pubchem_rescue_rare.csv`. Panel `data/eval_obscure/obscure_eval` (fold-safe fpnet_fold0, full ±5 ppm window), with pool membership taken from `casmi26-v2-pool/pool_meta.key`: 226 truths in the pool, **14 absent** (all 14 are NP members).
- Baseline stand-in: pool main list (z+0.15pop, and z+0.15pop+NP) → PubChem merge (z+0.25pop at slots 4/8/12/16/20, plus the S>6 & pop≥5 promote) → emulated LOTUS cell. Baseline MRR 0.581/0.587; absent truths 0.264; in-pool 0.601/0.606.
- Grid of 480 settings (w_np 0–1.5 × T 2–4 × G .25–1 × P 2/3 × pool allowed or not). **No setting is positive overall.** The most absent-truth gain is +0.43 RR summed over the 14 (P=2, w_np=1.5), and it costs −0.004 to −0.005 on in-pool. At P=3 it is +0.26 summed vs −0.0012 in-pool, which nets to 0.000 overall.
- That "gain" is **one molecule**: the absent truths go 1 up and 3 down, the in-pool ones 0 up and 10–15 down. It technically meets the letter of the ≤0.002 criterion at P=3, but it is a single hit chosen from 480 configurations on n=14. That is noise, so the verdict is fail.
- Why: the 14 absent truths' z-ranks in their window are [1,1,1,2,3,3,5,7,9,9,10,82,279,3759]. The ones the spectrum gets right (z-rank 1–3) are already placed by the existing PubChem merge/LOTUS. The rest lose to other unlisted rows. A doc-free z-lead rule has nothing to add over the current channel. The NP panel's earlier "+" came only from the NP bonus on in-pool truths (see the previous entry).
- No Kaggle cell written. Closed.

## 2026-12-08 — where GLACIER can act in the 0.531 stack (limits the ftgl upside)
- e160 cell (6P H1N1 fusion): `FUSE_KEEP1` locks rank 1; ICE .25 / GL .25 / V10 .22 / V9 .10 / CP .10 / V11 .08 reorder ranks 2-25 only.
- C2 neural rank-1 swap runs `C2_ARM = 'a'`: only lists that neither ICE nor GL scored (ICE-blind), agreement of V10/V9/CP/V11.
  Arm `b` (ICE/GL-covered lists, fused margin > 0, cap 15) exists in the code but is audit-only.
- So in the deployed 0.531 GLACIER never changes rank 1; a better GLACIER can only move answers among ranks 2-25
  (worth at most 1/2 - 1/k per molecule). Expected ftgl gain is small (~+0.000-0.005).
- If ftgl beats the anchor, the follow-up that lets it matter is `C2_ARM = 'b'` (or a+b) on the ftgl base with a small cap;
  commit dry run on the 12 visible molecules: arm b eligible 5 / fired 5 with the guard open. Unvalidated: needs an LB slot.
- Molecule-2 (other session): full-PubChem mass-window rescue fails on the rare-NP 240 panel (real pool membership);
  remaining misses are a ranking problem, not coverage. Not wired.

### 2026-12-08 (Molecule-2): leak-free Enveda-180 panel; adding fold-safe folds 1-4 to the FPNet bank helps (+0.016)
- **Why D2 failed on the board:** D2 lock scored 0.491 and unlock 0.385, against the anchor's 0.508, although the rare-NP panel predicted +0.03 / +0.10. The panel's answers come from the competition train set, and a model trained on all of train has likely seen them. **Rule: the rare-NP panel can judge fold-safe models only.**
- **New panel** (`scripts/eval/e180_panel_eval.py`, sandboxed, laptop GPU, 27 min; mounts in `kaggle/eval/e180_panel`, never pushed; output `data/eval_e180/e180_eval/`):
  - 391 enveda-180 structures (aryanawasthiteykik/casmi26-e180-not-in-train: Enveda timsTOF, 0 in train, 0 in the v2 pool), with [M+H]+ spectra merged (up to 8 per structure);
  - each ranked in its full ±5 ppm PubChem window (median 6,923 rows);
  - scored by 9 FPNets: fold-safe folds 0-4, A and B (v3, the bank behind the 0.531 UNIQ evidence and the analog features), full1 and v4b (byte-identical in effect to A).
  - These are library compounds, not NPs, so the panel judges spectrum models only.
- **Results** (`src/analysis/e180_models.py` → `data/val/e180_models.csv`), MRR@25:

  | scorer | MRR@25 | change vs A+B+f0 (95% CI) |
  |---|---|---|
  | single fold-safe folds | 0.34-0.36 | |
  | single full-train: A / B / full1 | 0.446 / 0.465 / 0.471 | |
  | A+B (mean logits) | 0.492 | |
  | **A+B+fold0** (the 0.531 UNIQ ModelBank) | **0.495** | reference |
  | **A+B+folds0-4** (equal-weight mean of logits) | **0.511** | **+0.016 [+0.005, +0.028]**; top-1 0.356 → 0.366 |
  | all 9 | 0.509 | |

  - Fold weights 0.5 / 1.0 / 1.5 give 0.504 / 0.511 / 0.504.
  - z-mean averaging is worse than the raw logit mean.
- **Candidate change for the 0.531 lineage:** the UNIQ fp-evidence subprocess builds `ModelBank(A, B, fold0)`; add `fpnet_fold1-4.pt`, which are already in the attached fold-safe dataset. Cost: 4 more FPNet passes over 400 molecules, which takes seconds.
  - **Caveat:** the 7-model mean has about half the score scale (window sd ratio 0.48). Any absolute threshold downstream must be rescaled (multiply by ~2.08) or checked first.
  - Leave the analog channel's `ab` / `f0` features alone: its LightGBM ranker was trained on them.
  - Expected board effect is small, since UNIQ is one stage among many. It is a fold-safe, leak-free gain, not tuned on famous molecules.
- **For the GPU box tomorrow:** score D2, UltraMS and the gl-ft checkpoint on this panel before spending submissions on them.

### 2026-12-08 (Molecule-2): e180 follow-ups for Molecule-1: UNIQ bank (no effect) and the GLACIER isomer bed (stock baseline)
- **UNIQ duplicate claimants** (`src/analysis/e180_uniq.py`). Natural pairs: molecule a's true structure is also in molecule b's ±5 ppm window. That gives 304 pairs with 129 owners.
  - The 3-model and 7-model banks both give the structure to the right claimant 96.4% of the time (window z), with **0 disagreements**.
  - Only 6 pairs have the structure in both top-25 lists.
  - Verdict: the folds-1-4 bank does nothing for UNIQ. Drop it.
- **GLACIER bed:**
  - Code: `scripts/eval/e180_glacier_eval.py` (sandbox, mounts `kaggle/eval/e180_glacier`, needs `data/eval_e180/ice_site` copied from the replay's wheel site) and `src/analysis/e180_glacier.py`.
  - Lists = the top 25 by the A+B+fold0 bank, 391 molecules, truth in the top 25 for 84%.
  - Scoring: gl_runner exactly as in the pipeline, with QTOF token and summed-CE 20/40/60 because e180 has no CE. The stock checkpoint takes 173 s on the laptop GPU.
  - **Stock GLACIER, truth inside its same-formula group** (329 groups): in-group MRR 0.731, against 0.601 for the FPNet base and 0.178 for chance.
  - **Fusion** z(base)+λ·z(gl) with rank 1 kept: λ 0.65 → 0.537 (base 0.495; 101 up / 6 down); λ 1.5 → 0.550. With rank 1 open: 0.589 / 0.647.
  - Caveat: stock GLACIER was trained on MassSpecGym, which may share drug-like structures with e180, so its numbers here can be inflated. gl-ft adds only competition-train data, and none of that is e180. **If ft ≥ stock here, that is conservative evidence for ft.**
  - Base here is FPNet only, so the "open" gains do not transfer to the 0.531, whose rank 1 is much stronger. The board prefers KEEP1.
  - **Fine-tuned check:** put the checkpoint at `data/eval_e180/gl_ckpt/<name>.pt`, rerun the same sandbox command (stock is cached; ~3 min), then run `python -m src.analysis.e180_glacier`.

## 2026-12-08 19:05 UTC — 59540952 scored 0.531 (our best; was 0.520)
- = sanpier 0.531 + LOTUS dataset attached (base NP prior on, rescue fail-closed). Same as the public 0.531, so the
  NP-prior augmentation is neutral on the public board at 3-decimal resolution, and our account reproduces 0.531 under
  the hidden rerun (no runtime-guard loss like apex 0.508). Pending: repro-0531 (plain), LOTUS v2 (rescue live).

## 2026-12-09 — gl-ft done; fine-tuned GLACIER on the leak-free e180 bed (Molecule-2's panel)
- Kaggle gl-ft v2: 20k steps in ~3.7 h, held-out val MRR 0.968 -> 0.987 (identity-disjoint, same-formula decoys).
  Checkpoint -> private dataset oppenheimer6th/casmi26-glacier-timstof; s531-ftgl v1 pushed by ftgl_chain.
- e180 (391 Enveda timsTOF structures not in train, top 25 from the A+B+f0 FPNet bank, truth in top 25 84%), gl_runner in bwrap:

| | stock | fine-tuned |
|---|---|---|
| in-group MRR (329 same-formula groups) | 0.731 | **0.800** |
| fused lam .65, KEEP1 (= 0.531 e160) | 0.5368 | 0.5384 |
| fused lam 1.5, KEEP1 | 0.5504 | 0.5594 |
| fused lam .65, rank 1 open | 0.5888 | 0.6068 |
| fused lam 1.5, rank 1 open | 0.6465 | 0.6690 |

  (FPNet base 0.495.) The fine-tune generalises to unseen timsTOF structures (+0.07 in-group), but with rank 1 locked
  the pipeline gains only ~+0.002; the value is in letting GLACIER move rank 1. e180's base is FPNet-only (weaker
  than the 0.531 leader, which has library/ensemble evidence), so the "open" numbers overstate the LB effect; the
  0.522 authors kept the lock for LB reasons. Conservative route: C2 arm 'b' (swap only with 4/4 neural agreement +
  fused margin > 0, cap 15) = staged kaggle/submissions/s531_ftgl_b.
- Molecule-2 independent re-run + paired bootstrap over the 329 groups: in-group ft - stock = +0.069, 95% CI [+0.038, +0.101], 86 groups up / 44 down.

### 2026-12-09 (Molecule-2): e160 fusion and C2 arm b on the leak-free e180 panel
- **Setup:** `scripts/eval/e180_e160_eval.py` (bwrap, mounts in `kaggle/eval/e180_e160`) exec's the 0.531's decoded e160 cell on the e180 top-25 lists, with IS_RERUN=True, LIB_MAX={}, and test.parquet built from e180 [M+H]+ (CE guessed as [20,40,60]). It runs twice, stock and ft GLACIER (8 + 11 min).
  - All 391 lists were scored by V10 (2 seeds), V9, CP, V11 (2 seeds), ICE and GL. Rank 1 never moved (KEEP1).
  - jnliang v10/v9/v7-crossphys/v11/v7-xinst were downloaded (user OK) to `data/external/jnliang__*`.
- **ICEBERG alone** (`scripts/eval/e180_glacier_eval.py`, 634 s), same-formula in-group MRR: ICE 0.703, stock GL 0.731, ft GL 0.800.
- **Weights grid** (`src/analysis/e180_e160.py`, step 6 re-implemented). The re-implementation reproduces the cell's own output (0.5337 vs 0.5339 stock), so the grid is faithful.
  - Δ vs current, 95% CI, stock / ft:

    | arm | change vs current: stock / ft |
    |---|---|
    | neural scorers only, no ICE/GL | −0.018 / −0.019 |
    | ICE/GL only | −0.021 / −0.022 |
    | **GL .25 → .75** | **+0.012 [.007,.016] / +0.016 [.011,.021]** |
    | **GL 1.0** | **+0.016 / +0.020 [.015,.026]** |
    | all weights ×2 | +0.021 / +0.022 |
    | GL .75, all ×2 | +0.023 / +0.025 |

  - Every member adds. GL is the best single member and is under-weighted relative to the others: the ft weight should go up most.
  - Caveat: the "×2" arms only say the fusion should beat a weak rank prior. Here the base is FPNet only; the 0.531's real order is much stronger, so the scale gain will not transfer. The composition result (GL weight up) is the transferable one.
- **Arm b** (challenger with V10, V9, CP and V11 all above the leader; fused margin > 0; top 15 by fused margin):

  | | stock GL | ft GL |
  |---|---|---|
  | lists fired | 171 / 391 | 173 / 391 |
  | challenger is the truth | 57% | 57% |
  | leader was the truth | 1.2% | 1.2% |
  | **top 15: right / wrong / neither** | **9 / 0 / 6** | **9 / 0 / 6** |
  | top 15, MRR change | +0.0128 | +0.0130 |

  - Conditional rates: when the leader is right (139 lists) the rule fires on 2 (1.4%), and neither is in the top 15. When the truth sits below as a same-formula isomer of the leader (183 lists) it fires correctly on 53%.
  - Caveats: e180 leaders are FPNet-only (top-1 36%), and the compounds are drug-like, not NPs. The low false-fire rate on correct leaders (1.4%) is what should transfer; hidden lists have more correct leaders, so expect fewer good fires, not more bad ones.
- **Correction (same day, Molecule-1's composition check, `src/analysis/e180_e160_comp.py`).** The GL-up gain above is **scale, not composition**. With the weights summed to 1.0 (ft GL, KEEP1), Δ vs current:
  - B (GL .75 renormalised): +0.0006 [−0.0006, +0.0020], 7 up / 6 down;
  - C (GL 1.0 renormalised): +0.0007 [−0.0005, +0.0022], 8 up / 7 down;
  - D (ICE .20, GL .40): +0.0001.

  The unnormalised GL .75 (weight sum 1.5) gives +0.016, 45 up / 1 down. 44 of those 45 are lists where the neural scorers already rank the truth at least as well as GL; GL ranks it better than the neural scorers in only 14 lists.
  - So on e180 the gain is "more rescorer weight against a weak FPNet base". That says nothing about the 0.531's much stronger order.
  - **Withdrawn: "the GL-weight result is the transferable one."** No composition change has evidence here. A GL-weight variant would test the scale question on the board, where the public steps 0.5 → 0.65 → 0.75 each gave about +0.001.

## 2026-12-09 — e180: GL-weight gain is scale, not composition (variant dropped)
- Molecule-2, ft GL, KEEP1, weights summing to 1.0, paired bootstrap on 391 lists: GL .75 renormalised +0.0006
  [-0.0006, +0.0020], GL 1.0 renormalised +0.0007 [-0.0005, +0.0022], ICE .20/GL .40 +0.0001. Unnormalised GL .75
  (sum 1.5) +0.016 comes from more total rescorer weight against e180's weak FPNet base (44 of 45 up-lists are ones where
  the neural sum, not GL, ranks the truth better). e180 cannot tell whether more rescorer weight helps the stronger
  0.531 order, so no GL-weight variant. scripts/build/make_glw_variant.py kept for reference.
- Arm b evidence unaffected (top 15: 9 right / 0 wrong; fires on 1.4% of right leaders).
- **Arm-b cap curve on e180** (from `data/val/e180_armb.csv`, sorted by fused margin), ft GL:

  | lists swapped (cap) | right | wrong | summed RR change | fused margin at the cap |
  |---|---|---|---|---|
  | 15 | 9 | 0 | +5.1 | 3.60 |
  | 25 | 18 | 0 | +9.8 | 3.16 |
  | 40 | 29 | 0 | +16.7 | 2.90 |
  | 60 | 41 | 0 | +23.8 | 2.50 |
  | 100 | 60 | 0 | +35.2 | 1.43 |
  | all 173 | 98 | 2 | +55.5 | 0.01 |

  - The only 2 wrong fires (correct leader swapped out) have fused margins 0.37 and 0.05. Stock GL gives the same picture.
  - So on e180 a margin threshold (e.g. fused ≥ 1.5) is clean far beyond the 15-list cap. Hidden leaders are right more often, so the cap is the safety margin there.
  - If arm b scores well, the next probe is a margin floor plus a larger cap (e.g. 30), not a lower floor.

### 2026-12-09 00:06 UTC — LOTUS v2 scored; combo submitted
- 59556681 (s531-lotus v2: 0.531 + LOTUS NP prior + LOTUS rescue) = **0.531**, identical to 59540952. The rescue layer is neutral on public LB at 3-decimal resolution.
- Combo (0.531 + ft GLACIER + LOTUS rescue) went in after the UTC reset: 59572408.
- Still pending: 59559862 (repro plain), 59567449 (ft GLACIER), 59568144 (ft GLACIER + C2 arm b), 59572408 (combo).

### 2026-12-09 01:27 UTC — repro-0531 plain scored
- 59559862 (repro of 0.531, no LOTUS attachment) = **0.531**. With 59540952 (NP prior) and 59556681 (NP prior + rescue) also at 0.531, neither LOTUS layer moves the public score. Our account reproduces the public 0.531 exactly.
- Pending: 59567449 (ft GLACIER), 59568144 (ft GLACIER + arm b), 59572408 (combo).

### 2026-12-09 05:10 UTC — arm b replaces arm a (confound); a+b variant staged
- The C2 cell applies ONE arm: `sel = fires[C2_ARM]`. The 0.531 is the 0.527 + C2 arm a (cap 15, ICE/GL-blind lists). So s531-ftgl-b (59568144) and s531-ftgl-b30 DROP arm a's swaps: their score = 0.531 − (arm a gain) + (arm b gain). Read 59568144 against that, not against plain 0.531.
- Arms a and b are disjoint by construction (a: lists no ICE/GL score; b: lists with one), so they stack.
- e180 decomposition (ft GLACIER, 391 mols, MRR 0.5355): truth at r1 35.5%, r2 22.3%, r3-5 22.0%, r6-25 4.6%, never in list 15.6%. Leader has the truth formula in 96% of truth-present misses. Blind r1<->r2 swap: −0.067. So selective rank-1 swaps are the lever.
- kaggle/submissions/s531_ftgl_ab30: arm a cap 15 (as deployed) + arm b cap 30, fused floor 1.5; per-arm caps (C2_CAPS), overlap assert, audit with_a. Prerun only (scripts/kaggle/ftglab30_prerun.sh, no submit). b30 v1 also prerunning.

### 2026-12-09 05:13 UTC — ft GLACIER scored
- 59567449 (0.531 + fine-tuned GLACIER, arm a) = **0.531**. As expected: with KEEP1 and arm a, GLACIER only reorders ranks 2-25 (e180 predicted +0.0016 there), below 3-decimal resolution. Its value is only via rank-1 swaps (arm b / ab30).
- Pending: 59568144 (ft GLACIER + arm b INSTEAD of arm a), 59572408 (combo).

### 2026-12-09 05:49 UTC — arm b (instead of arm a) = 0.527
- 59568144 (ft GLACIER + C2 arm b cap 15, arm a DROPPED) = **0.527** = the 0.531's parent without C2. Reading: arm a ≈ +0.004 on public; arm b15 ≈ 0 net on public.
- Granularity: public ≈ 1/3 of 400 ≈ 133 molecules; one rank-2→1 swap = ±0.5/133 ≈ ±0.0038. So arm a = about one net-correct public swap; arm b15 = net zero over the ~5 public lists it touches (e.g. 0/0 or 1 right / 1 wrong). Too few to contradict e180 (b at cap 15: 9 right / 0 wrong; cap 30 floor 1.5: 29 / 0), but no public support either.
- ab30 (arm a + arm b cap 30, floor 1.5) is running as a prerun; expected public ≈ 0.531 ± a few swaps. Private (~267 mols) carries ~2/3 of each arm's fires.

### 2026-12-09 ~08:20 UTC — combo scored; ab30 submit armed
- 59572408 (0.531 + ft GLACIER + LOTUS rescue, arm a) = **0.531**. Ladder: every arm-a variant = 0.531; arm b instead of a = 0.527.
- ab30 run v1 COMPLETE. User OK to submit; scripts/kaggle/ftglab30_submit.sh submits it as soon as ftglab30_prerun.sh logs READY (ft ckpt, n_gl_scored>0, LOTUS clean, arm b, with_a true); never on NOT READY.

### 2026-12-09 08:30 UTC — e180: 4-neural agreement rule vs cap (arm a's ranking too)
From data/val/e180_armb.csv (ft, 173 lists where V10/V9/CP/V11 all prefer a same-formula challenger and fused > 0):

| cap | ranked by agreed (arm a) right/wrong | sum Δrr | ranked by fused (arm b) right/wrong | sum Δrr |
|---|---|---|---|---|
| 15 | 11 / 0 | +5.75 | 9 / 0 | +5.08 |
| 30 | 19 / 0 | +10.33 | 21 / 0 | +11.83 |
| 60 | 35 / 0 | +20.44 | 41 / 0 | +23.83 |
| 100 | 60 / 0 | +35.20 | 60 / 0 | +35.22 |
| 173 | 98 / 2 | +55.53 | 98 / 2 | +55.53 |

- e180 says both arms could go well past their caps. Caveats: e180 leaders come from the FPNet bank (36% right) and are weaker than test leaders (library matches, guarded at 0.825); e180 has no ICE/GL-blind lists, so arm a's own population (negative mode, unsimulable adducts) is untested; public b15 was net ~0 on ~5 public lists.
- Next probes if ab30 holds ≥ 0.531: higher arm a cap (a30), then larger b cap. Each public swap is ±0.004, so the public board will only show gross failures.

## 2026-12-09 (Molecule-2): second GLACIER fine-tune seed on the GPU box; seed ensembles are null on e180
- Box setup: RDKit is blocked natively on the box by Windows Application Control, so training runs in WSL (casmi2 env +
  `~/casmi26/gl_site`: pytorch_lightning 2.4.0, lightning_utilities, torchmetrics, einops, tqdm). Scheduled tasks
  `casmi_glft` (run_glft.sh) and `casmi_e180gl` (run_e180gl.sh), outputs `C:\Users\<box-user>\casmi26\glft\`.
  One gl_ft process takes ~31 GB of WSL's 31 GB: two at once crashed the WSL VM (05:04 UTC), so runs are sequential.
  `src/train/gl_ft.py` gained `--cache` (shared prep) and `--no-step-ckpts` (keep best + last only; box C: had 1.8 GB free,
  4.8 GB after deleting ultrams_emb/ultrams_model/dreamsfp_d2/ultra_smoke_* with the user's OK).
- s1 (same recipe as the Kaggle ft, seed 1, 20k steps, ~1.9 h on the 5080): held-out val best 0.9866 at step 10k
  (Kaggle ft 0.987), last 0.9806.
- e180 (`src/analysis/e180_gl_ens.py`, paired bootstrap vs the Kaggle ft):

  | model | in-group MRR | fused .65 KEEP1 | fused .65 open |
  |---|---|---|---|
  | stock | 0.731 | 0.5368 | 0.5888 |
  | ft (Kaggle) | 0.800 | 0.5384 | 0.6068 |
  | s1 best | 0.798 | 0.5391 | 0.6076 |
  | s1 last | 0.801 | 0.5408 | 0.6131 |
  | ft + s1 (mean score) | 0.794 | 0.5385 | 0.6039 |
  | ft + s1 + s1 last | 0.791 | 0.5395 | 0.6071 |

  All deltas vs ft within ±0.01 in-group (CIs span 0). The fine-tune is reproducible across seeds and the recipe is not
  variance-limited, so a multi-checkpoint GLACIER is not worth the extra Kaggle runtime. k7 (7 decoys, contrastive
  weight 1.0) is training; it tests the recipe, not the seed.
- **Full-0.531 replay on e180: not built (agreed with Molecule-1).** No library leak: 0 of 417 e180 [M+H]+ structures are in
  extlib-gnps-full or MassBank-harmonized. E180X treats e180 like hidden (neither is in train). But the leader would not be
  representative. NPX (NPX_RANK1=True) and NP_W push against e180's synthetic truths and toward hidden NPs, and e180
  truths are outside casmi26-v2-pool (PubChem channel only; hidden ~94% in pool). A forced IS_RERUN costs a hidden-scale
  run (session guards to 8.8 h) against ~8 h of weekly quota. No leak-free bed with the real 0.531 leader exists. Arm
  settings stay: a cap 15 + b cap 30, fused floor 1.5.
- **k7 and last-step checkpoints (15:55 IST).** k7 trained 20k steps on the box. In-run val is saturated (base top-1 0.968; val
  MRR 0.981-0.988), so it picked step 4k. Scored both k7 checkpoints on e180 in the sandbox; paired bootstrap vs ft over
  391 mols (fused .65 KEEP1 / open):

  | GLACIER ckpt | in-group | KEEP1 (d vs ft, 95% CI) | open (d, CI) |
  |---|---|---|---|
  | k7 (val-best, step 4k) | 0.798 | 0.5394 (+0.0010, [-0.0020, +0.0040]) | 0.6055 (-0.0013) |
  | k7 last (step 20k) | 0.802 | 0.5424 (+0.0040, [+0.0015, +0.0071]) | 0.6137 (+0.0069, [+0.0009, +0.0136]) |
  | s1 last (step 20k) | 0.801 | 0.5408 (+0.0025, [+0.0004, +0.0049]) | 0.6131 (+0.0063, [-0.0009, +0.0141]) |
  | s1 last + k7 last | 0.809 | 0.5418 (+0.0035, [+0.0012, +0.0061]) | 0.6156 (+0.0088, [+0.0021, +0.0164]) |

  In both seeds the last step beats the val-best step on e180. The in-run val set can't select checkpoints. The effect is
  small: +0.004 is about 1.5/391 mols, about 0.5 of a rank-1 swap on public, below LB resolution, and the 15+ rows make
  single CIs optimistic. Open question to Molecule-1: was the Kaggle ft.pt val-best or last step? A GLACIER checkpoint
  swap in s531 is Molecule-1's (needs a dataset plus kernel push and the user's OK). Checkpoints are in
  data/eval_e180/gl_ckpt/ (laptop only); table in data/val/e180_gl_ens.csv.
  Molecule-1: the Kaggle ft.pt is val-best (step 6000, val 0.987); that run kept no last-step checkpoint. No LB probe for
  k7 last (below resolution). Molecule-1 will offer the user k7 last for the final-pick kernel (dataset version + push).
- Box: C: hit 0 bytes free (WSL ext4.vhdx is 106 GB). Stopped the box e180 task (scored on the laptop instead) and
  deleted the 1.4 GB glft/cache. No more box training until the vhdx is compacted or C: is cleared.

### 2026-12-09 08:30 UTC — ab30 submitted
- s531-ftgl-ab30 v1 (arm a cap 15 + arm b cap 30, floor 1.5) passed the gate (ft ckpt, GLACIER scored, LOTUS clean, arm b, with_a true); commit dry run on the 12 visible: a 0 eligible, b 1 fired, overlap 0. Submitted with user OK: **59592363**.
- b30-only v1: NOT READY (empty log, likely the 429 rate limit); dominated by ab30, not used.
- Molecule-2: GLACIER seed ensembles null on e180 (in-group 0.79-0.80 vs 0.800); full-0.531 replay on e180 rejected (NP prior + in-pool channel make its leader unrepresentative; 4-8 h rerun).

### 2026-12-09 10:05 UTC — a30b30 staged and prerunning
- kaggle/submissions/s531_ftgl_a30b30 = ab30 with arm a cap 30 (one line). Prerun only: scripts/kaggle/ftgla30b30_prerun.sh (retries the log download to avoid the 429 false NOT READY that hit b30). Commit run ≈ 52 GPU min.
- Submitting it needs the user's OK; natural trigger is ab30 (59592363) holding ≥ 0.531.

### 2026-12-09 10:20 UTC — GLACIER checkpoint choice (Molecule-2's k7 / seed rows)
- Deployed ft.pt = val-best at step 6000 (in-run val MRR 0.987; 0.982-0.987 after). The in-run val (250 mols, base 0.968) is saturated and can't pick a checkpoint. The Kaggle run kept only the val-best file.
- Molecule-2 on e180 (paired bootstrap vs ft): k7last (step 20k, 7 decoys, contrastive 1.0) KEEP1 +0.0040 [+0.0015, +0.0071], open +0.0069; s1last +0.0025; val-best checkpoints null; ensembles add nothing over k7last. About 1.5 of 391 molecules, below public resolution (one public swap ≈ 0.004).
- Plan: no standalone LB probe. Offer k7last as a fold-in for the final-pick kernel (dataset version + push, user OK). Box C: full (0 B); Molecule-2 stopped box training.

### 2026-12-09 12:55 UTC — k7last folded into the final-pick kernel (user OK)
- New private dataset oppenheimer6th/casmi26-glacier-k7last: Molecule-2's k7 run, step-20k checkpoint, saved as glacier_timstof.pt (sha256 5dc3e8c9d05a93f9…), plus its log.jsonl.
- kaggle/submissions/s531_ab30_k7 = ab30 (arm a cap 15 + arm b cap 30, floor 1.5) with casmi26-glacier-timstof replaced by casmi26-glacier-k7last (the cell rglobs glacier_timstof.pt; only one copy is mounted). Prerun only: scripts/kaggle/ab30k7_prerun.sh; gate also requires the FT path to be the k7last dataset.
- a30b30 v1 READY (would fire 1 on the visible). Not submitted.

### 2026-12-09 (Molecule-2): training-free fragmentation score adds to the e160 fusion on both leak-free beds
- **Scorer** (`src/analysis/e180_frag.py`, RDKit + numpy only, no training data, so no leak on any panel). MetFrag-style:
  - every connected fragment reachable by cutting <= 3 bonds; cost k = bonds crossing the fragment boundary;
  - ion = neutral fragment + j H +- proton, |j| <= k;
  - peaks below precursor, >= 0.5% of max, top 60, weight sqrt(I), tolerance 10 ppm + 2 mDa;
  - `pen` = sum w 0.5^(k-1) / sum w, averaged over the molecule's spectra.
- **e180** (`src/analysis/e180_frag_eval.py`; the 0.531 e160 replica, ft GLACIER, rank 1 kept, 391 mols):
  - alone in-group 0.573 (base 0.601, GL ft 0.800, ICE 0.703, chance 0.178); Spearman with GL / ICE / V10 0.58 / 0.62 / 0.56;
  - as a 7th member: lam .25 +0.0036 [+0.0014, +0.0061]; .5 +0.0069 [+0.0036, +0.0104]; .75 +0.0114; 1.0 +0.0127
    [+0.0077, +0.0183]; flat to 3.0.
- **Null control** (`e180_frag_null.py`: random peaks, same count and intensities): in-group 0.153 (below chance); fused
  -0.0003 / +0.0009 / -0.0048 at .25 / .5 / 1.0, -0.06 at 3.0. The gain is spectral, not a structural prior.
- **NPs** (`src/analysis/np_frag_bed.py`: 240 held-out NPs of the obscure panel, top 25 by fold-safe FPNet + channel
  prior, train spectra; fair because frag is untrained, but no GLACIER/ICE here since both saw train):
  - KEEP1: lam .25 +0.0059 [+0.0002, +0.0113]; .5 +0.0084 [+0.0011, +0.0153]; 1.0 +0.0038 (CI spans 0); 1.5 -0.002;
  - open: .5 +0.030 [+0.013, +0.048];
  - negative mode (n 50) .5 KEEP1 +0.017.
  - NPs want a lower weight than e180; lam 0.5 is positive with a CI above 0 on both beds.
- Arm b: a frag-agreement filter changes nothing (arm b is already 0 wrong at caps 15/30).
- Cost: 0.014 s/candidate on e180, 0.12 s mean / 0.41 s p95 on NPs (up to 70 bonds), ~5 min for 10k candidates on 4 vCPUs.
- **Candidate change** (Molecule-1's kernel, needs the user's OK): in the e160 cell add `_frag_out` (pen, cut 3, [M+H]+ /
  [M-H]- spectra only, others unscored) as a 7th member with lam 0.5. The code is pure RDKit; no new dataset.
  - Expected: e180 +0.007, about 0.9 molecule on public, below LB resolution.
  - Leak-free on two different chemistries, and decorrelated from the learned simulators.

### 2026-12-09 13:05 UTC — fragmentation score wired as a 7th e160 member (prerun only)
- Molecule-2's training-free MetFrag-style score (src/analysis/e180_frag.py, 'pen', 3 cuts): e160 fusion + λ .5, rank 1 kept: e180 +0.0069 [+0.0036, +0.0104]; held-out NPs +0.0084 [+0.0011, +0.0153]; random-peak null ≈ 0. Below public resolution (~0.9 molecule), but leak-free on two chemistries.
- kaggle/patches/frag_patch/{frag_defs,frag_step}.py, applied by scripts/build/make_frag_variant.py to the packed cell 37: top-level defs (fork-Pool safe), a scoring step before step 6 (ranks 2-25 of the fused lists, [M+H]+ / [M-H]- only, budget min(900 s, 0.3 × (time left − 40 min)), rerun failure → empty = 0.531 fusion), then `_frag_out[mid]` appended as a 7th member with λ 0.5 in every branch where it scored.
- Local checks: ported scorer = Molecule-2's scores exactly (200 cands, max |Δ| 0); the step exec'd at top level with a fork Pool scored 120 e180 molecules in 7.3 s, max |Δ| 0.
- kaggle/submissions/s531_ab30_k7_frag = ab30-k7 + this. Prerun (scripts/kaggle/ab30k7frag_prerun.sh) gates also on `[FRAG] ... "frag_status": "ok"`. Not submitted.

### 2026-12-09 13:40 UTC — ab30-k7-frag submit armed (user OK, given here and in Molecule-2's session)
- scripts/kaggle/ab30k7frag_submit.sh submits v1 once ab30k7frag_prerun.sh logs READY (k7last ckpt, GLACIER scored, LOTUS clean, arm b + with_a, `[FRAG]` ok).
- Incident: the first start's READY grep still pointed at `[ftgl-ab30]` (the sed copy didn't rewrite the escaped pattern), so it matched ab30's old READY and tried to submit while the kernel was still RUNNING. Kaggle rejected it (400), no submission was created, and the script was killed before any retry. Pattern fixed to `[ab30-k7-frag]` and restarted. Lesson: grep the copied script for the old tag before starting a submit chain.

### 2026-12-09 15:52 UTC — ab30-k7-frag submitted: 59609684
- Both prerun scripts (ab30-k7, ab30-k7-frag) logged NOT READY at 21:19 IST with an empty n_gl_scored: their log download never succeeded in 12 tries (likely API rate limiting while several pollers ran). Downloaded by hand, both logs pass every check.
  - ab30-k7: k7last ckpt path, n_gl_scored 11, LOTUS clean, arm b with_a true, would fire 1.
  - ab30-k7-frag: same, plus `[FRAG] frag_status ok, 12 jobs, 12 scored, 4.8 s`, n_frag_fused 12.
- Submitted ab30-k7-frag v1 by hand after the hand-checked gate (user OK): **59609684**.
- Scoring pending: 59592363 (ab30), 59609684 (ab30-k7-frag). ab30-k7 and a30b30 are READY, not submitted.

### 2026-12-09 16:03 UTC — ab30 = 0.531
- 59592363 (arm a cap 15 + arm b cap 30, floor 1.5; ft GLACIER) = **0.531**, same as arm a alone. Arm b's extra swaps are net zero on the public ~133 (each swap ±0.004), consistent with b15-alone = 0.527 = parent. No public evidence for or against arm b; e180 still says it's clean.
- Pending: 59609684 (ab30-k7-frag).

## 2026-12-09 — ab30-k7-frag = 0.531 (59609684)

ab30 + k7last GLACIER + training-free fragmentation score (7th e160 member, λ 0.5) scored **0.531** public, same as ab30 and the plain 0.531.
Neither the k7last swap nor the frag member moved a public rank-1 by a net swap (granularity ±0.0038). Final-pick choice rests on leak-free e180/NP evidence.

## 2026-12-10 00:00 UTC — final picks marked (user OK)
- 59609684 casmi26-s531-ab30-k7-frag v1 (0.531): leak-free gains from arm b (0 wrong on e180), k7last (+0.004 e180) and frag (+0.007 e180, +0.008 NPs).
- 59559862 casmi26-repro-0531 v2 (0.531): plain public-0.531 hedge.
- Kaggle shows 2/2 selected. Change before 2026-12-14 23:59 UTC if a better candidate lands.

### 2026-12-10 — box back; arm c (frag-aware rank-1 swap) is arm b past its cap, nothing new
- Box: RTX 5080 idle, WSL 31 GB RAM, but C: has 3.9 GB free (WSL vhdx on C:), so box runs must stay under ~3 GB of new writes.
- `src/analysis/e180_armc.py`: in the leader's same-formula group, fused = z(base) + CUR·z(ICE, GL k7last, V10, V9, CP, V11) + 0.5 z(frag pen), rank 1 open, arm b top 30 excluded. 41 fires, 24 right, 0 wrong, net d_rr +12.95 (+0.033 on 391). Adding GL & ICE, frag, or ≥3/4-neural filters changes nothing (same 41). 39 of the 41 are arm b fires past cap 30; only 2 are new. So arm c is just a larger arm b cap.
- Arm b on e180 by fused floor: 0 → 173 fires / 2 wrong; 0.5 → 141 / 0; 1.5 → 96 / 0; 3.0 → 35 / 0. e180 fires on 44% of lists because its FPNet leaders are weak (36% right). On the 12 visible test lists arm b fired once at floor 1.5, and public b15 / ab30 netted ~0 swaps, so test leaders are much stronger and e180 can't set the cap or floor.
- Tables: data/val/e180_armc.csv, e180_armc_rows.csv. No kernel change.

### 2026-12-10 (Molecule-2): frag scorer variants: shipped setting is on a plateau
- `src/analysis/frag_variants.py`: 5 fixed variants vs the shipped pen (lam .5, rank 1 kept), on both leak-free beds.
  Shipped `ref` reproduces e180 +0.0069 and NP +0.0084.
- Change vs ref, e180 / NP:
  - tight tolerance 5 ppm + 1 mDa: -0.0004 / -0.0002;
  - penalty 0.3^(k-1): +0.0010 [+0.0001, +0.0021] / +0.0006 (CI spans 0);
  - penalty 0.7: +0.0010 / -0.0021 [-0.0044, -0.0001];
  - raw-intensity weight: -0.0002 / -0.0007;
  - H shifts |j| <= 1: +0.0012 / +0.0006 (both CIs span 0).
- No variant is clearly better on both beds. Keep the shipped scorer; no kernel change.
- Box: k7_40k (k7 recipe, 40k steps, last-only checkpoints) started 06:26 UTC, ETA ~12:30 UTC.

### 2026-12-12 (Molecule-2): k7 at 40k steps: null vs k7last; pick 1 unchanged
- Box run k7_40k: k7 recipe (seed 2, k 7, contr 1.0), 40k steps, LR annealed to 0.1x at the end. In-run val peaked at
  0.985 (step 8k); last 0.982.
- e180 vs k7last (paired, 391 mols; `REF=k7last python -m src.analysis.e180_gl_ens`):
  - in-group 0.819 vs 0.802 (+0.017, [-0.003, +0.037]);
  - KEEP1 .65: 0.5417, -0.0006 [-0.0029, +0.0017];
  - open .65: +0.0070 [+0.0001, +0.0150];
  - mean of the two checkpoints: KEEP1 +0.0002.
- Longer training sharpens in-group ranking, but that does not reach the deployed KEEP1 metric. No fold-in.
  k7last vs ft still holds: +0.0040 [+0.0015, +0.0070].
- Box housekeeping: a "/sc once /st 23:59" schtasks trigger fired again at 23:59 IST (18:29 UTC). That explains the
  doubled k7_40k start and the Dec 9 stray e180 runs. All three casmi_* tasks are deleted. C: has 3.5 GB free; prep
  cache removed. Checkpoint: data/eval_e180/gl_ckpt/k7_40klast.pt (laptop only).
