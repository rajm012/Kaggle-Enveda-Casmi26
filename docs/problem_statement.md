# Enveda CASMI 2026: Molecule ID From Mass Spectra

Competition: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
Host: Enveda Therapeutics · Featured **Code** competition · $50,000 (16k / 12k / 9k / 7k / 6k)

## Timeline (all 23:59 UTC)

| Date | Event |
|---|---|
| 2026-09-14 | Start |
| 2026-12-07 | Entry deadline and team-merger deadline (rules already accepted on our account) |
| **2026-12-14** | **Final submission deadline** |

## Task

Given LC-MS/MS spectra of an unknown small molecule (mostly natural products or NP-like compounds), predict its **2D structure as SMILES**.
Each molecule can have several spectra (different collision energies or adducts). Predict **per molecule**, not per spectrum: up to **25 ranked candidate SMILES**.

### Test set (hidden, swapped in at rerun)
- About 1,500 spectra of about 400 molecules, 1–16 spectra per molecule (median 3). The visible `test.parquet` has 1,213 spectra of 400 molecules, **drawn from train**, so it's a format placeholder only.
- All spectra are from a **Bruker timsTOF**. Monoisotopic mass ranges from 157 to 1,159 Da (median 348).
- 10 adducts: `[M+H]+ [M+NH4]+ [M-H2O+H]+ [M-2H2O+H]+ [M+Na]+ [M+K]+ [M-H]- [M-H2O-H]- [M+CH2O2-H]- [M+Cl]-`
- Novelty classes (the mix is hidden):
  1. **In public spectral libraries.** Solvable by spectral library search.
  2. **Known structure, no public spectra.** In PubChem or COCONUT, so it needs **database retrieval** with spectrum-to-structure scoring.
  3. **Novel.** Not in PubChem, so it needs **de novo** generation or analog derivation (for example the public "virtual NP" tier of one-step derivatives).
- Minimal cleaning only: precursor-inconsistent spectra and spectra with base peak below 1,000 counts were dropped, and peaks above precursor + 2 Da were removed.

## Metric: MRR@25

`MRR@25 = (1/U) Σ_u 1/rank_u`, where rank_u is the position of the first correct candidate. A molecule with no correct candidate in its top 25 scores 0.

**Matching:** both the prediction and the answer go through RDKit (pinned **2026.03.3**) tautomer canonicalization, then the **first InChIKey block (InChIKey14)** is compared. So stereochemistry and tautomer form do **not** matter, and we should dedupe candidates by InChIKey14 to avoid wasting slots.

Rank 1 scores 1.0, rank 2 scores 0.5, rank 3 scores 0.33. **Moving the correct answer from rank 2 to rank 1 is worth as much as finding a molecule at rank 2 from nothing.** Reranking the top few is very high leverage.

## Submission format

`submission.csv` with columns `molecule_id,smiles`. `smiles` holds up to 25 SMILES separated by `;`, best first. Every `molecule_id` must appear exactly once, with no nulls and no more than 25 guesses.

## Code-competition constraints
- Submissions must come from Kaggle Notebooks: CPU or GPU, **≤ 9 h runtime**, **internet off**.
- Freely and publicly available external data and pretrained models are allowed (they must be attached as Kaggle datasets).
- 5 submissions/day, 2 final selections. Team size up to 5.
- Winner license is MIT. Open-source code used must be under an OSI license that allows commercial use.
- Data license is CC BY-NC 4.0. Don't redistribute the competition data.

## Training data (`train.parquet`, 2.54M spectra, 275,810 unique InChIKey14)

| ingest_lib | spectra | structures | notes |
|---|---|---|---|
| enveda-180 | 1,153,785 | 182,941 | **Same timsTOF as test**, but drug-like synthetic chemistry. Median 138 peaks. |
| pluskal_ms2 (MSnLib) | 527,581 | 46,821 | Orbitrap, NCE |
| riken | 347,171 | 15,892 | plant metabolites |
| gnps | 220,849 | 45,750 | largest NP reference set, heterogeneous |
| massbank | 101,727 | 9,180 | |
| mona | 92,416 | 11,681 | |
| spectraverse | 50,933 | 9,631 | |
| msdial | 40,765 | 9,127 | |
| drug_plus | 2,545 | 2,539 | no CE metadata |
| **enveda-np-examples** | 1,184 | 250 | **Closest proxy to test**: NPs on the same instrument and pipeline. Use as a validation set. |
| masaryk | 652 | 416 | |

Columns: test columns plus `normalized_smiles` (the label), `inchikey`, `inchikey14`, `molecular_formula`, `ingest_lib`, `adduct_orig`, `precursor_error_ppm` (label-quality signal), `num_peaks`.
Use `collision_energy_ev` (already harmonised to the test convention). 85.7% of train rows use one of the 10 test adducts.

## Suggested external resources (from the data page)
SIRIUS / MIST-CF (formula annotation), matchms, GNPS suspect annotations, MassIVE / GeMS / DreaMS (pretraining and embeddings), FragHub, PubChem / COCONUT (candidate databases). Public notebooks also use ICEBERG 2.1 and GLACIER forward-spectrum models (coleygroup ms-pred).

## State of the board (2026-12-01)
- Leader: **0.573**. Gold line: about **0.529** (rank 22). A large block of teams sits at 0.535–0.537. 6,434 teams.
- Best public notebooks: **0.514–0.515**. They are all forks of one stacked pipeline:
  candidate retrieval (spectral library plus PubChem/COCONUT-derived pool), two or three neural spectrum-to-structure scorers, a 47.7M "virtual NP" one-step-derivative tier, in-test molecular networking, adduct, NP-likeness and biosynthetic priors, and ICEBERG/GLACIER forward-model isomer reranking.
- The public pipeline gains mostly come from hand-tuned rule cascades ("78 one-knob arms, best +0.006").
