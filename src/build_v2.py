"""Build V2 ("known structure, no reference spectrum") validation sets.

Two query sets, each with its own library mask (rows allowed as reference spectra):
  v2np : the 250 enveda-np-examples molecules (timsTOF, test pipeline). Library = train minus every
         spectrum of their identity groups (any library).
  v2f0 : NP-ish molecules from fold_identity == 0 (non enveda-180 libs, plus a timsTOF enveda-180
         slice). Library = train rows with fold_identity != 0. Bigger, for tuning/training rerankers.

Outputs in data/val/:  {name}_queries.parquet (row, molecule_id, answer, ...), {name}_libmask.npy
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.chem import ADDUCT_SHIFT, TEST_ADDUCTS, canon_ik14

FOLDS = 'data/external/dmitriigluzdov__casmi26-identity-disjoint-validation-folds/spectra_folds.parquet'
OUT = 'data/val'
MAX_SPEC = 4          # query spectra per molecule (test median is 3)
N_F0_OTHER = 1200     # fold-0 molecules from non-Enveda libraries
N_F0_E180 = 300       # fold-0 molecules from enveda-180 (timsTOF, drug-like)
SEED = 0


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_parquet('data/interim/train_meta.parquet')
    folds = pd.read_parquet(FOLDS)
    assert len(folds) == len(meta) and (folds.row.to_numpy() == np.arange(len(meta))).all()
    assert (folds.inchikey14.astype(str).to_numpy() == meta.inchikey14.astype(str).to_numpy()).all()
    meta['group'] = folds.identity_group.to_numpy()
    meta['fold'] = folds.fold_identity.to_numpy()
    meta['fold_scaf'] = folds.fold_scaffold.to_numpy()
    st = pd.read_parquet('data/interim/structures.parquet').set_index('inchikey14')
    ok = meta.adduct.isin(TEST_ADDUCTS) & meta.precursor_error_ppm.abs().lt(10)
    meta['M'] = meta.precursor_mz - meta.adduct.astype(str).map(ADDUCT_SHIFT).astype(float)
    rng = np.random.default_rng(SEED)

    def finish(q, name, libmask):
        q = q.copy()
        q['row'] = q.index.to_numpy()
        q['molecule_id'] = 'g' + q.group.astype(str)
        q['answer_smiles'] = q.inchikey14.astype(str).map(st.smiles)
        ans = q.drop_duplicates('molecule_id')[['molecule_id', 'answer_smiles']]
        ans['answer_ik14'] = ans.answer_smiles.map(canon_ik14)
        q = q.merge(ans[['molecule_id', 'answer_ik14']], on='molecule_id')
        # keep up to MAX_SPEC spectra per molecule: prefer timsTOF, then most peaks
        q['tims'] = q.instrument_type.astype(str).eq('timsTOF')
        q = (q.sort_values(['molecule_id', 'tims', 'num_peaks'], ascending=[True, False, False])
               .groupby('molecule_id').head(MAX_SPEC).reset_index(drop=True))
        cols = ['row', 'molecule_id', 'group', 'fold', 'fold_scaf', 'ingest_lib', 'inchikey14', 'answer_smiles',
                'answer_ik14', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz', 'M', 'num_peaks']
        q[cols].to_parquet(f'{OUT}/{name}_queries.parquet', index=False)
        np.save(f'{OUT}/{name}_libmask.npy', libmask)
        print(f'{name}: {q.molecule_id.nunique()} molecules, {len(q)} spectra, library rows {libmask.sum():,} '
              f'({(~libmask).sum():,} removed)')
        print('  libs:', q.drop_duplicates('molecule_id').ingest_lib.value_counts().head(8).to_dict())
        print('  adducts:', q.adduct.value_counts().head(6).to_dict())

    # ---- v2np
    npq = meta[ok & meta.ingest_lib.eq('enveda-np-examples')]
    held = set(npq.group)
    finish(npq, 'v2np', ~meta.group.isin(held).to_numpy())

    # ---- v2f0
    f0 = meta[ok & meta.fold.eq(0)]
    other = f0[~f0.ingest_lib.isin(['enveda-180', 'enveda-np-examples'])]
    e180 = f0[f0.ingest_lib.eq('enveda-180')]
    g_other = rng.choice(other.group.unique(), N_F0_OTHER, replace=False)
    g_e180 = rng.choice(np.setdiff1d(e180.group.unique(), g_other), N_F0_E180, replace=False)
    q = pd.concat([other[other.group.isin(g_other)], e180[e180.group.isin(g_e180)]])
    q = q[q.M.between(150, 1200)]
    finish(q, 'v2f0', (meta.fold != 0).to_numpy())


if __name__ == '__main__':
    main()
