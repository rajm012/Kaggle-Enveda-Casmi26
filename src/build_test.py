"""Test queries in the same layout as the V2 query files, so the candidate / formula / fingerprint /
rerank stages run unchanged on the test set.

python -m src.build_test [path/to/test.parquet] -> data/val/test_queries.parquet
(row = index into data/interim/test_spec.npz; no answer columns)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.chem import neutral_mass


def main(path='data/raw/test.parquet'):
    t = pd.read_parquet(path, columns=['molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'instrument_type',
                                       'precursor_mz', 'collision_energy_ev'])
    q = pd.DataFrame({
        'row': np.arange(len(t)),
        'molecule_id': t.molecule_id.astype(str),
        'spectrum_id': t.spectrum_id,
        'adduct': t.adduct.astype(str),
        'ionization_mode': t.ionization_mode.astype(str),
        'instrument_type': t.instrument_type.astype(str),
        'precursor_mz': t.precursor_mz.astype(float),
        'ce': [float(np.mean(x)) if x is not None and len(x) else np.nan for x in t.collision_energy_ev],
    })
    q['M'] = [neutral_mass(p, a) for p, a in zip(q.precursor_mz, q.adduct)]
    bad = q.M.isna()
    if bad.any():
        print(f'  warning: {bad.sum()} spectra with unknown adduct dropped: {q.adduct[bad].unique()[:5]}')
        q = q[~bad]
    q.to_parquet('data/val/test_queries.parquet', index=False)
    print(f'test: {q.molecule_id.nunique()} molecules, {len(q)} spectra')


if __name__ == '__main__':
    main(*sys.argv[1:])
