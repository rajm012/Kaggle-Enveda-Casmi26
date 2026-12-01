"""Unified candidate-structure pools (class 2/3 retrieval).

Small pools are loaded into one DataFrame [inchikey14, smiles, mass, src_*]. The PubChem tier
(~106M structures) stays as memory-mapped arrays and is queried by mass window.
Never unpickle *.pkl from data/external (untrusted).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EXT = Path('data/external')
SMALL = {
    'coconut': ('prvsiyan__coconut-casmi26-candidates/coco_candidates.parquet', 'inchikey14', 'smiles', 'monoisotopic_mass'),
    'lotus': ('qwertykeypadapple__casmi26-lotus-candidates/candidates_lotus.parquet', 'inchikey14', 'smiles', 'monoisotopic_mass'),
    'chebi_lmsd': ('prvsiyan__chebi-lipidmaps-casmi26/bio_candidates.parquet', 'inchikey14', 'smiles', 'monoisotopic_mass'),
    'pubchemlite': ('xjoannax88__casmi-pubchemlite-candidates/pubchemlite_structures.parquet', 'key', 'smiles', 'exact_mass'),
}


def load_small_pools() -> pd.DataFrame:
    parts = []
    for name, (rel, ik, smi, mass) in SMALL.items():
        p = EXT / rel
        if not p.exists():
            print('missing pool', name); continue
        d = pd.read_parquet(p, columns=[ik, smi, mass]).rename(columns={ik: 'inchikey14', smi: 'smiles', mass: 'mass'})
        d['src'] = name
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    flags = pd.crosstab(d.inchikey14, d.src).clip(upper=1).astype(bool).add_prefix('src_')
    first = d.drop_duplicates('inchikey14').set_index('inchikey14')[['smiles', 'mass']]
    out = first.join(flags).reset_index().sort_values('mass', ignore_index=True)
    return out


class PubChemTier:
    """Mass-sorted PubChem tier arrays from casmi26-pubchem-popularity-prior (memmapped)."""

    def __init__(self, root=EXT / 'dmitriigluzdov__casmi26-pubchem-popularity-prior'):
        t = root / 'casmi26-pubchem-tier'
        self.mass = np.load(t / 'pc_mass.npy', mmap_mode='r')
        self.off = np.load(t / 'pc_off.npy', mmap_mode='r')
        self.smi = np.load(t / 'pc_smiles.npy', mmap_mode='r')
        ik = root / 'pc_ik14.npy'
        self.ik14 = np.load(ik, mmap_mode='r') if ik.exists() else None

    def __len__(self):
        return len(self.mass)

    def window(self, lo, hi):
        a, b = np.searchsorted(self.mass, [lo, hi])
        return a, b

    def smiles(self, i):
        s, e = self.off[i], (self.off[i + 1] if i + 1 < len(self.off) else len(self.smi))
        return bytes(self.smi[s:e]).decode()
