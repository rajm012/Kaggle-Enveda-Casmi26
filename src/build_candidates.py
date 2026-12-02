"""Candidate sets for validation/test molecules: union of PubChem tier + small pools + train structures
within PPM of the molecule's neutral mass, deduped by (plain) InChIKey14, with prior features.

usage: python -m src.build_candidates v2np [v2f0 ...]
Output: data/val/{name}_cands.parquet  (molecule_id, ik14, smiles, mass, dppm, src flags, priors, is_answer)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PPM = 10.0
# Kaggle: point CASMI_PC_DIR at the popularity-prior dataset (pc_ik14.npy, pc_*.npy) and CASMI_PC_TIER_DIR at the
# folder holding pc_mass.npy / pc_off.npy / pc_smiles.npy.
PC = Path(os.environ.get('CASMI_PC_DIR', 'data/external/dmitriigluzdov__casmi26-pubchem-popularity-prior'))
PC_TIER = Path(os.environ.get('CASMI_PC_TIER_DIR', PC / 'casmi26-pubchem-tier'))
PC_FEATS = ['lsid', 'lpmid', 'lpatent', 'lmesh', 'lsynonyms', 'n_depositors', 'n_vendors', 'src_mask', 'np',
            'lotus_refs', 'formula_isomers']


class Tier:
    def __init__(self):
        t = PC_TIER
        self.mass = np.load(t / 'pc_mass.npy', mmap_mode='r')
        self.off = np.load(t / 'pc_off.npy', mmap_mode='r')
        self.smi = np.load(t / 'pc_smiles.npy', mmap_mode='r')
        self.ik14 = np.load(PC / 'pc_ik14.npy', mmap_mode='r')
        self.f = {k: np.load(PC / f'pc_{k}.npy', mmap_mode='r') for k in PC_FEATS if (PC / f'pc_{k}.npy').exists()}

    def window(self, lo, hi):
        a, b = np.searchsorted(self.mass, [lo, hi])
        if b <= a:
            return pd.DataFrame()
        off = np.asarray(self.off[a:b + 1]) if b < len(self.off) else np.r_[self.off[a:b], len(self.smi)]
        raw = bytes(self.smi[off[0]:off[-1]])
        o = off - off[0]
        smiles = [raw[o[i]:o[i + 1]].decode() for i in range(b - a)]
        ik = self.ik14[a:b]
        ik = [x.decode() if isinstance(x, bytes) else (bytes(x).decode() if not isinstance(x, str) else x) for x in ik]
        d = pd.DataFrame({'ik14': ik, 'smiles': smiles, 'mass': np.asarray(self.mass[a:b], dtype=float)})
        for k, arr in self.f.items():
            d['pc_' + k] = np.asarray(arr[a:b]).astype(np.float32)
        d['in_pubchem'] = True
        return d


def main(names):
    tier = Tier()
    print('tier rows', len(tier.mass), 'ik14 dtype', tier.ik14.dtype, 'smiles dtype', tier.smi.dtype, flush=True)
    pool = pd.read_parquet('data/interim/pool_small.parquet').rename(columns={'inchikey14': 'ik14'})
    st = pd.read_parquet('data/interim/structures.parquet').rename(columns={'inchikey14': 'ik14'})
    st = st[['ik14', 'smiles', 'mass', 'n_spec']].sort_values('mass', ignore_index=True)
    st['in_train'] = True
    for name in names:
        q = pd.read_parquet(f'data/val/{name}_queries.parquet')
        if 'inchikey14' not in q:
            q = q.assign(inchikey14=None)          # test: no answers
        mols = q.groupby('molecule_id').agg(M=('M', 'median'), answer=('inchikey14', 'first'))
        out, t = [], time.time()
        for i, (mid, r) in enumerate(mols.iterrows()):
            lo, hi = r.M * (1 - PPM * 1e-6), r.M * (1 + PPM * 1e-6)
            parts = [tier.window(lo, hi)]
            for src in (pool, st):
                a, b = np.searchsorted(src.mass.to_numpy(), [lo, hi])
                parts.append(src.iloc[a:b])
            d = pd.concat(parts, ignore_index=True)
            if not len(d):
                continue
            flags = [c for c in d.columns if c.startswith(('src_', 'in_'))]
            d[flags] = d[flags].astype('boolean').fillna(False).astype(bool)
            agg = {c: 'max' for c in flags}
            agg.update({c: 'max' for c in d.columns if c.startswith('pc_')})
            agg.update({'smiles': 'first', 'mass': 'first', 'n_spec': 'max'})
            d = d.groupby('ik14', sort=False).agg({k: v for k, v in agg.items() if k in d.columns}).reset_index()
            d['molecule_id'] = mid
            d['dppm'] = (d.mass - r.M) / r.M * 1e6
            d['is_answer'] = d.ik14.eq(r.answer)
            out.append(d)
            if i % 200 == 0:
                print(f'  {name} {i}/{len(mols)} n={len(d)} {time.time()-t:.0f}s', flush=True)
        c = pd.concat(out, ignore_index=True)
        c.to_parquet(f'data/val/{name}_cands.parquet', index=False)
        per = c.groupby('molecule_id')
        hit = per.is_answer.any()
        print(f'== {name}: {len(c):,} candidates, per molecule median {per.size().median():.0f} '
              f'(p90 {per.size().quantile(.9):.0f}); answer coverage {hit.reindex(mols.index, fill_value=False).mean():.3f}')
        for col in ['in_pubchem', 'src_coconut', 'src_lotus', 'src_pubchemlite']:
            if col in c:
                print(f'   answer in {col}: {c[c.is_answer & c[col]].molecule_id.nunique() / len(mols):.3f}')


if __name__ == '__main__':
    main(sys.argv[1:] or ['v2np'])
