"""Virtual NP tier (ishankarnick/casmi26-vt0 + vtlp): 47.7M one-step derivatives of NP parents.

Arrays (mass-sorted): vt_mass, vt_off/vt_smiles (SMILES bytes), vt_npar (parents generating it),
vt_pc (already in PubChem), vt_tfmask (bitmask over 45 transformations, vt_tf_names.json),
vt_lp_{e1,g1,j1} (plausibility priors).

python -m src.vt coverage v2np v2f0   # how often a V2 answer is in the VT window (class-3 ceiling)
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

VT = Path(os.environ.get('CASMI_VT_DIR', 'data/external/ishankarnick__casmi26-vt0'))
VTLP = Path(os.environ.get('CASMI_VTLP_DIR', 'data/external/ishankarnick__casmi26-vtlp'))
PPM = 10.0


class VTTier:
    def __init__(self):
        L = lambda p, f: np.load(p / f, mmap_mode='r')
        self.mass, self.off, self.smi = L(VT, 'vt_mass.npy'), L(VT, 'vt_off.npy'), L(VT, 'vt_smiles.npy')
        self.npar, self.pc, self.tf = L(VT, 'vt_npar.npy'), L(VT, 'vt_pc.npy'), L(VT, 'vt_tfmask.npy')
        self.lp = {k: L(VTLP, f'vt_lp_{k}.npy') for k in ('e1', 'g1', 'j1') if (VTLP / f'vt_lp_{k}.npy').exists()}
        self.tf_names = json.load(open(VT / 'vt_tf_names.json'))

    def window(self, M, ppm=PPM):
        a, b = np.searchsorted(self.mass, [M * (1 - ppm * 1e-6), M * (1 + ppm * 1e-6)])
        if b <= a:
            return pd.DataFrame()
        off = np.asarray(self.off[a:b + 1])
        raw = bytes(self.smi[off[0]:off[-1]])
        o = off - off[0]
        d = pd.DataFrame({'smiles': [raw[o[i]:o[i + 1]].decode() for i in range(b - a)],
                          'mass': np.asarray(self.mass[a:b], float),
                          'vt_npar': np.asarray(self.npar[a:b], np.float32),
                          'vt_pc': np.asarray(self.pc[a:b], np.int8),
                          'vt_tf': np.asarray(self.tf[a:b])})
        for k, arr in self.lp.items():
            d[f'vt_lp_{k}'] = np.asarray(arr[a:b], np.float32)
        return d


def _ik14(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(Chem.MolToInchiKey(m)[:14] if m is not None else '')
    return out


def coverage(name, procs=4):
    t = time.time()
    q = pd.read_parquet(f'data/val/{name}_queries.parquet')
    mols = q.groupby('molecule_id').agg(M=('M', 'median'), ans=('inchikey14', 'first'))
    vt = VTTier()
    wins = [vt.window(M) for M in mols.M]
    sizes = np.array([len(w) for w in wins])
    with Pool(procs) as p:
        iks = p.map(_ik14, [w.smiles.tolist() if len(w) else [] for w in wins], chunksize=4)
    hit, hit_novel = [], []
    for w, ik, a in zip(wins, iks, mols.ans):
        m = np.array(ik) == a
        hit.append(m.any())
        hit_novel.append(bool(m.any() and (w.vt_pc.to_numpy()[m] == 0).any()))
    hit = np.array(hit)
    print(f'== {name}: {len(mols)} molecules, VT window size median {np.median(sizes):.0f} p90 {np.quantile(sizes, .9):.0f}; '
          f'answer in VT {hit.mean():.3f} (as a non-PubChem VT entry {np.mean(hit_novel):.3f}) {time.time() - t:.0f}s')
    if 'ingest_lib' in q:
        lib = q.drop_duplicates('molecule_id').set_index('molecule_id').ingest_lib.reindex(mols.index)
        print('   by library:', pd.Series(hit, index=mols.index).groupby(lib.to_numpy()).mean().round(3).to_dict())


if __name__ == '__main__':
    cmd, *names = sys.argv[1:]
    for n in names:
        coverage(n)
