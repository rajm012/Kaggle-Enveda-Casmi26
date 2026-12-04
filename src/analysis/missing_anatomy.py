"""Why does the public pipeline miss 151 of 250 Enveda examples once their structure leaves the candidate pool?

For each panel molecule (structure_removed_from_pool scenario): was it recovered (answer anywhere in the main list),
is the structure inside the 47.7M virtual natural-product tier (casmi26-vt0, one-step derivatives of pool
structures) and through which transformations, and how close is its nearest *other* pool structure (Morgan r2
Tanimoto) with which formula difference. Reads only mass-sorted arrays (mmap) and computes ~1M fingerprints.

python -m src.analysis.missing_anatomy   -> data/val/missing_anatomy.parquet
"""
from __future__ import annotations

import glob
import json
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
VT = 'data/external/ishankarnick__casmi26-vt0'
PANEL = 'data/external/dmitriigluzdov__casmi26-natural-product-panel-benchmark/main_candidates.parquet'
POOL = glob.glob('data/external/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/**/casmi26-v2-pool/pool_meta.parquet',
                 recursive=True)[0]
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def ik14(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def formula(smi):
    m = Chem.MolFromSmiles(smi)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else ''


def fdelta(a, b):
    import re
    def cnt(f):
        c = Counter()
        for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
            c[e] += int(n or 1)
        return c
    ca, cb = cnt(a), cnt(b)
    d = {e: ca[e] - cb[e] for e in set(ca) | set(cb) if ca[e] != cb[e]}
    return ' '.join(f'{e}{v:+d}' for e, v in sorted(d.items())) or '0'


def main():
    ans = pd.read_csv('data/replay/answers.csv')
    m = pd.read_parquet(PANEL, columns=['scenario', 'molecule', 'is_truth'])
    m = m[m.scenario.astype(str) == 'structure_removed_from_pool']
    rec = set(m.loc[m.is_truth, 'molecule'].astype(str))
    names = json.load(open(f'{VT}/vt_tf_names.json'))
    vmass = np.load(f'{VT}/vt_mass.npy', mmap_mode='r')
    voff = np.load(f'{VT}/vt_off.npy', mmap_mode='r')
    vsmi = np.load(f'{VT}/vt_smiles.npy', mmap_mode='r')
    vmask = np.load(f'{VT}/vt_tfmask.npy', mmap_mode='r')
    vnpar = np.load(f'{VT}/vt_npar.npy', mmap_mode='r')

    pool = pd.read_parquet(POOL, columns=['key', 'smiles', 'src'])
    pool['ik14'] = pool.key.str[:14]
    print(f'fingerprinting {len(pool):,} pool structures ...', flush=True)
    fps, keep = [], []
    for i, s in enumerate(pool.smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            fps.append(GEN.GetFingerprint(mol)); keep.append(i)
    pool = pool.iloc[keep].reset_index(drop=True)

    rows = []
    for a in ans.itertuples():
        mol = Chem.MolFromSmiles(a.normalized_smiles)
        if mol is None:
            continue
        M = rdMolDescriptors.CalcExactMolWt(mol)
        lo = int(np.searchsorted(vmass, M - M * 3e-6)); hi = int(np.searchsorted(vmass, M + M * 3e-6, 'right'))
        hit_tf, hit_np = [], 0
        for r in range(lo, hi):
            s = bytes(vsmi[voff[r]:voff[r + 1]]).decode()
            if ik14(s) == a.inchikey14:
                bits = int(vmask[r])
                hit_tf = [names[b] for b in range(len(names)) if bits >> b & 1]
                hit_np = int(vnpar[r])
                break
        sims = np.array(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(mol), fps))
        sims[(pool.ik14 == a.inchikey14).to_numpy()] = -1          # the answer itself is removed in this scenario
        j = int(sims.argmax())
        f_ans, f_nn = formula(a.normalized_smiles), formula(pool.smiles[j])
        rows.append(dict(molecule=a.inchikey14, recovered=a.inchikey14 in rec, vt_window=hi - lo, in_vt=bool(hit_tf),
                         vt_tf=';'.join(hit_tf), vt_parents=hit_np, nn_sim=float(sims[j]), nn_src=pool.src[j],
                         nn_delta=fdelta(f_ans, f_nn), same_formula_nn=f_ans == f_nn, mass=M, formula=f_ans,
                         nn_smiles=pool.smiles[j], smiles=a.normalized_smiles))
    d = pd.DataFrame(rows)
    d.to_parquet('data/val/missing_anatomy.parquet', index=False)
    report(d)


def report(d):
    print(f'\n{len(d)} molecules: recovered {d.recovered.sum()}, missed {(~d.recovered).sum()}')
    print(pd.crosstab(d.recovered, d.in_vt, margins=True).rename_axis(index='recovered', columns='in VT tier'))
    d['nn_bin'] = pd.cut(d.nn_sim, [-1, 0.4, 0.55, 0.7, 0.85, 1.0])
    print('\nnearest other pool structure (Morgan r2 Tanimoto):')
    print(pd.crosstab(d.nn_bin, d.recovered, margins=True))
    miss = d[~d.recovered]
    print('\nmissed and IN the VT tier (generatable, lost in ranking):', int(miss.in_vt.sum()))
    print(Counter(t for s in miss.loc[miss.in_vt, 'vt_tf'] for t in s.split(';') if t).most_common(12))
    print('\nmissed, NOT in VT, nearest neighbour >= 0.7: formula deltas')
    print(miss[(~miss.in_vt) & (miss.nn_sim >= 0.7)].nn_delta.value_counts().head(20).to_string())
    print('\nmissed, NOT in VT: same formula as nearest neighbour (isomer) share',
          round(miss[~miss.in_vt].same_formula_nn.mean(), 3))


if __name__ == '__main__':
    main()
