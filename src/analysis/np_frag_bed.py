"""NP check for the training-free fragmentation score: 240 held-out natural products (obscure panel).

Bed: data/eval_obscure/obscure_eval (fold-safe FPNet fold0 never trained on these molecules). Lists = top 25 by the
PubChem channel score S = z(fp) + 0.15 * (pop + np + 0.5 ln(1+LOTUS) + 0.5 syn) over each molecule's full PubChem
window. SMILES from the PubChem tier arrays (np.load, no pickle); spectra = the molecule's train spectra of the panel
polarity (up to 8). The fragmenter has no training data, so train spectra are fair here; no learned simulator is
(GLACIER / ICEBERG saw train), so this bed measures frag on NPs against fingerprint + documentation only.

Fusion as e180_glacier.fuse: same-formula groups of the top 25 re-sorted by z(base S) + lam z(frag); KEEP1 / open.

.venv/bin/python -m src.analysis.np_frag_bed [procs=12]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.analysis import e180_frag as F
from src.analysis.e180_glacier import fuse, rr

E = Path('data/eval_obscure/obscure_eval')
POP = Path('data/external/dmitriigluzdov__casmi26-pubchem-popularity-prior')
KT = Path('data/external/dmitriigluzdov__casmi26-natural-product-knowledge-table')
OUT = Path('data/eval_obscure/np_frag')
PROCS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
PPM = 5


def build():
    c = pd.read_parquet(E / 'candidates.parquet')
    mo = pd.read_parquet(E / 'molecules.parquet').set_index('molecule')
    c['pop'] = c.lsid.astype(float) + c.lpmid.astype(float)
    g = c.groupby('molecule').score
    c['z'] = (c.score - g.transform('mean')) / (g.transform('std') + 1e-6)
    c['S'] = c.z + 0.15 * (c['pop'] + (c.np > 0) + 0.5 * np.log1p(c.lotus_refs.astype(float)) + 0.5 * c.lsyn.astype(float))
    top = c.sort_values(['molecule', 'S'], ascending=[True, False]).groupby('molecule').head(25).copy()
    top['rank'] = top.groupby('molecule').cumcount() + 1
    nps = pd.read_parquet(KT / 'natural_products.parquet', columns=['ik14', 'smiles']).drop_duplicates('ik14').set_index('ik14').smiles
    T = POP / 'casmi26-pubchem-tier'
    mass = np.load(T / 'pc_mass.npy', mmap_mode='r')
    off = np.load(T / 'pc_off.npy', mmap_mode='r')
    sb = np.load(T / 'pc_smiles.npy', mmap_mode='r')
    ik = np.load(POP / 'pc_ik14.npy', mmap_mode='r')
    smi = {}
    for m in top.molecule.unique():
        t = nps.get(m)
        if t is None:
            continue
        M = ExactMolWt(Chem.MolFromSmiles(t))
        lo = int(np.searchsorted(mass, M * (1 - PPM * 1e-6), 'left'))
        hi = int(np.searchsorted(mass, M * (1 + PPM * 1e-6), 'right'))
        want = set(top.ik14[top.molecule == m])
        kk = np.asarray(ik[lo:hi]).astype('U14')
        for r, k in zip(range(lo, hi), kk):
            if k in want and (m, k) not in smi:
                smi[(m, k)] = bytes(sb[off[r]:off[r + 1]]).decode()
    top['smiles'] = [smi.get((m, k)) for m, k in zip(top.molecule, top.ik14)]
    top['formula'] = [CalcMolFormula(Chem.MolFromSmiles(s)) if s and Chem.MolFromSmiles(s) else '' for s in top.smiles]
    top['mode'] = top.molecule.map(mo['mode'])
    want = set(top.molecule.unique())
    parts = []
    for b in pq.ParquetFile('data/raw/train.parquet').iter_batches(
            batch_size=4096, columns=['inchikey14', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']):
        k = b.column('inchikey14').to_pylist()
        ix = [i for i, x in enumerate(k) if x in want]
        if ix:
            parts.append(b.take(ix).to_pandas())
    sp = pd.concat(parts, ignore_index=True)
    items = []
    for m, g in top.groupby('molecule', sort=False):
        s = sp[(sp.inchikey14 == m) & (sp.ionization_mode == mo.loc[m, 'mode'])].head(8)
        items.append(dict(mid=m, mode=mo.loc[m, 'mode'], cands=[x for x in g.smiles if x],
                          spectra=[dict(mz=list(map(float, a)), it=list(map(float, b)), prec=float(p))
                                   for a, b, p in zip(s.ms2_mzs, s.ms2_normalized_intensities, s.precursor_mz)]))
    return top, items


def work(x):
    ion = F.PROTON if x['mode'] == 'positive' else -F.PROTON
    specs = [p for p in (F.prep(s) for s in x['spectra']) if p is not None]
    out = {}
    for smi in x['cands']:
        fr = F.fragments(smi, 3, ion)
        if fr is None or not specs:
            continue
        sc = [F.score_one(s, fr) for s in specs]
        out[smi] = {k: float(np.mean([d[k] for d in sc])) for k in sc[0]}
    return x['mid'], out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / 'lists.parquet').exists():
        top, items = build()
        top.to_parquet(OUT / 'lists.parquet', index=False)
        json.dump(items, open(OUT / 'in.json', 'w'))
    top = pd.read_parquet(OUT / 'lists.parquet')
    if not (OUT / 'frag_c3.json').exists():
        items = json.load(open(OUT / 'in.json'))
        res = {}
        with Pool(PROCS) as p:
            for mid, o in p.imap_unordered(work, items, chunksize=1):
                res[mid] = o
        var = {}
        for mid, o in res.items():
            for s, d in o.items():
                for k, v in d.items():
                    var.setdefault(k, {}).setdefault(mid, {})[s] = v
        json.dump(var, open(OUT / 'frag_c3.json', 'w'))
    FR = json.load(open(OUT / 'frag_c3.json'))
    top = top.dropna(subset=['smiles']).rename(columns={'S': 'base'}).sort_values(['molecule', 'rank'])
    print('molecules', top.molecule.nunique(), '| truth in top 25', round(top.groupby('molecule').truth.any().mean(), 3),
          '| truth in a same-formula group >= 2:',
          int(sum(((g.formula == g.formula[g.truth].iloc[0]).sum() >= 2) for _, g in top.groupby('molecule') if g.truth.any())))
    rng = np.random.default_rng(0)
    for mode in ('all', 'positive', 'negative'):
        T = top if mode == 'all' else top[top['mode'] == mode]
        mols = list(T.molecule.unique())
        base = np.array([rr(g.reset_index(drop=True), list(range(len(g)))) for _, g in T.groupby('molecule', sort=False)])
        idx = rng.integers(0, len(mols), (2000, len(mols)))
        rows = []
        for v in ('pen', 'frac'):
            for lam in (0.25, 0.5, 1.0, 1.5):
                for k1 in (True, False):
                    per = np.array([rr(g.reset_index(drop=True), fuse(g.reset_index(drop=True), FR[v].get(m, {}), lam, k1))
                                    for m, g in T.groupby('molecule', sort=False)])
                    d = per - base
                    bs = d[idx].mean(1)
                    rows.append(dict(var=v, lam=lam, keep1=k1, mrr=per.mean(), d=d.mean(), lo=np.quantile(bs, .025),
                                     hi=np.quantile(bs, .975), up=int((d > 0).sum()), down=int((d < 0).sum())))
        print(f'\n[{mode}] n {len(mols)}, base MRR {base.mean():.4f}')
        print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
