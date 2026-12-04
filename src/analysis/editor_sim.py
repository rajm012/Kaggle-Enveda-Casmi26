"""Realistic simulation of a fingerprint-guided, site-exhaustive one-step structure editor (new candidate channel).

Per Enveda example (NP panel, answer removed from the pool):
  1. z = FPNet logits for the molecule (panel_logits.npz: 'ab' public A+B, 'fold0' fold-safe; neither trained on it)
  2. parents = pool structures whose mass is one edit away from the measured neutral mass (+-O, +-CH2, +-H2; 10 ppm)
  3. keep the top-K parents by fp.z, enumerate every placement of the implied edit (src/analysis/edit_recover.py)
  4. rank products by fp.z, and also against the pool's own window at the measured mass (answer removed)
Reports how often the answer is generated, its rank among products, and the MRR if the best products were
inserted at fixed slots 2/4/6 (as the V66AG analog channel does), split by whether the pipeline already recovered it.

python -m src.analysis.editor_sim [--k 10] [--logits ab]
"""
from __future__ import annotations

import argparse
import glob
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from src.analysis.casmi_fp import fp
from src.analysis.edit_recover import EDITS, key

RDLogger.DisableLog('rdApp.*')
POOLF = glob.glob('data/external/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/**/casmi26-v2-pool/pool_meta.parquet',
                  recursive=True)[0]
DELTA = {'+O': 15.9949146, '-O': -15.9949146, '+CH2': 14.0156501, '-CH2': -14.0156501, '-H2': -2.0156501, '+H2': 2.0156501}
G = {}


def init(k, logits):
    pool = pd.read_parquet(POOLF, columns=['key', 'smiles', 'mass', 'train_sid']).sort_values('mass').reset_index(drop=True)
    pool['ik14'] = pool.key.str[:14]
    G.update(pool=pool, mass=pool.mass.to_numpy(), k=k)
    z = np.load('data/external/dmitriigluzdov__casmi26-fold-safe-fpnet/panel_logits.npz', allow_pickle=False)
    G['z'] = dict(zip(z['keys'], z[logits]))


def window(M, ppm=10.0):
    lo = np.searchsorted(G['mass'], M * (1 - ppm * 1e-6)); hi = np.searchsorted(G['mass'], M * (1 + ppm * 1e-6), 'right')
    return G['pool'].iloc[lo:hi]


def score(smiles_or_mols, z):
    out = []
    for s in smiles_or_mols:
        f = fp(s)
        out.append(-np.inf if f is None else float(f @ z))
    return np.array(out)


def run(args):
    mol_key, M = args
    z = G['z'].get(mol_key)
    if z is None:
        return None
    # parents one edit away
    par = []
    for edit, d in DELTA.items():
        w = window(M - d)
        w = w[w.ik14 != mol_key]
        if len(w):
            par.append(w.assign(edit=edit))
    if not par:
        return dict(molecule=mol_key, generated=False, n_products=0)
    par = pd.concat(par)
    par['s'] = score(par.smiles, z)
    par = par.sort_values('s', ascending=False).head(G['k'])
    prods, makers = {}, []
    for p in par.itertuples():
        m = Chem.MolFromSmiles(p.smiles)
        if m is None:
            continue
        for q in EDITS[p.edit](m):
            k = key(q)
            if k == mol_key:
                makers.append(bool(pd.notna(p.train_sid) and p.train_sid >= 0))
            if k and k not in prods:
                prods[k] = q
    pool_w = window(M)
    pool_w = pool_w[pool_w.ik14 != mol_key]                     # answer removed from the pool
    prods = {k: v for k, v in prods.items() if k not in set(pool_w.ik14)}
    pk = list(prods)
    ps = score(list(prods.values()), z) if pk else np.array([])
    gen = mol_key in prods
    r_prod = int((ps > ps[pk.index(mol_key)]).sum()) + 1 if gen else None
    ws = score(pool_w.smiles, z) if len(pool_w) else np.array([])
    r_all = int((ws > ps[pk.index(mol_key)]).sum()) + r_prod if gen else None
    return dict(molecule=mol_key, generated=gen, parent_has_spectra=any(makers) if makers else None, n_parents=len(par), n_products=len(pk), rank_in_products=r_prod,
                rank_vs_pool=r_all, pool_window=len(pool_w))


def main(a):
    anat = pd.read_parquet('data/val/missing_anatomy.parquet')
    panel = pd.read_parquet('data/external/dmitriigluzdov__casmi26-fold-safe-fpnet/panel.parquet',
                            columns=['molecule', 'measured_neutral_mass'])
    jobs = list(panel.itertuples(index=False, name=None))
    with Pool(a.workers, initializer=init, initargs=(a.k, a.logits)) as p:
        res = [r for r in p.imap_unordered(run, jobs, chunksize=2) if r]
    t = pd.DataFrame(res).merge(anat[['molecule', 'recovered', 'nn_sim']], on='molecule', how='left')
    t.to_parquet(f'data/val/editor_sim_{a.logits}_k{a.k}.parquet', index=False)
    slot = {1: 1 / 2, 2: 1 / 4, 3: 1 / 6}
    t['slot_rr'] = t.rank_in_products.map(lambda r: slot.get(r, 0.0) if pd.notna(r) else 0.0)
    for name, g in t.groupby('recovered'):
        print(f'pipeline recovered={name}: n={len(g)}  answer generated {g.generated.mean():.3f}  '
              f'best product {(g.rank_in_products == 1).mean():.3f}  top3 products {(g.rank_in_products <= 3).mean():.3f}  '
              f'median products {g.n_products.median():.0f}  | slots 2/4/6 MRR {g.slot_rr.mean():.3f}  '
              f'| rank 1 vs pool window too {(g.rank_vs_pool == 1).mean():.3f}')
    gen = t[t.generated]
    print('generated answers: producing parent has library spectra (train structure):',
          gen.groupby('recovered').parent_has_spectra.astype(bool).mean().round(3).to_dict())
    miss = t[t.recovered == False]
    print(f'\nmissed molecules: insert best 3 products at slots 2/4/6 -> +{miss.slot_rr.sum():.1f} reciprocal-rank units '
          f'over {len(t)} molecules = +{miss.slot_rr.sum() / len(t):.3f} MRR on the panel removed-from-pool scenario '
          f'(baseline 0.361)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--logits', default='ab')
    ap.add_argument('--workers', type=int, default=6)
    main(ap.parse_args())
