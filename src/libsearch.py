"""Baseline A: spectral library search.

Query molecule = group of spectra. Candidates = library structures whose exact mass is within
PPM of the query's inferred neutral mass. Score(candidate) = mean over query spectra of the best
cosine (tolerance TOL Da) against that candidate's same-polarity library spectra.

Validation (V1, "class 1"): queries = enveda-np-examples timsTOF spectra (250 NPs, same pipeline as
test); library = every other train spectrum. Also reports oracle coverage numbers.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src import metric
from src.chem import ADDUCT_SHIFT, TEST_ADDUCTS

TOL = 0.01
PPM = 10.0


class Store:
    def __init__(self, path):
        d = np.load(path)
        self.mz, self.it, self.off = d['mz'], d['inten'], d['offsets']

    def get(self, i):
        a, b = self.off[i], self.off[i + 1]
        return self.mz[a:b], self.it[a:b]

    def batch(self, idx):
        """Concatenate spectra idx -> (mz, it, owner position in idx)."""
        a, b = self.off[idx], self.off[idx + 1]
        lens = b - a
        pos = np.repeat(np.arange(len(idx)), lens)
        flat = np.concatenate([np.arange(x, y) for x, y in zip(a, b)]) if len(idx) else np.array([], int)
        return self.mz[flat], self.it[flat], pos


def cosine_many(qmz, qit, lmz, lit, lpos, n):
    """Approximate tolerance cosine of one query vs n library spectra (flat arrays). Many-to-one allowed."""
    if len(qmz) == 0 or len(lmz) == 0:
        return np.zeros(n)
    j = np.searchsorted(qmz, lmz)
    j0 = np.clip(j - 1, 0, len(qmz) - 1)
    j1 = np.clip(j, 0, len(qmz) - 1)
    d0, d1 = np.abs(lmz - qmz[j0]), np.abs(lmz - qmz[j1])
    jj = np.where(d0 <= d1, j0, j1)
    dd = np.minimum(d0, d1)
    contrib = np.where(dd <= TOL, qit[jj] * lit, 0.0)
    return np.minimum(np.bincount(lpos, weights=contrib, minlength=n), 1.0)


def load(lib_exclude=('enveda-np-examples',)):
    meta = pd.read_parquet('data/interim/train_meta.parquet',
                           columns=['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'precursor_mz'])
    st = pd.read_parquet('data/interim/structures.parquet')
    return meta, st


def build_queries(meta, libs=('enveda-np-examples',)):
    q = meta[meta.ingest_lib.isin(libs) & meta.adduct.isin(TEST_ADDUCTS)].copy()
    q['M'] = q.precursor_mz - q.adduct.astype(str).map(ADDUCT_SHIFT)
    return q


def run(meta, st, store, queries, lib_mask, topk=25, verbose=True):
    lib_rows = np.flatnonzero(lib_mask)
    lib = meta.iloc[lib_rows]
    pos_mode = (lib.ionization_mode.astype(str) == 'positive').to_numpy()
    # structure -> library rows (CSR)
    codes, uniq = pd.factorize(lib.inchikey14.astype(str))
    order = np.argsort(codes, kind='stable')
    starts = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    ik_to_code = pd.Series(np.arange(len(uniq)), index=uniq)

    st_l = st[st.inchikey14.isin(uniq)].sort_values('mass').reset_index(drop=True)
    masses = st_l.mass.to_numpy()
    out = {}
    t = time.time()
    for k, (mol, g) in enumerate(queries.groupby('inchikey14', observed=True)):
        M = float(np.median(g.M))
        lo, hi = np.searchsorted(masses, [M * (1 - PPM * 1e-6), M * (1 + PPM * 1e-6)])
        cands = st_l.iloc[lo:hi]
        if len(cands) == 0:
            out[mol] = []
            continue
        ccodes = ik_to_code[cands.inchikey14].to_numpy()
        crow_lists = [order[starts[c]:starts[c + 1]] for c in ccodes]
        crow = np.concatenate(crow_lists)
        cowner = np.repeat(np.arange(len(ccodes)), [len(x) for x in crow_lists])
        lmz, lit, lpos = store.batch(lib_rows[crow])
        score = np.zeros(len(ccodes))
        for _, r in g.iterrows():
            qmz, qit = store.get(r.name)
            s = cosine_many(qmz, qit, lmz, lit, lpos, len(crow))
            s = np.where(pos_mode[crow] == (r.ionization_mode == 'positive'), s, 0.0)
            best = np.zeros(len(ccodes))
            np.maximum.at(best, cowner, s)
            score += best
        score /= len(g)
        # tie-break by popularity (number of library spectra)
        score = score + 1e-4 * np.log1p(cands.n_spec.to_numpy())
        top = np.argsort(-score)[:topk]
        out[mol] = list(cands.smiles.to_numpy()[top])
        if verbose and k % 50 == 0:
            print(f'  {k} molecules, {time.time()-t:.0f}s, last n_cand={len(cands)}', flush=True)
    return out


def evaluate(preds, st, mol_ids):
    smi = st.set_index('inchikey14').smiles
    sol = pd.DataFrame({'molecule_id': list(mol_ids), 'smiles': [smi[m] for m in mol_ids]})
    sub = pd.DataFrame({'molecule_id': list(mol_ids),
                        'smiles': [';'.join(preds.get(m) or ['C']) for m in mol_ids]})
    return metric.score(sol, sub, 'molecule_id')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', default='data/interim/train_spec.npz')
    a = ap.parse_args()
    meta, st = load()
    store = Store(a.store)
    q = build_queries(meta)
    mols = q.inchikey14.astype(str).unique()
    print('V1 queries:', len(q), 'spectra,', len(mols), 'molecules')

    lib_mask = (meta.ingest_lib != 'enveda-np-examples').to_numpy()
    in_lib = set(meta.inchikey14[lib_mask].astype(str))
    cov = np.mean([m in in_lib for m in mols])
    print(f'oracle: {cov:.3f} of V1 molecules have spectra in the rest of train (class-1 ceiling)')

    preds = run(meta, st, store, q, lib_mask)
    print(f'V1 MRR@25 (library search, all libs) = {evaluate(preds, st, mols):.4f}')

    # timsTOF-only library (enveda-180) for comparison
    lib_mask2 = (meta.ingest_lib == 'enveda-180').to_numpy()
    preds2 = run(meta, st, store, q, lib_mask2, verbose=False)
    print(f'V1 MRR@25 (enveda-180 library only) = {evaluate(preds2, st, mols):.4f}')
