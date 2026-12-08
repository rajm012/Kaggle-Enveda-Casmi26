"""ISDB (CFM-ID 4 in-silico LOTUS spectra) as a slot-preserving isomer reranker, judged on a local replay.

python -m src.analysis.isdb_replay_eval <final.csv> <queries test.parquet> <answers.csv>
Only ISDB-covered candidates of one formula swap among the slots they already hold, so an uncovered
(undocumented) answer never moves: no "is it in LOTUS" prior leaks into the ranking.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from src import metric

metric.install_dependencies()
from rdkit import Chem, RDLogger  # noqa: E402  (installed by the metric helper)
from rdkit.Chem import rdMolDescriptors  # noqa: E402

RDLogger.DisableLog('rdApp.*')
CACHE = 'data/val/ik14_cache.json'
TOL, CUT = 0.012, 1.5


def prep(mz, it, prec, power=0.5):
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    k = (mz < prec - CUT) & (it > 0)
    mz, it = mz[k], it[k] ** power
    if not len(mz):
        return None
    o = np.argsort(mz)
    return mz[o], it[o] / np.linalg.norm(it)


def merge(specs):
    """Union of several prepped spectra, peaks within TOL merged by max."""
    if not specs:
        return None
    mz = np.concatenate([s[0] for s in specs])
    it = np.concatenate([s[1] for s in specs])
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    out_m, out_i = [mz[0]], [it[0]]
    for m, i in zip(mz[1:], it[1:]):
        if m - out_m[-1] < TOL:
            if i > out_i[-1]:
                out_m[-1], out_i[-1] = m, i
        else:
            out_m.append(m)
            out_i.append(i)
    it = np.asarray(out_i)
    return np.asarray(out_m), it / np.linalg.norm(it)


def cosine(a, b):
    if a is None or b is None:
        return np.nan
    (am, ai), (bm, bi) = a, b
    j = np.searchsorted(bm, am)
    s, used = 0.0, set()
    pairs = []
    for x in range(len(am)):
        for y in (j[x] - 1, j[x]):
            if 0 <= y < len(bm) and abs(bm[y] - am[x]) < TOL:
                pairs.append((ai[x] * bi[y], x, y))
    for v, x, y in sorted(pairs, reverse=True):
        if ('a', x) in used or ('b', y) in used:
            continue
        used.add(('a', x))
        used.add(('b', y))
        s += v
    return s


def load_isdb():
    out = {}
    for mode, f in (('pos', 'data/interim/isdb_pos.parquet'), ('neg', 'data/interim/isdb_neg.parquet')):
        d = pd.read_parquet(f)
        out[mode] = {k: prep(m, i, p) for k, m, i, p in zip(d.inchikey14, d.mz, d.it, d.precursor_mz)}
    return out


def query_specs(q):
    res = {}
    for mid, g in q.groupby('molecule_id'):
        r = {}
        for mode, ad in (('pos', '[M+H]+'), ('neg', '[M-H]-')):
            gg = g[g.adduct == ad]
            sp = [prep(m, i, p) for m, i, p in zip(gg.ms2_mzs, gg.ms2_normalized_intensities, gg.precursor_mz)]
            r[mode] = merge([s for s in sp if s is not None])
        res[mid] = r
    return res


_MOL = {}


def ident(s):
    if s not in _MOL:
        m = Chem.MolFromSmiles(s)
        _MOL[s] = ('', '') if m is None else (Chem.MolToInchiKey(m)[:14], rdMolDescriptors.CalcMolFormula(m))
    return _MOL[s]


def isdb_score(cands, qs, isdb):
    sc = np.full(len(cands), np.nan)
    for j, s in enumerate(cands):
        k = ident(s)[0]
        v = [cosine(qs[m], isdb[m][k]) for m in ('pos', 'neg') if qs.get(m) is not None and isdb[m].get(k) is not None]
        if v:
            sc[j] = float(np.mean(v))
    return sc


def rerank(cands, sc, lam, keep1=True, minm=2):
    form = [ident(s)[1] for s in cands]
    new = list(cands)
    for f in set(form):
        slots = [j for j, x in enumerate(form) if x == f and np.isfinite(sc[j]) and (j > 0 or not keep1)]
        if len(slots) < minm:
            continue
        base = -np.arange(len(slots), dtype=float)
        v = sc[slots]
        zb = (base - base.mean()) / (base.std() + 1e-9)
        zv = (v - v.mean()) / (v.std() + 1e-9)
        order = np.argsort(-(zb + lam * zv), kind='stable')
        for slot, o in zip(slots, order):
            new[slot] = cands[slots[o]]
    return new


def main(final, qpath, apath):
    sub = pd.read_csv(final, dtype=str, keep_default_na=False)
    ans = pd.read_csv(apath, dtype=str)
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}

    def tk(s):
        if s not in cache:
            try:
                cache[s] = metric.canonicalize_smiles_to_ik14(s)
            except Exception:
                cache[s] = None
        return cache[s]

    truth = {m: tk(s) for m, s in zip(ans.molecule_id, ans.normalized_smiles)}
    q = pd.read_parquet(qpath)
    qs = query_specs(q)
    isdb = load_isdb()
    rows = []
    for mid, raw in zip(sub.molecule_id, sub.iloc[:, 1]):
        if mid not in truth:
            continue
        c = [s for s in raw.split(';') if s][:25]
        sc = isdb_score(c, qs.get(mid, {}), isdb)
        rows.append((mid, c, sc))
    json.dump(cache, open(CACHE, 'w'))

    def mrr(lists):
        tot = []
        for (mid, _, _), L in zip(rows, lists):
            ks = [tk(s) for s in L]
            tot.append(1.0 / (ks.index(truth[mid]) + 1) if truth[mid] in ks else 0.0)
        return np.asarray(tot)

    base = mrr([c for _, c, _ in rows])
    cov = np.mean([np.isfinite(sc).sum() for _, _, sc in rows])
    tcov = np.mean([truth[m] in {tk(s) for s, v in zip(c, sc) if np.isfinite(v)} for m, c, sc in rows])
    print(f'n={len(rows)} base MRR {base.mean():.4f}  covered cands/list {cov:.1f}  truth covered {tcov:.2f}')
    for keep1 in (True, False):
        for lam in (0.25, 0.5, 1.0, 2.0, 5.0):
            r = mrr([rerank(c, sc, lam, keep1) for _, c, sc in rows])
            d = r - base
            print(f'keep1={keep1!s:5} lam={lam:<4} MRR {r.mean():.4f} ({d.mean():+.4f})  up {int((d > 1e-9).sum())} down {int((d < -1e-9).sum())}')


if __name__ == '__main__':
    main(*sys.argv[1:4])
