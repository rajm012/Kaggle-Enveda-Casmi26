"""A few scoring variants of the training-free fragmentation score, judged on BOTH leak-free beds (e180 full e160
replica, NP obscure panel) at the shipped setting lam 0.5, rank 1 kept. Small fixed grid (no search) to limit
overfitting; a variant is only interesting if it beats 'ref' (= the shipped pen, cut 3) on both beds.

Variants (cut 3 fragments computed once per candidate):
  ref      tol 10 ppm + 2 mDa, penalty 0.5^(k-1), weight sqrt(I)        (shipped)
  tight    tol 5 ppm + 1 mDa
  pen03    penalty 0.3^(k-1)
  pen07    penalty 0.7^(k-1)
  wI      weight I (raw intensity)
  hsh1     hydrogen shifts |j| <= 1 regardless of k

.venv/bin/python -m src.analysis.frag_variants
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import e180_frag as F

VARS = {'ref': {}, 'tight': dict(ppm=5, ab=0.001), 'pen03': dict(base=0.3), 'pen07': dict(base=0.7),
        'wI': dict(w='I'), 'hsh1': dict(hmax=1)}


def score(spec, mass, cost, ppm=10, ab=0.002, base=0.5, w='sqrt'):
    mz, it = spec
    ww = it if w == 'sqrt' else it ** 2   # prep stores sqrt(I); square back for raw I
    tol = mz * ppm * 1e-6 + ab
    lo = np.searchsorted(mass, mz - tol)
    hi = np.searchsorted(mass, mz + tol)
    best = np.array([cost[a:b].min() if b > a else 0 for a, b in zip(lo, hi)])
    hit = best > 0
    return float((ww[hit] * base ** (best[hit] - 1)).sum() / ww.sum())


def work(x):
    ion = F.PROTON if x.get('mode', 'positive') == 'positive' else -F.PROTON
    specs = [p for p in (F.prep(s) for s in x['spectra']) if p is not None]
    out = {v: {} for v in VARS}
    if not specs:
        return x['mid'], out
    for smi in x['cands']:
        fr = F.fragments(smi, 3, ion)
        if fr is None:
            continue
        mass, cost = fr
        for v, kw in VARS.items():
            if v == 'hsh1':
                fr1 = _frag_hmax(smi, ion, 1)
                out[v][smi] = float(np.mean([score(s, *fr1) for s in specs]))
            else:
                out[v][smi] = float(np.mean([score(s, mass, cost, **kw) for s in specs]))
    return x['mid'], out


def _frag_hmax(smi, ion, hmax):
    import itertools
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    n = m.GetNumAtoms()
    am = np.array([F.PT.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * F.H for a in m.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    nb = [[] for _ in range(n)]
    for bi, (a, b) in enumerate(bonds):
        nb[a].append((b, bi))
        nb[b].append((a, bi))
    seen = {}
    for r in range(4):
        for cut in itertools.combinations(range(len(bonds)), r):
            cs = set(cut)
            lab = [-1] * n
            cc = []
            for s0 in range(n):
                if lab[s0] >= 0:
                    continue
                st, mask = [s0], 0
                lab[s0] = s0
                while st:
                    u = st.pop()
                    mask |= 1 << u
                    for v, bi in nb[u]:
                        if lab[v] < 0 and bi not in cs:
                            lab[v] = s0
                            st.append(v)
                cc.append(mask)
            if r and len(cc) == 1:
                continue
            for mask in cc:
                if mask not in seen:
                    seen[mask] = sum(1 for a, b in bonds if ((mask >> a) & 1) != ((mask >> b) & 1))
    mass, cost = [], []
    for mask, k in seen.items():
        mf = am[[i for i in range(n) if (mask >> i) & 1]].sum()
        for j in range(-hmax, hmax + 1):
            mass.append(mf + j * F.H + ion)
            cost.append(max(k, 1))
    mass, cost = np.array(mass), np.array(cost)
    o = np.argsort(mass)
    return mass[o], cost[o]


def run(items, path):
    if path.exists():
        return json.load(open(path))
    var = {v: {} for v in VARS}
    with Pool(12) as p:
        for mid, o in p.imap_unordered(work, items, chunksize=2):
            for v, d in o.items():
                var[v][mid] = d
    json.dump(var, open(path, 'w'))
    return var


def main():
    from src.analysis.e180_e160 import CUR, KEYS, formula_map, fuse as fuse160, rr as rr160
    from src.analysis.e180_glacier import fuse, rr
    rng = np.random.default_rng(0)
    # e180
    D = Path('data/eval_e180')
    V1 = run(json.load(open(D / 'e180_gl/in.json')), D / 'e180_gl/fragvar.json')
    L = pd.read_parquet(D / 'e180_gl/lists.parquet').sort_values(['molecule', 'rank'])
    truth = L[L.truth].set_index('molecule').smiles.to_dict()
    inp = L.groupby('molecule', sort=False).smiles.apply(list).to_dict()
    mols = list(inp)
    fm = formula_map(L.smiles.dropna().unique())
    S = json.load(open(D / 'e160_ft/scores.json'))
    dicts = [S[k] for k in KEYS]
    cur = np.array([rr160(fuse160(inp[m], fm, [d.get(m, {}) or {} for d in dicts], CUR), truth.get(m)) for m in mols])
    e = {}
    for v in VARS:
        e[v] = np.array([rr160(fuse160(inp[m], fm, [d.get(m, {}) or {} for d in dicts] + [V1[v].get(m, {})], CUR + (0.5,)),
                               truth.get(m)) for m in mols])
    # NP
    N = Path('data/eval_obscure/np_frag')
    V2 = run(json.load(open(N / 'in.json')), N / 'fragvar.json')
    T = pd.read_parquet(N / 'lists.parquet').dropna(subset=['smiles']).rename(columns={'S': 'base'}).sort_values(['molecule', 'rank'])
    G = [(m, g.reset_index(drop=True)) for m, g in T.groupby('molecule', sort=False)]
    nb = np.array([rr(g, list(range(len(g)))) for _, g in G])
    n = {v: np.array([rr(g, fuse(g, V2[v].get(m, {}), 0.5, True)) for m, g in G]) for v in VARS}
    rows = []
    for v in VARS:
        r = dict(variant=v)
        for bed, x, ref, base in (('e180', e, e['ref'], cur), ('np', n, n['ref'], nb)):
            idx = rng.integers(0, len(base), (2000, len(base)))
            d = x[v] - base
            dr = x[v] - ref
            bs = dr[idx].mean(1)
            r.update({f'{bed}_d_vs_base': d.mean(), f'{bed}_d_vs_ref': dr.mean(),
                      f'{bed}_ref_ci': f'[{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}]'})
        rows.append(r)
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
