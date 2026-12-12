"""PubChem-window rescue on the rare-NP panel with REAL pool membership (the test the NP panel cannot do).

Panel: data/eval_obscure/obscure_eval (scripts/eval/obscure_np_eval.py): 240 natural products from fpnet_fold0's
identity-held-out fold, 60 per PubMed stratum (0, 1-9, 10-99, >=100), each scored by the fold-safe FPNet against its
full +-5 ppm PubChem window (score = fp . z, one row per IK14). Pool membership from casmi26-v2-pool/pool_meta.parquet.

The panel has no pipeline main list, so the baseline is a stand-in:
  main list  = in-pool window rows ranked by MAIN (z + 0.15 pop [+ 1 NP]); the deployed ranker is stronger, but only the
               rank of in-pool truths matters for the cost side, and both stand-ins are reported
  PubChem    = non-pool rows by z + 0.25 pop at slots 4/8/12/16/20, top one promoted to rank 1 if S > 6 and pop >= 5
  LOTUS      = emulated deployed cell: best unlisted LOTUS row (raw score) beats slot 25 by 2, leads the next by 10,
               lands within positions 1-8
rescue     = best unlisted non-pool row by z + w_np * NP at position P if score >= T and lead >= G.

python -m src.analysis.pubchem_rescue_rare
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

D = 'data/eval_obscure/obscure_eval/'
POOL = 'data/external/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet'
GENTLE = (4, 8, 12, 16, 20)
MAINS = {'z+0.15pop': (0.15, 0.0), 'z+0.15pop+np': (0.15, 1.0)}


def load():
    m = pd.read_parquet(D + 'molecules.parquet')
    c = pd.read_parquet(D + 'candidates.parquet')
    pool = set(pd.read_parquet(POOL, columns=['key']).key.astype(str))
    c['molecule'] = c.molecule.astype(str)
    c['ik14'] = c.ik14.astype(str)
    c['in_pool'] = c.ik14.isin(pool)
    W = {}
    for mol, g in c.groupby('molecule', sort=False):
        s = g.score.to_numpy(np.float64)
        ok = np.isfinite(s)
        g, s = g[ok], s[ok]
        W[mol] = dict(ik=g.ik14.to_numpy(), raw=s, z=(s - s.mean()) / (s.std() + 1e-9),
                      pop=(g.lsid.astype(float) + g.lpmid.astype(float)).to_numpy(),
                      np=(g.np.to_numpy().astype(np.int64) > 0).astype(float),
                      lotus=((g.np.to_numpy().astype(np.int64) & 2) > 0) | (g.lotus_refs.to_numpy() > 0),
                      pool=g.in_pool.to_numpy(), truth=g.truth.to_numpy().astype(bool))
    return m.set_index(m.molecule.astype(str)), W


def top(keys, score, mask, k):
    o = np.argsort(-np.where(mask, score, -np.inf), kind='stable')
    o = o[mask[o]][:k]
    return list(keys[o]), list(score[o])


def merge(base, pc, slots, n=25):
    bk = set(base); pcs = [x for x in pc if x not in bk]; out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def baseline(w, mu, wnp, lotus=True):
    lst, _ = top(w['ik'], w['z'] + mu * w['pop'] + wnp * w['np'], w['pool'], 25)
    pc, pcs = top(w['ik'], w['z'] + 0.25 * w['pop'], ~w['pool'], 25)
    fin = merge(lst, pc, GENTLE)
    if pc and pcs[0] > 6 and w['pop'][np.flatnonzero(w['ik'] == pc[0])[0]] >= 5:
        fin = ([pc[0]] + [x for x in fin if x != pc[0]])[:25]
    if lotus:
        raw = dict(zip(w['ik'], w['raw']))
        cand = w['lotus'] & ~np.isin(w['ik'], fin)
        k, s = top(w['ik'], w['raw'], cand, 2)
        if k:
            cur = np.array([raw[x] for x in fin])
            okm = len(fin) < 25 or s[0] > cur[24] + 2.0
            okg = len(s) < 2 or s[0] - s[1] >= 10.0
            pos = int((cur > s[0]).sum())
            if okm and okg and pos < 8:
                fin = (fin[:pos] + [k[0]] + fin[pos:])[:25]
    return fin


def rr(lst, key):
    return next((1.0 / (j + 1) for j, x in enumerate(lst[:25]) if x == key), 0.0)


def rescue(fin, w, w_np, T, G, P, allow_pool=False):
    mask = ~np.isin(w['ik'], fin) & (True if allow_pool else ~w['pool'])
    k, s = top(w['ik'], w['z'] + w_np * w['np'], mask, 2)
    if k and s[0] >= T and (len(s) < 2 or s[0] - s[1] >= G):
        return (fin[:P - 1] + [k[0]] + fin[P - 1:])[:25], True
    return fin, False


def ci(d, n=4000, seed=0):
    r = np.random.default_rng(seed)
    return np.quantile([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)], [0.025, 0.975])


if __name__ == '__main__':
    M, W = load()
    mols = [m for m in M.index if m in W]
    truth_key = {m: W[m]['ik'][W[m]['truth']][0] if W[m]['truth'].any() else None for m in mols}
    absent = np.array([truth_key[m] is not None and not W[m]['pool'][W[m]['truth']].any() for m in mols])
    has_truth = np.array([truth_key[m] is not None for m in mols])
    print(f'molecules {len(mols)}, truth in window {has_truth.sum()}, truth absent from pool {absent.sum()} '
          f'(NP members among absent: {sum(W[m]["np"][W[m]["truth"]].max() > 0 for m, a in zip(mols, absent) if a)})')
    strata = M.loc[mols, 'stratum'].to_numpy()
    grid = list(itertools.product((0.0, 0.5, 1.0, 1.5), (2.0, 2.5, 3.0, 3.5, 4.0), (0.25, 0.5, 1.0), (2, 3),
                                  (False, True)))
    rows, per = [], {}
    for mname, (mu, wnp) in MAINS.items():
        fins = {m: baseline(W[m], mu, wnp) for m in mols}
        b = np.array([rr(fins[m], truth_key[m]) for m in mols])
        print(f'\n[{mname}] baseline MRR all {b.mean():.4f} | absent {b[absent].mean():.4f} (n={absent.sum()}) | '
              f'in-pool {b[~absent].mean():.4f}')
        for cfg in grid:
            v = np.array([rr(rescue(fins[m], W[m], *cfg)[0], truth_key[m]) for m in mols])
            d = v - b
            per[mname, cfg] = d
            rows.append(dict(main=mname, w_np=cfg[0], T=cfg[1], G=cfg[2], P=cfg[3], pool_ok=cfg[4],
                             d_all=d.mean(), d_absent_sum=d[absent].sum(), d_inpool=d[~absent].mean(),
                             fired=sum(rescue(fins[m], W[m], *cfg)[1] for m in mols)))
    r = pd.DataFrame(rows)
    r.to_csv('data/val/pubchem_rescue_rare.csv', index=False)
    pd.set_option('display.width', 220)
    for mname in MAINS:
        q = r[(r.main == mname) & (r.d_inpool >= -0.002)].sort_values('d_all', ascending=False)
        print(f'\n[{mname}] best settings with in-pool cost <= 0.002 (d_absent_sum = reciprocal-rank gained on the absent truths):')
        print(q.head(10).round(4).to_string(index=False))
    best = r[(r.main == 'z+0.15pop+np') & (r.d_inpool >= -0.002)].sort_values('d_all', ascending=False).iloc[0]
    cfg = (best.w_np, best['T'], best.G, int(best.P), bool(best.pool_ok))
    for mname in MAINS:
        d = per[mname, cfg]
        lo, hi = ci(d)
        print(f'\nchosen {cfg} under [{mname}]: all {d.mean():+.4f} CI [{lo:+.4f}, {hi:+.4f}], up {int((d > 0).sum())} '
              f'down {int((d < 0).sum())}; by PubMed stratum: '
              + ', '.join(f's{s} {d[strata == s].mean():+.4f}' for s in sorted(set(strata))))
