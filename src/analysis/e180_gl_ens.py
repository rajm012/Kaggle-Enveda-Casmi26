"""GLACIER fine-tune seeds / variants and their ensembles on the leak-free e180 panel.

Score files: data/eval_e180/e180_gl/gl_{stock,ft}.json (laptop) plus data/eval_e180/e180_gl_box/gl_*.json (GPU box,
WSL: ft_kaggle = the Kaggle checkpoint re-scored there as a cross-machine check, s1 = second seed of the same recipe,
k7 = 7 decoys per target and contrastive weight 1.0). Ensembles average the raw GLACIER scores (entropy similarities,
same scale for every checkpoint) per candidate.

Per checkpoint / ensemble: in-group MRR (truth among its same-formula list members, GLACIER alone) and the fused
MRR@25 (z(base) + lam z(gl), rank 1 kept = the 0.531 setting, and rank 1 open), each with a paired bootstrap
against the single Kaggle fine-tune.

python -m src.analysis.e180_gl_ens
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.e180_glacier import fuse, rr

D = Path('data/eval_e180/e180_gl')
BOX = Path('data/eval_e180/e180_gl_box')
RNG = np.random.default_rng(0)


def load():
    runs = {}
    for d in (D, BOX):
        for p in sorted(d.glob('gl_*.json')) if d.exists() else []:
            if not p.name.endswith('meta.json'):
                runs[p.stem[3:]] = json.load(open(p))
    return runs


def mean_scores(dicts):
    out = {}
    for m in set().union(*dicts):
        per = [d.get(m, {}) for d in dicts]
        keys = set().union(*per)
        out[m] = {}
        for s in keys:
            v = [p[s] for p in per if p.get(s) is not None]
            out[m][s] = float(np.mean(v)) if len(v) == len(per) else None
    return out


def per_molecule(L, S):
    """-> dict of per-molecule arrays: ingroup RR (nan if no group), fused RR for lam .65/1.5 keep1/open."""
    ing, f = [], {k: [] for k in ('k.65', 'k1.5', 'o.65', 'o1.5')}
    for m, g in L.groupby('molecule', sort=False):
        g = g.reset_index(drop=True)
        gl = S.get(m, {})
        f['k.65'].append(rr(g, fuse(g, gl, 0.65, True)))
        f['k1.5'].append(rr(g, fuse(g, gl, 1.5, True)))
        f['o.65'].append(rr(g, fuse(g, gl, 0.65, False)))
        f['o1.5'].append(rr(g, fuse(g, gl, 1.5, False)))
        x = np.nan
        if g.truth.any():
            fm = g.formula[g.truth].iloc[0]
            grp = g[g.formula == fm]
            sc = [gl.get(s) for s in grp.smiles]
            if len(grp) >= 2 and gl.get(grp.smiles[grp.truth].iloc[0]) is not None and sum(v is not None for v in sc) >= 2:
                v = np.array([-np.inf if s is None else s for s in sc])
                ti = int(np.flatnonzero(grp.truth.to_numpy())[0])
                x = 1.0 / (1 + (v > v[ti]).sum())
        ing.append(x)
    out = {k: np.array(v) for k, v in f.items()}
    out['ing'] = np.array(ing)
    return out


def boot(d, n=4000):
    d = d[np.isfinite(d)]
    if not len(d):
        return np.nan, np.nan
    b = RNG.choice(d, (n, len(d))).mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    L = pd.read_parquet(D / 'lists.parquet').sort_values(['molecule', 'rank'])
    runs = load()
    print('checkpoints:', list(runs))
    if 'ft' in runs and 'ft_kaggle' in runs:          # same checkpoint, laptop vs box
        a, b = [], []
        for m, d in runs['ft'].items():
            for s, v in d.items():
                w = runs['ft_kaggle'].get(m, {}).get(s)
                if v is not None and w is not None:
                    a.append(v)
                    b.append(w)
        a, b = np.array(a), np.array(b)
        print(f'cross-machine ft vs ft_kaggle: n {len(a)}, max |diff| {np.abs(a - b).max():.2e}, corr {np.corrcoef(a, b)[0, 1]:.6f}')
    ref = __import__('os').environ.get('REF', 'ft')
    singles = [k for k in ('stock', 'ft', 's1', 's1last', 'k7', 'k7last', 'k7_40klast') if k in runs]
    cands = {k: runs[k] for k in singles}
    fts = [k for k in ('ft', 's1', 's1last', 'k7', 'k7last', 'k7_40klast') if k in runs]
    for r in (2, 3):
        for c in combinations(fts, r):
            cands['+'.join(c)] = mean_scores([runs[k] for k in c])
    res = {k: per_molecule(L, S) for k, S in cands.items()}
    R = res[ref]
    rows = []
    for k, P in res.items():
        row = dict(model=k, n_groups=int(np.isfinite(P['ing']).sum()), ingroup=np.nanmean(P['ing']))
        ok = np.isfinite(P['ing']) & np.isfinite(R['ing'])
        d = P['ing'][ok] - R['ing'][ok]
        row['d_ing'] = d.mean()
        row['d_ing_lo'], row['d_ing_hi'] = boot(d)
        for f in ('k.65', 'o.65', 'o1.5'):
            row[f] = P[f].mean()
            row['d_' + f] = (P[f] - R[f]).mean()
        lo, hi = boot(P['k.65'] - R['k.65'])
        row['d_k.65_ci'] = f'[{lo:+.4f}, {hi:+.4f}]'
        lo, hi = boot(P['o.65'] - R['o.65'])
        row['d_o.65_ci'] = f'[{lo:+.4f}, {hi:+.4f}]'
        rows.append(row)
    out = pd.DataFrame(rows).set_index('model')
    pd.set_option('display.width', 250)
    print(f'\nvs {ref} (paired over molecules; in-group over groups scored by both). base MRR {np.mean([rr(g.reset_index(drop=True), list(range(len(g)))) for _, g in L.groupby("molecule", sort=False)]):.4f}')
    print(out.round(4).to_string())
    out.to_csv('data/val/e180_gl_ens.csv')


if __name__ == '__main__':
    main()
