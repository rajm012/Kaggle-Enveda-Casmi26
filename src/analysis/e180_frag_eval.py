"""Does the training-free fragmentation score (src/analysis/e180_frag.py) add to the 0.531 e160 fusion on e180?

1. In-group: truth's MRR inside its same-formula group of the input top 25 (groups the fragmenter scored, >= 2) by
   each frag variant, vs base order, GLACIER ft, ICE, V10, chance; mean within-group Spearman with GL / ICE / V10.
2. e160 fusion (ft GLACIER scores, current weights .25/.25/.22/.10/.10/.08, rank 1 kept) + lam * z(frag), paired
   bootstrap vs current.
3. Arm b (the 0.531's 4/4-neural rank-1 swap): frag margin (challenger - leader, raw) on right vs wrong fires, and
   precision / net d_rr of the top-15 and top-30 caps with a frag-agreement filter.

python -m src.analysis.e180_frag_eval
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.analysis.e180_e160 import CUR, KEYS, arm_b, formula_map, fuse, rr

D = Path('data/eval_e180')


def main():
    L = pd.read_parquet(D / 'e180_gl/lists.parquet').sort_values(['molecule', 'rank'])
    truth = L[L.truth].set_index('molecule').smiles.to_dict()
    inp = L.groupby('molecule', sort=False).smiles.apply(list).to_dict()
    mols = list(inp)
    fm = formula_map(L.smiles.dropna().unique())
    S = json.load(open(D / 'e160_ft/scores.json'))
    gl = json.load(open(D / 'e180_gl/gl_ft.json'))
    ice = json.load(open(D / 'e180_gl/ice.json'))
    FR = {}
    for p in sorted((D / 'e180_gl').glob('frag_*.json')):
        for k, v in json.load(open(p)).items():
            FR[f'{k}_{p.stem[5:]}'] = v
    ref_sc = {'gl_ft': gl, 'ice': ice, 'v10': S['_v10_out']}

    # 1. in-group
    rows = []
    for name, F in list(FR.items()) + list(ref_sc.items()) + [('base', None), ('chance', None)]:
        ing, rho = [], {k: [] for k in ref_sc}
        for m in mols:
            t = truth.get(m)
            if t is None:
                continue
            lst = inp[m]
            grp = [s for s in lst if fm[s] == fm[t]]
            f = (FR.get('frac_c3') or {}).get(m, {})
            grp = [s for s in grp if s in f]
            if len(grp) < 2 or t not in grp:
                continue
            if name == 'base':
                v = -np.arange(len(grp), dtype=float)
            elif name == 'chance':
                ing.append(np.mean(1 / np.arange(1, len(grp) + 1)))
                continue
            else:
                d = F.get(m, {}) or {}
                v = np.array([np.nan if d.get(s) is None else float(d[s]) for s in grp])
                if np.isfinite(v).sum() < 2 or not np.isfinite(v[grp.index(t)]):
                    continue
                v = np.where(np.isfinite(v), v, -np.inf)
            ti = grp.index(t)
            ing.append(1 / (1 + (v > v[ti]).sum() + 0.5 * ((v == v[ti]).sum() - 1)))
            if name in FR:
                for k, R in ref_sc.items():
                    d = R.get(m, {}) or {}
                    r = np.array([np.nan if d.get(s) is None else float(d[s]) for s in grp])
                    ok = np.isfinite(r)
                    if ok.sum() >= 3 and np.std(v[ok]) > 0 and np.std(r[ok]) > 0:
                        rho[k].append(spearmanr(v[ok], r[ok])[0])
        rows.append(dict(scorer=name, n=len(ing), ingroup=np.mean(ing), **{f'rho_{k}': np.nanmean(x) if x else np.nan for k, x in rho.items()}))
    print('1. in-group (truth inside its same-formula group, groups the fragmenter scored):')
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # 2. fusion
    dicts = [S[k] for k in KEYS]
    cur = np.array([rr(fuse(inp[m], fm, [d.get(m, {}) or {} for d in dicts], CUR), truth.get(m)) for m in mols])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(mols), (2000, len(mols)))
    tab = [dict(arm='current e160 (ft)', mrr=cur.mean(), d=0, lo=0, hi=0)]
    for fname in [k for k in FR if k.startswith('pen')]:
        for lam in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            per = np.array([rr(fuse(inp[m], fm, [d.get(m, {}) or {} for d in dicts] + [FR[fname].get(m, {})],
                                    CUR + (lam,)), truth.get(m)) for m in mols])
            dd = per - cur
            bs = dd[idx].mean(1)
            tab.append(dict(arm=f'+ {fname} {lam}', mrr=per.mean(), d=dd.mean(), lo=np.quantile(bs, .025),
                            hi=np.quantile(bs, .975), up=int((dd > 0).sum()), down=int((dd < 0).sum())))
    print('\n2. e160 fusion + frag (rank 1 kept), MRR@25 over 391:')
    print(pd.DataFrame(tab).round(4).to_string(index=False))

    # 3. arm b + frag filter
    sub = pd.read_csv(D / 'e160_ft/submission.csv', dtype=str, keep_default_na=False)
    final = {m: x.split(';') for m, x in zip(sub.molecule_id, sub.smiles)}
    for s in (x for l in final.values() for x in l):
        if s not in fm:
            fm.update(formula_map([s]))
    allf, _ = arm_b(final, fm, S, truth, cap=10 ** 6)
    print(f'\n3. arm b fires {len(allf)} (precision {allf.right.mean():.3f}, leader-was-truth {allf.loss.mean():.3f})')
    for fname in ('frac_c3', 'pen_c3', 'frac_c2', 'pen_c2'):
        if fname in FR:
            allf[fname] = [(FR[fname].get(m, {}).get(c, np.nan) - FR[fname].get(m, {}).get(l, np.nan))
                           for m, c, l in zip(allf.molecule, allf.challenger, allf.leader)]
    for fname in [c for c in allf.columns if c.endswith(('_c3', '_c2'))]:
        a = allf.dropna(subset=[fname])
        print(f'  {fname}: margin right {a[a.right][fname].mean():+.4f} (n {a.right.sum()}), '
              f'leader-truth {a[a.loss][fname].mean():+.4f} (n {a.loss.sum()}), neither {a[~a.right & ~a.loss][fname].mean():+.4f}')
        for cap in (15, 30):
            top = allf.head(cap)
            ft = allf[allf[fname] >= 0].head(cap)
            print(f'    cap {cap}: as is right {int(top.right.sum())} wrong {int(top.loss.sum())} net d_rr {top.d_rr.sum():+.3f} | '
                  f'frag>=0 filter right {int(ft.right.sum())} wrong {int(ft.loss.sum())} net d_rr {ft.d_rr.sum():+.3f}')


if __name__ == '__main__':
    main()
