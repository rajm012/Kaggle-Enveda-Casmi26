"""The 0.531's e160 fusion and the C2 arm-b rank-1 swap on the leak-free e180 panel (scripts/eval/e180_e160_eval.py).

Inputs: data/eval_e180/e160_{stock,ft}/scores.json (member scores V10, V9, CP, V11, ICE, GL from the cell itself) and
submission.csv (the cell's own output with its current weights); truth from data/eval_e180/e180_gl/lists.parquet.
1. MRR@25: input lists, the cell's own output (current weights), and a weight grid re-implementing step 6
   (rank 1 kept; ranks 2-25 re-sorted inside same-formula groups by z(1/(i+2)) + sum lam_k z(score_k), z with ddof 1
   over scored members, unscored -> 0, groups need >= 2 scored by some scorer). The grid starts from the input order,
   not the cell's Spectral-FC order (FC is documentation-driven: meaningless for e180 library compounds; it never
   moves rank 1 and changed 184 lists).
2. Arm b: on the cell's final lists, challenger = same-formula candidate that V10, V9, CP and V11 all score above the
   leader (z over the final top 25, NaN unscored); per list the challenger with the largest min_k z-margin; list
   score = fused margin sum_k lam_k (z_k(c) - z_k(leader)) with the e160 6-scorer weights, fired if > 0; the 15
   lists with the largest fused margin swap. Precision = challenger is the truth; loss = leader was the truth.

python -m src.analysis.e180_e160
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path('data/eval_e180')
KEYS = ('_ice_out', '_gl_out', '_v10_out', '_v9_out', '_cp_out', '_v11_out')
CUR = (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)


def z1(v):
    """fuse._z: ddof-1 z over non-missing; missing / n < 2 / sd 0 -> 0."""
    a = np.array([np.nan if x is None else float(x) for x in v])
    ok = np.isfinite(a)
    out = np.zeros(len(a))
    if ok.sum() >= 2:
        sd = a[ok].std(ddof=1)
        if sd > 0:
            out[ok] = (a[ok] - a[ok].mean()) / sd
    return out


def formula_map(smis):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    out = {}
    for s in smis:
        m = Chem.MolFromSmiles(s)
        out[s] = CalcMolFormula(m) if m is not None else ''
    return out


def fuse(lst, fm, dicts, lams):
    if len(lst) <= 2:
        return lst
    rest = lst[1:]
    groups = {}
    for i, s in enumerate(rest):
        groups.setdefault(fm[s], []).append(i)
    order = list(range(len(rest)))
    base = [1.0 / (i + 2) for i in range(len(rest))]
    for f, ix in groups.items():
        if len(ix) < 2:
            continue
        cols = [([d.get(rest[i]) for i in ix], l) for d, l in zip(dicts, lams) if l]
        if not any(sum(x is not None for x in v) >= 2 for v, _ in cols):
            continue
        s = z1([base[i] for i in ix])
        for v, l in cols:
            if sum(x is not None for x in v) >= 2:
                s = s + l * z1(v)
        new = [ix[k] for k in sorted(range(len(ix)), key=lambda k: (-s[k], k))]
        for slot, src in zip(ix, new):
            order[slot] = src
    return [lst[0]] + [rest[i] for i in order]


def rr(lst, t):
    return next((1.0 / (i + 1) for i, s in enumerate(lst[:25]) if s == t), 0.0)


def arm_b(final, fm, S, truth, cap=15):
    rows = []
    for m, lst in final.items():
        top = lst[:25]
        if len(top) < 2:
            continue
        Z = {}
        for k in KEYS:
            d = S[k].get(m, {}) or {}
            a = np.array([np.nan if d.get(s) is None else float(d[s]) for s in top])
            ok = np.isfinite(a)
            if ok.sum() >= 2 and a[ok].std() > 0:
                a = (a - a[ok].mean()) / a[ok].std()
            Z[k] = a
        L0 = top[0]
        best = None
        for j in range(1, len(top)):
            if fm[top[j]] != fm[L0]:
                continue
            dz = [Z[k][j] - Z[k][0] for k in ('_v10_out', '_v9_out', '_cp_out', '_v11_out')]
            if not all(np.isfinite(x) and x > 0 for x in dz):
                continue
            agreed = min(dz)
            fused = sum(l * (Z[k][j] - Z[k][0]) for k, l in zip(KEYS, CUR) if np.isfinite(Z[k][j] - Z[k][0]))
            if best is None or agreed > best[0]:
                best = (agreed, fused, j)
        if best and best[1] > 0:
            c = top[best[2]]
            rows.append(dict(molecule=m, challenger=c, leader=L0, agreed=best[0], fused=best[1], right=c == truth.get(m), loss=L0 == truth.get(m),
                             d_rr=(rr([c, L0] + [s for s in lst if s not in (c, L0)], truth.get(m)) - rr(lst, truth.get(m)))))
    r = pd.DataFrame(rows).sort_values('fused', ascending=False)
    return r, r.head(cap)


def main():
    L = pd.read_parquet(D / 'e180_gl/lists.parquet').sort_values(['molecule', 'rank'])
    truth = L[L.truth].set_index('molecule').smiles.to_dict()
    inp = L.groupby('molecule', sort=False).smiles.apply(list).to_dict()
    fm = formula_map(L.smiles.dropna().unique())
    out = {}
    for v in ('stock', 'ft'):
        S = json.load(open(D / f'e160_{v}/scores.json'))
        sub = pd.read_csv(D / f'e160_{v}/submission.csv', dtype=str, keep_default_na=False)
        final = {m: x.split(';') for m, x in zip(sub.molecule_id, sub.smiles)}
        for s in (x for l in final.values() for x in l):
            if s not in fm:
                fm.update(formula_map([s]))
        mols = list(inp)
        r_in = np.array([rr(inp[m], truth.get(m)) for m in mols])
        r_cell = np.array([rr(final[m], truth.get(m)) for m in mols])
        print(f'\n[{v} GLACIER] input lists {r_in.mean():.4f} | cell output, current weights (after FC + 6P) {r_cell.mean():.4f}')
        dicts = [S[k] for k in KEYS]
        grid = {'current .25/.25/.22/.10/.10/.08': CUR,
                'no ICE/GL (neural only, same)': (0, 0, .22, .10, .10, .08),
                'ICE/GL only .25/.25': (.25, .25, 0, 0, 0, 0),
                'GL .50': (.25, .50, .22, .10, .10, .08), 'GL .75': (.25, .75, .22, .10, .10, .08),
                'GL 1.0': (.25, 1.0, .22, .10, .10, .08), 'GL .75 ICE 0': (0, .75, .22, .10, .10, .08),
                'all x2': tuple(2 * x for x in CUR), 'all x3': tuple(3 * x for x in CUR),
                'GL .75 all x2': tuple(2 * x for x in (.25, .75, .22, .10, .10, .08)),
                'V10 only .22': (0, 0, .22, 0, 0, 0), 'V11 only .08': (0, 0, 0, 0, 0, .08), 'GL only .25': (0, .25, 0, 0, 0, 0)}
        res = []
        for name, lams in grid.items():
            per = np.array([rr(fuse(inp[m], fm, [d.get(m, {}) or {} for d in dicts], lams), truth.get(m)) for m in mols])
            res.append((name, per))
        ref = res[0][1]
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(mols), (2000, len(mols)))
        tab = []
        for name, per in res:
            d = per - ref
            bs = d[idx].mean(1)
            tab.append(dict(weights=name, mrr=per.mean(), d_vs_current=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
        print(pd.DataFrame(tab).round(4).to_string(index=False))
        allf, top = arm_b(final, fm, S, truth)
        print(f'arm b: fired {len(allf)} of {len(final)}; precision {allf.right.mean():.3f}, leader-was-truth {allf.loss.mean():.3f}, '
              f'mean d_rr {allf.d_rr.mean():+.4f}')
        print(f'arm b top 15: right {int(top.right.sum())}, wrong (leader was truth) {int(top.loss.sum())}, neither '
              f'{int((~top.right & ~top.loss).sum())}; sum d_rr {top.d_rr.sum():+.3f} over 391 (= {top.d_rr.sum() / 391:+.4f} MRR)')
        out[v] = dict(allf=allf, top=top)
    pd.concat({k: v['allf'] for k, v in out.items()}).to_csv('data/val/e180_armb.csv')


if __name__ == '__main__':
    main()
