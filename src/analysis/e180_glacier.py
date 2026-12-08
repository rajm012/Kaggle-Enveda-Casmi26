"""GLACIER checkpoints as same-formula isomer re-scorers on the leak-free e180 panel (scripts/e180_glacier_eval.py).

Lists = top 25 by the 3-model FPNet bank. For each GLACIER checkpoint:
  in-group: molecules whose truth shares its formula with >= 1 other list member that GLACIER scored -> truth's MRR
            within that group by GLACIER alone, vs by the base score, vs chance;
  fused:    the 0.531 fusion (gl_fuse.rerank_multi, re-implemented): each same-formula group of the top 25 with >= 2
            scored members is re-sorted by z(base) + lam * z(gl) (unscored -> z 0) back into its own slots; KEEP1 =
            rank 1 never moves (FUSE_KEEP1). MRR@25 over all molecules, lam 0.65 (0.531 setting) and 1.5.

python -m src.analysis.e180_glacier
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path('data/eval_e180/e180_gl')


def z(v):
    v = np.array([np.nan if x is None else x for x in v], float)
    ok = np.isfinite(v)
    out = np.zeros(len(v))
    if ok.sum() >= 2 and v[ok].std() > 1e-12:
        out[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
    return out


def fuse(g, gl, lam, keep1):
    idx = list(range(len(g)))
    order = idx[:]
    groups = {}
    for i in idx:
        if i == 0 and keep1:
            continue
        groups.setdefault(g.formula.iloc[i], []).append(i)
    for f, ix in groups.items():
        if len(ix) < 2:
            continue
        v = [gl.get(g.smiles.iloc[i]) for i in ix]
        if sum(x is not None for x in v) < 2:
            continue
        s = z(g.base.iloc[ix].tolist()) + lam * z(v)
        new = [ix[k] for k in sorted(range(len(ix)), key=lambda k: (-s[k], k))]
        for slot, src in zip(ix, new):
            order[slot] = src
    return order


def rr(g, order):
    t = np.flatnonzero(g.truth.to_numpy()[order])
    return 1.0 / (t[0] + 1) if len(t) else 0.0


def main():
    L = pd.read_parquet(D / 'lists.parquet').sort_values(['molecule', 'rank'])
    runs = {p.stem[3:]: json.load(open(p)) for p in sorted(D.glob('gl_*.json')) if not p.name.endswith('meta.json')}
    print('checkpoints:', list(runs), '| molecules', L.molecule.nunique(), '| truth in top 25', L.groupby('molecule').truth.any().mean().round(3))
    rows = []
    for name, S in runs.items():
        ing, base_ing, chance = [], [], []
        fused = {(lam, k1): [] for lam in (0.65, 1.5, 3.0) for k1 in (True, False)}
        b = []
        for m, g in L.groupby('molecule', sort=False):
            g = g.reset_index(drop=True)
            gl = S.get(m, {})
            b.append(rr(g, list(range(len(g)))))
            for key in fused:
                fused[key].append(rr(g, fuse(g, gl, *key)))
            if g.truth.any():
                f = g.formula[g.truth].iloc[0]
                grp = g[(g.formula == f)]
                sc = [gl.get(s) for s in grp.smiles]
                if len(grp) >= 2 and gl.get(grp.smiles[grp.truth].iloc[0]) is not None and sum(x is not None for x in sc) >= 2:
                    v = np.array([-np.inf if x is None else x for x in sc])
                    ti = int(np.flatnonzero(grp.truth.to_numpy())[0])
                    ing.append(1.0 / (1 + (v > v[ti]).sum()))
                    bb = grp.base.to_numpy()
                    base_ing.append(1.0 / (1 + (bb > bb[ti]).sum()))
                    chance.append(np.mean(1.0 / np.arange(1, len(grp) + 1)))
        row = dict(ckpt=name, n_groups=len(ing), ingroup_gl=np.mean(ing), ingroup_base=np.mean(base_ing),
                   ingroup_chance=np.mean(chance), mrr_base=np.mean(b))
        for (lam, k1), v in fused.items():
            row[f'mrr_l{lam}_{"keep1" if k1 else "open"}'] = np.mean(v)
        rows.append(row)
        per = np.array(fused[(0.65, True)]) - np.array(b)
        print(f'{name}: lam .65 keep1 up {(per > 0).sum()} down {(per < 0).sum()}')
    out = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(out.round(4).T.to_string())
    out.to_csv('data/val/e180_glacier.csv', index=False)


if __name__ == '__main__':
    main()
