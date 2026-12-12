"""Compare FPNet checkpoints and ensembles on the leak-free enveda-180 panel (scripts/eval/e180_panel_eval.py).

Every model here is either fold-safe (folds 0-4) or full-train (A, B, full1, v4b); no e180 structure is in train, so
the full-train models get no memorisation advantage, unlike on the rare-NP panel. Ranking = score over the +-5 ppm
PubChem window, MRR@25 on InChIKey-14. Ensembles: mean of raw scores (= fp . mean logits) and mean of per-window z.

python -m src.analysis.e180_models
"""
from __future__ import annotations

import numpy as np
import pandas as pd

D = 'data/eval_e180/e180_eval/'
SINGLE = ['0', '1', '2', '3', '4', 'A', 'B', 'full1', 'v4b']
ENS = {'A+B': ['A', 'B'], 'A+B+f0': ['A', 'B', '0'], 'folds0-4': ['0', '1', '2', '3', '4'],
       'A+B+folds': ['A', 'B', '0', '1', '2', '3', '4'], 'full4': ['A', 'B', 'full1', 'v4b'], 'all9': SINGLE}
REF = 'A+B+f0'


def rr_per_mol(c, col):
    out = {}
    for m, g in c.groupby('molecule', sort=False):
        s = g[col].to_numpy()
        t = s[g.truth.to_numpy()].max()
        r = int((s > t).sum()) + 1
        out[m] = 1.0 / r if r <= 25 else 0.0
    return pd.Series(out)


def main():
    c = pd.read_parquet(D + 'candidates.parquet')
    cols = [f's{k}' for k in SINGLE if f's{k}' in c.columns]
    g = c.groupby('molecule')[cols]
    zc = (c[cols] - g.transform('mean')) / (g.transform('std') + 1e-9)
    for name, mem in ENS.items():
        mc = [f's{k}' for k in mem if f's{k}' in c.columns]
        if len(mc) == len(mem):
            c[f'raw:{name}'] = c[mc].mean(axis=1)
            c[f'z:{name}'] = zc[mc].mean(axis=1)
    score_cols = cols + [x for x in c.columns if x.startswith(('raw:', 'z:'))]
    R = pd.DataFrame({k: rr_per_mol(c, k) for k in score_cols})
    print(f'{R.shape[0]} molecules, median window {c.groupby("molecule").size().median():.0f}')
    ref = R[f'raw:{REF}'] if f'raw:{REF}' in R else R[cols[0]]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(R), (4000, len(R)))
    rows = []
    for k in score_cols:
        d = (R[k] - ref).to_numpy()
        bs = d[idx].mean(1)
        rows.append(dict(model=k, mrr=R[k].mean(), top1=(R[k] == 1).mean(), top25=(R[k] > 0).mean(),
                         d_vs_ref=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
    out = pd.DataFrame(rows).sort_values('mrr', ascending=False)
    pd.set_option('display.width', 200)
    print(f'reference = raw:{REF} (the FPNet set the 0.531 PubChem/analog channels load)')
    print(out.round(4).to_string(index=False))
    out.to_csv('data/val/e180_models.csv', index=False)
    print('\ncorrelation of per-molecule RR (single models):')
    print(R[cols].corr().round(2).to_string())


if __name__ == '__main__':
    main()
