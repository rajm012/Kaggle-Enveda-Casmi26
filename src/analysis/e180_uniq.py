"""UNIQ duplicate-claimant simulation on the e180 panel: 3-model (A+B+fold0) vs 7-model (A+B+folds0-4) FPNet bank.

The 0.531 UNIQ_FP runner gives a structure claimed as rank 1 by several molecules to the claimant whose window z-score
for it is highest (best - max(others) > UNIQ_DELTA_FP = 0). Natural claimant pairs here: molecule a's true structure S
also lies in molecule b's +-5 ppm window (close masses). Correct = the bank's z(S) is higher in a's window than in b's.
z is computed over the full window and over that bank's top 25 (the list a claimant would carry).

python -m src.analysis.e180_uniq
"""
import numpy as np
import pandas as pd

c = pd.read_parquet('data/eval_e180/e180_eval/candidates.parquet')
c['b3'] = c[['sA', 'sB', 's0']].mean(1)
c['b7'] = c[['sA', 'sB', 's0', 's1', 's2', 's3', 's4']].mean(1)
truth = c[c.truth].set_index('molecule').ik14
for b in ('b3', 'b7'):
    g = c.groupby('molecule')[b]
    c[f'z_{b}'] = (c[b] - g.transform('mean')) / g.transform('std')
    r = g.rank(ascending=False, method='first')
    top = c[r <= 25]
    gt = top.groupby('molecule')[b]
    c[f't_{b}'] = np.nan
    c.loc[top.index, f't_{b}'] = (top[b] - gt.transform('mean')) / gt.transform('std')
key = c.set_index(['molecule', 'ik14'])
pairs = []
for a, S in truth.items():
    hits = c[(c.ik14 == S) & (c.molecule != a)].molecule.unique()
    for b in hits:
        row = dict(a=a, b=b)
        for col in ('z_b3', 'z_b7', 't_b3', 't_b7'):
            za, zb = key.at[(a, S), col], key.at[(b, S), col]
            row[col] = np.nan if (pd.isna(za) or pd.isna(zb)) else float(za > zb)
        pairs.append(row)
p = pd.DataFrame(pairs)
print(f'{len(p)} natural claimant pairs ({p.a.nunique()} true owners) among {truth.size} molecules')
print('right claimant chosen (full-window z):  3-model %.3f   7-model %.3f' % (p.z_b3.mean(), p.z_b7.mean()))
both = p.dropna(subset=['t_b3', 't_b7'])
print('right claimant, z over each top 25 (S in both lists, n=%d): 3-model %.3f   7-model %.3f' % (len(both), both.t_b3.mean(), both.t_b7.mean()))
print('disagreements full-window: 7 right/3 wrong %d, 3 right/7 wrong %d' % (((p.z_b7 == 1) & (p.z_b3 == 0)).sum(), ((p.z_b3 == 1) & (p.z_b7 == 0)).sum()))
