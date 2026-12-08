"""Composition-only e160 weight grid (sum of weights held at 1.0, ft GLACIER, KEEP1) on e180, and where the
unnormalised GL .75 gain comes from.  python -m src.analysis.e180_e160_comp"""
import json, numpy as np, pandas as pd
from src.analysis.e180_e160 import fuse, rr, formula_map, KEYS, D
L = pd.read_parquet(D / 'e180_gl/lists.parquet').sort_values(['molecule', 'rank'])
truth = L[L.truth].set_index('molecule').smiles.to_dict()
inp = L.groupby('molecule', sort=False).smiles.apply(list).to_dict()
fm = formula_map(L.smiles.dropna().unique())
S = json.load(open(D / 'e160_ft/scores.json'))
mols = list(inp)
dicts = lambda m: [S[k].get(m, {}) or {} for k in KEYS]
G = {'A current': (.25, .25, .22, .10, .10, .08), 'B GL.75 norm': (.167, .500, .147, .067, .067, .053),
     'C GL1.0 norm': (.143, .571, .126, .057, .057, .046), 'D ICE.20 GL.40': (.20, .40, .176, .08, .08, .064),
     'GL.75 unnorm (sum 1.5)': (.25, .75, .22, .10, .10, .08)}
R = {n: np.array([rr(fuse(inp[m], fm, dicts(m), l), truth.get(m)) for m in mols]) for n, l in G.items()}
idx = np.random.default_rng(0).integers(0, len(mols), (4000, len(mols)))
print('sum of weights:', {n: round(sum(l), 3) for n, l in G.items()})
for n, r in R.items():
    d = r - R['A current']; bs = d[idx].mean(1)
    print(f'{n:24s} mrr {r.mean():.4f}  d {d.mean():+.4f} [{np.quantile(bs,.025):+.4f}, {np.quantile(bs,.975):+.4f}]  up {(d>0).sum()} down {(d<0).sum()}')
# split of the unnormalised GL .75 gain: lists where GL alone ranks the truth better (within its formula group of ranks 2-25)
# than the neural scorers' weighted sum does ("GL-driven") vs the rest
def zz(v):
    a = np.array([np.nan if x is None else float(x) for x in v]); ok = np.isfinite(a); o = np.zeros(len(a))
    if ok.sum() >= 2 and a[ok].std(ddof=1) > 0: o[ok] = (a[ok] - a[ok].mean()) / a[ok].std(ddof=1)
    return o
gld = []
for m in mols:
    t = truth.get(m); lst = inp[m]
    if t is None or t not in lst[1:25]: gld.append(None); continue
    grp = [s for s in lst[1:25] if fm[s] == fm[t]]
    if len(grp) < 2: gld.append(None); continue
    d6 = dicts(m); ti = grp.index(t)
    gz = zz([d6[1].get(s) for s in grp])
    nz = sum(l * zz([d.get(s) for s in grp]) for d, l in zip(d6[2:], (.22, .10, .10, .08)))
    gld.append(int((gz > gz[ti]).sum()) < int((nz > nz[ti]).sum()))
gld = np.array(gld, dtype=object)
d = R['GL.75 unnorm (sum 1.5)'] - R['A current']; dB = R['B GL.75 norm'] - R['A current']
for lab, mask in (('GL ranks truth better than neural', gld == True), ('neural ranks truth >= GL', gld == False), ('truth not in a group of ranks 2-25', np.array([g is None for g in gld]))):
    print(f'{lab:36s} n {mask.sum():3d} | GL.75 unnorm sum d {d[mask].sum():+.2f} (up {(d[mask]>0).sum()} down {(d[mask]<0).sum()}) | B sum d {dB[mask].sum():+.2f} (up {(dB[mask]>0).sum()} down {(dB[mask]<0).sum()})')
