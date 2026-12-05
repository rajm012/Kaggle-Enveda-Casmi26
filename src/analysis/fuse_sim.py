"""How much simulator weight below rank 1 (the 0.520 -> 0.523 lineage: lam 0.5 -> 0.65 -> 0.75, rank 1 locked)?

Reimplements gl_fuse.rerank_multi (z(base) + sum lam * z(simulator) inside same-formula groups of the top 25, put back
into the group's slots) on the replay's 0.520-equivalent lists with the ICE / GLACIER scores computed for them.
Two scenarios: 'famous' = the replay as is (documentation ranks the famous answer first in its isomer group), and
'undocumented' = the answer is moved to a random slot of its own isomer group (documentation carries no information
about it, as for an obscure hidden answer; the other members keep their order). 20 seeds.

python -m src.analysis.fuse_sim
"""
import json
import math
import random

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
W = 'data/replay/work_0517'


def z(vals):
    xs = [v for v in vals if v is not None]
    if len(xs) < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / len(xs); sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
    return [0.0] * len(vals) if not sd > 0 else [((v - mu) / sd) if v is not None else 0.0 for v in vals]


def clean(v):
    try:
        return float(v) if v is not None and math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def rerank(L, fms, sims, lams, keep1=True, top_n=25):
    start = 1 if keep1 and len(L) > 2 else 0
    idx_all = list(range(start, min(top_n, len(L))))
    base = {i: 1.0 / (i + 1) for i in idx_all}
    order = list(range(len(L)))
    groups = {}
    for i in idx_all:
        groups.setdefault(fms[i], []).append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        cols = [[clean(s.get(L[i])) for i in idx] for s in sims]
        if not any(sum(v is not None for v in c) >= 2 for c in cols):
            continue
        fused = z([base[i] for i in idx])
        for c, lam in zip(cols, lams):
            if sum(v is not None for v in c) >= 2:
                fused = [a + lam * b for a, b in zip(fused, z(c))]
        fused = [round(x / 1e-9) for x in fused]
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return [L[i] for i in order]


def main():
    cache = json.load(open('data/val/ik14_cache.json'))
    ans = pd.read_csv('data/replay/answers.csv', dtype=str)
    truth = {m: cache[s] for m, s in zip(ans.molecule_id, ans.normalized_smiles)}
    sub = pd.read_csv(f'{W}/fw_in/novt_ovl.csv', dtype=str, keep_default_na=False)
    ice = json.load(open(f'{W}/ice_work/ice_out.json')); gl = json.load(open(f'{W}/gl_work/gl_out.json'))
    fcache = {}

    def fm(s):
        if s not in fcache:
            m = Chem.MolFromSmiles(s); fcache[s] = CalcMolFormula(m) if m else ''
        return fcache[s]
    mols = []
    for m, x in zip(sub.molecule_id, sub.iloc[:, 1]):
        L = [t for t in x.split(';') if t][:25]
        mols.append((m, L, [fm(s) for s in L], [ice.get(m) or {}, gl.get(m) or {}]))

    def rr(m, L):
        ks = [cache.get(s) for s in L]
        return 1.0 / (ks.index(truth[m]) + 1) if truth[m] in ks else 0.0

    def shuffle_truth(m, L, fms, rng):
        ks = [cache.get(s) for s in L]
        if truth[m] not in ks:
            return L, fms
        t = ks.index(truth[m]); grp = [i for i in range(len(L)) if fms[i] == fms[t]]
        if len(grp) < 2:
            return L, fms
        rest = [i for i in grp if i != t]; j = rng.randrange(len(grp)); new = rest[:j] + [t] + rest[j:]
        L2, f2 = list(L), list(fms)
        for slot, src in zip(grp, new):
            L2[slot], f2[slot] = L[src], fms[src]
        return L2, f2
    grid = [0.0, 0.5, 0.65, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    rows = []
    for scen in ('famous', 'undocumented'):
        for seed in (range(1) if scen == 'famous' else range(20)):
            rng = random.Random(seed)
            data = [(m, *shuffle_truth(m, L, f, rng), s) if scen != 'famous' else (m, L, f, s) for m, L, f, s in mols]
            for lam in grid:
                for keep1 in (True, False):
                    v = np.mean([rr(m, rerank(L, f, s, [lam, lam], keep1)) for m, L, f, s in data])
                    rows.append(dict(scen=scen, seed=seed, lam=lam, keep1=keep1, mrr=v))
    t = pd.DataFrame(rows).groupby(['scen', 'keep1', 'lam']).mrr.mean().unstack('lam').round(4)
    print(t.to_string())
    t.to_csv('data/val/fuse_sim.csv')


if __name__ == '__main__':
    main()
