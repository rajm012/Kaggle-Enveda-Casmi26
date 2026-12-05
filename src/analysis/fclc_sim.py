"""Rank-1 unlock rules on top of the KEEP1 simulator fusion (0.523's FCLC and looser versions), same two scenarios as
src.analysis.fuse_sim ('famous' replay as is; 'undocumented' = answer at a random slot of its isomer group, 20 seeds).

FCLC (0.523): if library_max < 0.75, the rank-1 isomer group is fully scored by ICE and GLACIER, both pick the same
member j at rank 2..MAX_RANK, each with margin >= MIN_GAP and >= REL_GAP * score_j over the runner-up, and (optionally)
j was the main engine's rank 1 -> move j to rank 1. The engine-1 condition is not simulable in 'undocumented' (the
evidence comes from the famous run), so the looser rules drop it.

python -m src.analysis.fclc_sim
"""
import json
import random

import numpy as np
import pandas as pd

from src.analysis import fuse_sim as F

RULES = {
    'none': None,
    'FCLC 0.523 (no engine-1 cond.)': dict(max_rank=3, gap=0.04, rel=0.15),
    'max rank 5': dict(max_rank=5, gap=0.04, rel=0.15),
    'gap 0.02 / rel 0.08': dict(max_rank=3, gap=0.02, rel=0.08),
    'max rank 5, gap 0.02 / rel 0.08': dict(max_rank=5, gap=0.02, rel=0.08),
    'max rank 25, gap 0.04 / rel 0.15': dict(max_rank=25, gap=0.04, rel=0.15),
    'max rank 25, gap 0.08 / rel 0.25': dict(max_rank=25, gap=0.08, rel=0.25),
}


def fclc(L, fms, ice, gl, lib, r):
    if r is None or len(L) < 2 or not (lib < 0.75):
        return L
    grp = [i for i in range(len(L)) if fms[i] == fms[0]]
    if len(grp) < 2:
        return L
    a = {i: F.clean(ice.get(L[i])) for i in grp}; b = {i: F.clean(gl.get(L[i])) for i in grp}
    if any(a[i] is None or b[i] is None for i in grp):
        return L
    ia = max(grp, key=a.get); ib = max(grp, key=b.get)
    if ia != ib or ia == 0 or ia >= r['max_rank']:
        return L
    for s in (a, b):
        ru = max(s[i] for i in grp if i != ia); g = s[ia] - ru
        if g < r['gap'] or g < r['rel'] * max(s[ia], 1e-8):
            return L
    return [L[ia]] + L[:ia] + L[ia + 1:]


def main():
    cache = json.load(open('data/val/ik14_cache.json'))
    ans = pd.read_csv('data/replay/answers.csv', dtype=str)
    truth = {m: cache[s] for m, s in zip(ans.molecule_id, ans.normalized_smiles)}
    sub = pd.read_csv(f'{F.W}/fw_in/novt_ovl.csv', dtype=str, keep_default_na=False)
    ice = json.load(open(f'{F.W}/ice_work/ice_out.json')); gl = json.load(open(f'{F.W}/gl_work/gl_out.json'))
    ev = pd.read_parquet(f'{F.W}/frozen_candidate_evidence.parquet')
    lib = ev.groupby('molecule_id').library_max.max().to_dict()
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    fc = {}

    def fm(s):
        if s not in fc:
            m = Chem.MolFromSmiles(s); fc[s] = CalcMolFormula(m) if m else ''
        return fc[s]
    mols = [(m, L, [fm(s) for s in L], ice.get(m) or {}, gl.get(m) or {}, float(lib.get(m, 1.0)))
            for m, x in zip(sub.molecule_id, sub.iloc[:, 1]) for L in [[t for t in x.split(';') if t][:25]]]

    def rr(m, L):
        ks = [cache.get(s) for s in L]
        return 1.0 / (ks.index(truth[m]) + 1) if truth[m] in ks else 0.0

    def shuffle(m, L, fms, rng):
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
    rows = []
    for scen, seeds in (('famous', [0]), ('undocumented', range(20))):
        for seed in seeds:
            rng = random.Random(seed)
            data = []
            for m, L, f, a, b, lb in mols:
                L2, f2 = shuffle(m, L, f, rng) if scen != 'famous' else (L, f)
                data.append((m, L2, f2, a, b, lb))
            for lam in (0.75, 1.5):
                fused = [(m, F.rerank(L, f, [a, b], [lam, lam], True), a, b, lb) for m, L, f, a, b, lb in data]
                fused = [(m, L2, [fm(s) for s in L2], a, b, lb) for m, L2, a, b, lb in fused]
                for name, r in RULES.items():
                    out = [fclc(L, f, a, b, lb, r) for m, L, f, a, b, lb in fused]
                    v = np.mean([rr(m, L) for (m, *_), L in zip(fused, out)])
                    sw = np.mean([L[0] != o[0] for (_, L, *_), o in zip(fused, out)])
                    rows.append(dict(scen=scen, lam=lam, rule=name, mrr=v, swapped=sw))
    t = pd.DataFrame(rows).groupby(['lam', 'rule', 'scen'])[['mrr', 'swapped']].mean().unstack('scen').round(4)
    print(t.to_string())


if __name__ == '__main__':
    main()
