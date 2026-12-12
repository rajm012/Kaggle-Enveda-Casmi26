"""Training-free combinatorial fragmentation scorer (MetFrag-style) on the leak-free e180 GLACIER bed.

Why: every re-scorer in the 0.531 stack (ICEBERG, GLACIER, FPNets) is learned, and the board says their errors are
correlated. A bond-disconnection explainer has no training data, so it cannot leak on any panel, and it scores the
candidate's own connectivity against the observed peaks (isomer-specific, unlike formula/subformula scores).

Per candidate (RDKit, heavy atoms with their implicit H): every connected fragment reachable by removing <= MAXCUT
bonds; cost k = number of bonds crossing the fragment boundary. Ion m/z = neutral fragment + j*H + proton,
|j| <= max(k, 1). Per spectrum: peaks below precursor - 0.5, >= 0.5% of max, top 60, weight sqrt(I).
Each peak takes its cheapest explaining fragment (tol 10 ppm + 2 mDa). Scores (averaged over the molecule's spectra):
  frac  = explained weight / total weight
  pen   = sum w * 0.5**(k-1) / total
  cnt   = fraction of peaks explained
Output: data/eval_e180/e180_gl/frag_c<MAXCUT>.json = {variant: {mid: {smiles: score}}}, the GLACIER json format per variant.

.venv/bin/python -m src.analysis.e180_frag [maxcut=3] [procs=12]
"""
import json
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

PT = Chem.GetPeriodicTable()
RDLogger.DisableLog('rdApp.*')
D = Path('data/eval_e180/e180_gl')
H, PROTON = 1.007825032, 1.007276467
MAXCUT = int(sys.argv[1]) if len(sys.argv) > 1 else 3
PROCS = int(sys.argv[2]) if len(sys.argv) > 2 else 12


def fragments(smi, maxcut=MAXCUT, ion=PROTON):
    """-> (ion masses sorted, cost k per mass); ion = +PROTON for [M+H]+, -PROTON for [M-H]-."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    n = m.GetNumAtoms()
    am = np.array([PT.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H for a in m.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    nb = [[] for _ in range(n)]
    for bi, (a, b) in enumerate(bonds):
        nb[a].append((b, bi))
        nb[b].append((a, bi))
    seen = {}

    def comps(cut):
        lab = [-1] * n
        out = []
        for s in range(n):
            if lab[s] >= 0:
                continue
            st, mask = [s], 0
            lab[s] = s
            while st:
                u = st.pop()
                mask |= 1 << u
                for v, bi in nb[u]:
                    if lab[v] < 0 and bi not in cut:
                        lab[v] = s
                        st.append(v)
            out.append(mask)
        return out

    for r in range(0, maxcut + 1):
        for cut in combinations(range(len(bonds)), r):
            cs = set(cut)
            cc = comps(cs)
            if r and len(cc) == 1:
                continue
            for mask in cc:
                if mask in seen:
                    continue
                k = sum(1 for a, b in bonds if ((mask >> a) & 1) != ((mask >> b) & 1))
                seen[mask] = k
    mass, cost = [], []
    for mask, k in seen.items():
        idx = [i for i in range(n) if (mask >> i) & 1]
        mf = am[idx].sum()
        for j in range(-max(k, 1), max(k, 1) + 1):
            mass.append(mf + j * H + ion)
            cost.append(max(k, 1))
    mass, cost = np.array(mass), np.array(cost)
    o = np.argsort(mass)
    return mass[o], cost[o]


def prep(s):
    mz, it = np.asarray(s['mz'], float), np.asarray(s['it'], float)
    ok = mz < s['prec'] - 0.5
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return None
    ok = it >= 0.005 * it.max()
    mz, it = mz[ok], it[ok]
    top = np.argsort(-it)[:60]
    return mz[top], np.sqrt(it[top])


def score_one(spec, fr):
    mz, w = spec
    mass, cost = fr
    tol = mz * 10e-6 + 0.002
    lo = np.searchsorted(mass, mz - tol)
    hi = np.searchsorted(mass, mz + tol)
    best = np.array([cost[a:b].min() if b > a else 0 for a, b in zip(lo, hi)])
    hit = best > 0
    W = w.sum()
    return dict(frac=w[hit].sum() / W, pen=(w[hit] * 0.5 ** (best[hit] - 1)).sum() / W, cnt=hit.mean())


def work(x):
    specs = [p for p in (prep(s) for s in x['spectra']) if p is not None]
    out = {}
    for smi in x['cands']:
        fr = fragments(smi)
        if fr is None or not specs:
            continue
        sc = [score_one(s, fr) for s in specs]
        out[smi] = {k: float(np.mean([d[k] for d in sc])) for k in sc[0]}
    return x['mid'], out


def main():
    data = json.load(open(D / 'in.json'))
    res = {}
    with Pool(PROCS) as p:
        for i, (mid, out) in enumerate(p.imap_unordered(work, data, chunksize=2)):
            res[mid] = out
            if i % 50 == 0:
                print(i, len(data), flush=True)
    var = {}
    for mid, out in res.items():
        for smi, d in out.items():
            for k, v in d.items():
                var.setdefault(k, {}).setdefault(mid, {})[smi] = v
    json.dump(var, open(D / f'frag_c{MAXCUT}.json', 'w'))
    print('done', len(res))


if __name__ == '__main__':
    main()
