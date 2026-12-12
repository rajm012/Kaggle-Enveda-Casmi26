# ==== OUR ADDITION: training-free MetFrag-style fragmentation score (src/analysis/e180_frag.py, 'pen', 3 cuts) ====
# Top-level defs so a fork Pool can resolve them. RDKit + numpy only; no training, no dataset.
from itertools import combinations as _fr_comb
_FR_H, _FR_PROTON = 1.007825032, 1.007276467
_FR_ION = {'[M+H]+': _FR_PROTON, '[M-H]-': -_FR_PROTON}
_FR_LAM = 0.5


def _fr_fragments(smi, maxcut=3):
    """-> (neutral fragment masses incl. j*H shifts, sorted; cost k per mass) or None."""
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    n = m.GetNumAtoms()
    am = _ig_np.array([pt.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * _FR_H for a in m.GetAtoms()])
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
        for cut in _fr_comb(range(len(bonds)), r):
            cc = comps(set(cut))
            if r and len(cc) == 1:
                continue
            for mask in cc:
                if mask in seen:
                    continue
                seen[mask] = sum(1 for a, b in bonds if ((mask >> a) & 1) != ((mask >> b) & 1))
    mass, cost = [], []
    for mask, k in seen.items():
        mf = am[[i for i in range(n) if (mask >> i) & 1]].sum()
        kk = max(k, 1)
        for j in range(-kk, kk + 1):
            mass.append(mf + j * _FR_H)
            cost.append(kk)
    mass, cost = _ig_np.array(mass), _ig_np.array(cost)
    o = _ig_np.argsort(mass)
    return mass[o], cost[o]


def _fr_prep(mz, it, prec):
    mz, it = _ig_np.asarray(mz, float), _ig_np.asarray(it, float)
    ok = mz < prec - 0.5
    mz, it = mz[ok], it[ok]
    if not len(mz) or not it.max() > 0:
        return None
    ok = it >= 0.005 * it.max()
    mz, it = mz[ok], it[ok]
    top = _ig_np.argsort(-it)[:60]
    return mz[top], _ig_np.sqrt(it[top])


def _fr_pen(spec, fr):
    mz, w, ion = spec
    mass, cost = fr
    q = mz - ion
    tol = mz * 10e-6 + 0.002
    lo = _ig_np.searchsorted(mass, q - tol)
    hi = _ig_np.searchsorted(mass, q + tol)
    best = _ig_np.array([cost[a:b].min() if b > a else 0 for a, b in zip(lo, hi)])
    hit = best > 0
    return float((w[hit] * 0.5 ** (best[hit] - 1)).sum() / w.sum())


def _fr_job(x):
    mid, specs, cands = x
    out = {}
    for smi in cands:
        try:
            fr = _fr_fragments(smi)
        except Exception:
            fr = None
        if fr is None:
            continue
        out[smi] = float(_ig_np.mean([_fr_pen(s, fr) for s in specs]))
    return mid, out
# =====================================================================================================================
