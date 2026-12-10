"""Arm c: a frag-aware rank-1 swap for lists the 0.531's arms leave alone (e180, leak-free).

Inside the leader's same-formula group of the final top 25 (e160 ft submission, rank 1 kept), z-score every scorer over
the group (leader included) and ask when a challenger should take rank 1:
  fused = z(base order) + sum lam_k z(k) over ICE, GLACIER (k7last), V10, V9, CP, V11 (CUR weights) + 0.5 z(frag pen)
Conditions are layered (fused margin > 0, then GL & ICE agree, then frag agrees, then >= 3/4 neural agree). Lists where
arm b (cap 30) already fires are excluded. Reports fires, right (challenger is truth), wrong (leader was truth), net d_rr
at several caps ordered by the fused margin.

Caveat: e180 leaders come from the FPNet bank (~36% right), weaker than test leaders, so precision here is optimistic.
The useful number is right vs wrong among fires: a test leader is stronger, so `wrong` would grow there.

python -m src.analysis.e180_armc
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.e180_e160 import CUR, KEYS, arm_b, formula_map, rr, z1

D = Path('data/eval_e180')
NEUR = ('_v10_out', '_v9_out', '_cp_out', '_v11_out')


def main():
    L = pd.read_parquet(D / 'e180_gl/lists.parquet').sort_values(['molecule', 'rank'])
    truth = L[L.truth].set_index('molecule').smiles.to_dict()
    S = json.load(open(D / 'e160_ft/scores.json'))
    S['_gl_out'] = json.load(open(D / 'e180_gl/gl_k7last.json'))
    S['_ice_out'] = json.load(open(D / 'e180_gl/ice.json'))
    FR = json.load(open(D / 'e180_gl/frag_c3.json'))['pen']
    sub = pd.read_csv(D / 'e160_ft/submission.csv', dtype=str, keep_default_na=False)
    final = {m: x.split(';') for m, x in zip(sub.molecule_id, sub.smiles)}
    fm = formula_map(sorted({s for l in final.values() for s in l} | set(L.smiles.dropna())))
    ab, _ = arm_b(final, fm, S, truth, cap=10 ** 6)
    armb_mols = set(ab.head(30).molecule)

    rows = []
    for m, lst in final.items():
        top = lst[:25]
        if len(top) < 2 or m in armb_mols:
            continue
        L0 = top[0]
        grp = [i for i, s in enumerate(top) if fm.get(s) == fm.get(L0)]
        if len(grp) < 2:
            continue
        smis = [top[i] for i in grp]
        Z = {k: z1([(S[k].get(m, {}) or {}).get(s) for s in smis]) for k in KEYS}
        has = {k: np.array([(S[k].get(m, {}) or {}).get(s) is not None for s in smis]) for k in KEYS}
        zf = z1([(FR.get(m, {}) or {}).get(s) for s in smis])
        hf = np.array([(FR.get(m, {}) or {}).get(s) is not None for s in smis])
        fused = z1([1.0 / (i + 1) for i in grp]) + sum(l * Z[k] for k, l in zip(KEYS, CUR)) + 0.5 * zf
        j = int(np.argmax(fused[1:])) + 1
        c = smis[j]
        d = lambda k: (Z[k][j] - Z[k][0]) if (has[k][j] and has[k][0]) else np.nan
        new = [c, L0] + [s for s in lst if s not in (c, L0)]
        rows.append(dict(
            molecule=m, margin=fused[j] - fused[0], gl=d('_gl_out'), ice=d('_ice_out'),
            frag=(zf[j] - zf[0]) if (hf[j] and hf[0]) else np.nan,
            n_neur=sum(np.isfinite(d(k)) and d(k) > 0 for k in NEUR),
            right=c == truth.get(m), wrong=L0 == truth.get(m), d_rr=rr(new, truth.get(m)) - rr(lst, truth.get(m))))
    r = pd.DataFrame(rows).sort_values('margin', ascending=False)
    print(f'lists with a same-formula challenger, arm b (cap 30) excluded: {len(r)}; '
          f'leader right {r.wrong.mean():.3f}, best challenger right {r.right.mean():.3f}')
    conds = {
        'margin>0': r.margin > 0,
        '+GL&ICE': (r.margin > 0) & (r.gl > 0) & (r.ice > 0),
        '+GL&ICE&frag': (r.margin > 0) & (r.gl > 0) & (r.ice > 0) & (r.frag > 0),
        '+GL&ICE&frag&neur>=3': (r.margin > 0) & (r.gl > 0) & (r.ice > 0) & (r.frag > 0) & (r.n_neur >= 3),
        'GL&ICE&frag, no neur': (r.margin > 0) & (r.gl > 0) & (r.ice > 0) & (r.frag > 0) & (r.n_neur <= 1),
    }
    out = []
    for name, mk in conds.items():
        f = r[mk.fillna(False)]
        for cap in (10, 20, 40, None):
            t = f if cap is None else f.head(cap)
            out.append(dict(cond=name, cap=cap or 'all', fires=len(t), right=int(t.right.sum()), wrong=int(t.wrong.sum()),
                            net_drr=round(t.d_rr.sum(), 3), per_391=round(t.d_rr.sum() / 391, 4)))
    tab = pd.DataFrame(out)
    print(tab.to_string(index=False))
    Path('data/val').mkdir(exist_ok=True)
    tab.to_csv('data/val/e180_armc.csv', index=False)
    r.to_csv('data/val/e180_armc_rows.csv', index=False)


if __name__ == '__main__':
    main()
