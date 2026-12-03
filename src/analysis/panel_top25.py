"""How much of the obscure-answer loss a re-rank of an existing top-25 can recover (NP panel PubChem windows).
python -m src.analysis.panel_top25
"""
import numpy as np
import pandas as pd

from src.analysis.panel_priors import load


def ranks(d, s):
    d = d.assign(s=s).sort_values(['molecule', 's'], ascending=[True, False])
    d['r'] = d.groupby('molecule').cumcount() + 1
    return d


def main():
    c = load()
    n = c.molecule.nunique()
    med = c.groupby('molecule')['pop'].transform('median')
    obs = c.assign(pop=np.where(c['truth'], med, c['pop']))
    for name, d in (('documented', c), ('obscured', obs)):
        a = ranks(d, d['z'] + 0.15 * d['pop'] + 1.0 * d['np'])
        t = a[a.truth].groupby('molecule').r.min()
        top = a[a.r <= 25]
        for wplant, wnp, wpop in ((1, 1, 0), (1, 1, -0.15), (2, 2, 0)):
            b = ranks(top, top['z'] + wplant * top['plant'] + wnp * top['np'] + wpop * top['pop'])
            tb = b[b.truth].groupby('molecule').r.min()
            print(f'{name:10s} pipeline-like: MRR {(1 / t[t <= 25]).sum() / n:.3f}, answer in top25 {(t <= 25).sum() / n:.3f} '
                  f'| rerank top25 plant{wplant} np{wnp} pop{wpop:+}: MRR {(1 / tb).sum() / n:.3f}')


if __name__ == '__main__':
    main()
