"""The deployable form: re-rank a final top-25 by -ln(rank) + a*plant + b*np (only ranks are known in the final list).

1) PubChem windows: base order = pipeline-like z + 0.15 pop + 1.0 np, on documented and obscured answers.
2) The public pipeline's real main lists (main_candidates, scenarios with the answer in the pool): a do-no-harm check.
python -m src.analysis.panel_rankrerank
"""
import numpy as np
import pandas as pd

from src.analysis.panel_priors import K, load
from src.analysis.panel_top25 import ranks

M = 'data/external/dmitriigluzdov__casmi26-natural-product-panel-benchmark/main_candidates.parquet'
GRID = ((0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (1.5, 1.0), (2.0, 2.0))


def rr(t, n):
    return float((1 / t[t <= 25]).sum() / n)


def main():
    c = load()
    n = c.molecule.nunique()
    med = c.groupby('molecule')['pop'].transform('median')
    obs = c.assign(pop=np.where(c['truth'], med, c['pop']))
    print('PubChem windows, base = pipeline-like order, re-rank its top 25 by -ln(rank) + a*plant + b*np')
    for name, d in (('documented', c), ('obscured', obs)):
        a = ranks(d, d['z'] + 0.15 * d['pop'] + 1.0 * d['np'])
        top = a[a.r <= 25].copy()
        base = rr(top[top.truth].groupby('molecule').r.min(), n)
        out = [f'{name:10s} base {base:.3f}']
        for wp, wn in GRID:
            b = ranks(top, -np.log(top.r) + wp * top['plant'] + wn * top['np'])
            out.append(f'p{wp}/n{wn} {rr(b[b.truth].groupby("molecule").r.min(), n):.3f}')
        print('  '.join(out))

    m = pd.read_parquet(M, columns=['scenario', 'molecule', 'rank', 'candidate_key', 'is_truth'])
    m['scenario'] = m.scenario.astype(str)
    m['molecule'] = m.molecule.astype(str)
    g = pd.read_parquet(f'{K}/lotus_structure_genus.parquet', columns=['ik14', 'kingdom'])
    plant = set(g.loc[g.kingdom.astype(str).str.contains('Archaeplastida', na=False), 'ik14'])
    npk = set(pd.read_parquet(f'{K}/natural_products.parquet', columns=['ik14']).ik14) | set(g.ik14)
    m['plant'] = m.candidate_key.str[:14].isin(plant).astype(float)
    m['np'] = m.candidate_key.str[:14].isin(npk).astype(float)
    m = m[m['rank'] <= 25].rename(columns={'rank': 'r', 'is_truth': 'truth'})
    print('\nPublic main lists (top 25), re-rank by -ln(rank) + a*plant + b*np   [np here = LOTUS/NPAtlas only]')
    for sc, d in m.groupby('scenario'):
        n2 = d.molecule.nunique()
        out = [f'{sc:32s} base {rr(d[d.truth].groupby("molecule").r.min(), n2):.3f}']
        for wp, wn in GRID:
            b = ranks(d, -np.log(d.r) + wp * d['plant'] + wn * d['np'])
            out.append(f'p{wp}/n{wn} {rr(b[b.truth].groupby("molecule").r.min(), n2):.3f}')
        print('  '.join(out))


if __name__ == '__main__':
    main()
