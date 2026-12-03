"""Offline test of candidate priors on the NP panel's PubChem windows (labelled, no GPU).

For each of the 250 panel molecules, the panel ships its full 10-ppm PubChem window with FPNet A+B scores, the
truth flag and documentation counts. We score S = z(fpnet) + lam * pop + mu * plant + nu * np and report MRR@25:
  - as is (panel answers are well documented), and
  - "obscured": the truth's documentation set to the median of its window, which mimics the hidden molecules that
    are in PubChem but rarely studied (the class where the documentation prior fails).
plant = structure reported from plants (LOTUS kingdom Archaeplastida) in LOTUS (knowledge table, by connectivity block); np = any NP-database flag.

python -m src.analysis.panel_priors
"""
from __future__ import annotations

import numpy as np
import pandas as pd

P = 'data/external/dmitriigluzdov__casmi26-natural-product-panel-benchmark/pubchem_candidates.parquet'
K = 'data/external/dmitriigluzdov__casmi26-natural-product-knowledge-table'


def load():
    c = pd.read_parquet(P, columns=['molecule', 'fpnet_score', 'connectivity', 'scorer_key', 'is_truth',
                                    'log_substances', 'log_pubmed', 'np_flags'])
    c['molecule'] = c.molecule.astype(str)
    c['ik14'] = c.connectivity.str[:14]
    g = pd.read_parquet(f'{K}/lotus_structure_genus.parquet', columns=['ik14', 'kingdom', 'n_references'])
    plant = set(g.loc[g.kingdom.astype(str).str.contains('Archaeplastida', na=False), 'ik14'])
    anyk = set(g.ik14)
    c['plant'] = c.ik14.isin(plant).astype(np.float32)
    c['lotus'] = c.ik14.isin(anyk).astype(np.float32)
    c['np'] = (c.np_flags > 0).astype(np.float32)
    c['pop'] = c.log_substances.fillna(0) + c.log_pubmed.fillna(0)
    # one row per scored identity (max FPNet over stereo/rows), truth if any row is truth
    c = (c.sort_values('fpnet_score', ascending=False)
          .groupby(['molecule', 'scorer_key'], sort=False, observed=True)
          .agg(fp=('fpnet_score', 'first'), truth=('is_truth', 'max'), pop=('pop', 'max'), plant=('plant', 'max'),
               lotus=('lotus', 'max'), np=('np', 'max')).reset_index())
    grp = c.groupby('molecule').fp
    c['z'] = (c.fp - grp.transform('mean')) / (grp.transform('std') + 1e-6)
    return c


def mrr(c, s):
    c = c.assign(s=s)
    c = c.sort_values(['molecule', 's'], ascending=[True, False])
    c['r'] = c.groupby('molecule').cumcount() + 1
    t = c[c.truth].groupby('molecule').r.min()
    return float((1.0 / t[t <= 25]).sum() / c.molecule.nunique()), float((t == 1).mean() * len(t) / c.molecule.nunique())


def main():
    c = load()
    n = c.molecule.nunique()
    tr = c[c.truth]
    print(f'{n} molecules, {len(c):,} identities; truth: plant {tr["plant"].mean():.2f}, any LOTUS {tr["lotus"].mean():.2f}, '
          f'NP flag {tr["np"].mean():.2f} | window: plant {c["plant"].mean():.3f}, LOTUS {c["lotus"].mean():.3f}, NP {c["np"].mean():.3f}')
    # obscured copy: the truth's documentation replaced by its window median
    med = c.groupby('molecule')['pop'].transform('median')
    obs = c.assign(pop=np.where(c['truth'], med, c['pop']))
    rows = []
    for lam in (0.0, 0.15, 0.25, 0.5):
        for mu in (0.0, 0.5, 1.0, 2.0):
            for nu in (0.0, 0.5):
                r = dict(lam=lam, mu=mu, nu=nu)
                for name, d in (('documented', c), ('obscured', obs)):
                    m, t1 = mrr(d, d['z'] + lam * d['pop'] + mu * d['plant'] + nu * d['np'])
                    r[f'{name}_mrr'] = round(m, 3)
                    r[f'{name}_top1'] = round(t1, 3)
                rows.append(r)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()
