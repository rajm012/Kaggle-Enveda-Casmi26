"""Main-list (pool) re-ordering on real held-out natural products.

The PubChem channel skips pool structures, and 94% of held-out NP answers (99.4% of NP-flagged PubChem rows) are in
the v2 pool, so obscure NPs are ranked by the main list: z(ranker) + 0.15 * pop. Here the fold-safe fingerprint
score stands in for the ranker, restricted to the pool members of each +-5 ppm window.
python -m src.analysis.obscure_pool
"""
import glob

import numpy as np
import pandas as pd

from src.analysis.obscure_priors import mrr_by

D = 'data/eval_obscure/obscure_eval'


def main():
    pm = glob.glob('data/external/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/**/casmi26-v2-pool/pool_meta.parquet',
                   recursive=True)[0]
    pool = pd.read_parquet(pm, columns=['key', 'src', 'np_likeness'])
    pool['ik14'] = pool.key.str[:14]
    pool = pool.drop_duplicates('ik14').set_index('ik14')
    c = pd.read_parquet(f'{D}/candidates.parquet')
    m = pd.read_parquet(f'{D}/molecules.parquet').set_index('molecule')
    c = c[c.ik14.isin(pool.index)].copy()
    c = c[c.molecule.isin(c.loc[c.truth, 'molecule'])]
    c['src'] = c.ik14.map(pool.src)
    c['npl'] = c.ik14.map(pool.np_likeness).astype(float).fillna(0)
    c['pop'] = c.lsid.astype(float) + c.lpmid.astype(float)
    c['npf'] = (c.np > 0).astype(float)
    c['plantf'] = c.plant.astype(float)
    g = c.groupby('molecule').score
    c['z'] = (c.score - g.transform('mean')) / (g.transform('std') + 1e-6)
    n = c.molecule.nunique()
    tr = c[c.truth]
    print(f'{n} molecules with the answer in the pool; median pool window {c.groupby("molecule").size().median():.0f}')
    print('pool window src mix:', c.src.astype(str).value_counts(normalize=True).round(3).head(6).to_dict())
    print(f'answer: NP flag {tr.npf.mean():.2f}, plant {tr.plantf.mean():.2f} | window: NP {c.npf.mean():.2f}, plant {c.plantf.mean():.2f}')
    forms = {'fingerprint only': c.z}
    for lam in (0.05, 0.1, 0.15, 0.25, 0.4):
        forms[f'z+{lam}pop (main list uses 0.15)'] = c.z + lam * c['pop']
    for lam in (0.0, 0.1, 0.15):
        for mu, nu in ((0.5, 0.0), (1.0, 0.0), (0.5, 0.5), (1.0, 1.0)):
            forms[f'z+{lam}pop+{mu}plant+{nu}np'] = c.z + lam * c['pop'] + mu * c.plantf + nu * c.npf
    rows = []
    for name, s in forms.items():
        by, allm = mrr_by(c, s, m.stratum)
        rows.append(dict(form=name, **{f'pm {k}': round(v, 3) for k, v in by.items()}, all=round(allm, 3)))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
