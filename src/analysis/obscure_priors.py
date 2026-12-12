"""Evaluate candidate priors on real held-out natural products (output of scripts/eval/obscure_np_eval.py).

Answers come from the fold-safe FPNet's held-out fold, in four PubMed strata; each is ranked within its full
PubChem window (+-5 ppm, one row per InChIKey-14). S = z(fp) + lam*pop + mu*plant + nu*np, with pop = ln(1+SID) +
ln(1+PMID) as in the pipeline.
python -m src.analysis.obscure_priors [--dir data/eval_obscure/obscure_eval]
"""
import argparse

import numpy as np
import pandas as pd


def mrr_by(c, s, strata):
    c = c.assign(s=s).sort_values(['molecule', 's'], ascending=[True, False])
    c['r'] = c.groupby('molecule').cumcount() + 1
    t = c[c.truth].groupby('molecule').r.min()
    rr = pd.Series(np.where(t <= 25, 1 / t, 0.0), index=t.index)
    return rr.groupby(strata.reindex(rr.index)).mean(), rr.mean()


def main(d):
    c = pd.read_parquet(f'{d}/candidates.parquet')
    m = pd.read_parquet(f'{d}/molecules.parquet').set_index('molecule')
    c['pop'] = c.lsid.astype(float) + c.lpmid.astype(float)
    c['npf'] = (c.np > 0).astype(float)
    c['plantf'] = c.plant.astype(float)
    g = c.groupby('molecule').score
    c['z'] = (c.score - g.transform('mean')) / (g.transform('std') + 1e-6)
    tr = c[c.truth].set_index('molecule')
    print('truth by stratum: plant share, NP-flag share, median pop | window plant / NP share')
    print(pd.DataFrame(dict(plant=tr.plantf.groupby(m.stratum).mean(), npflag=tr.npf.groupby(m.stratum).mean(),
                            pop=tr['pop'].groupby(m.stratum).median(), window=m.window.groupby(m.stratum).median())).round(2).to_string())
    print(f'window: plant {c.plantf.mean():.3f}, NP {c.npf.mean():.3f}\n')
    forms = {'fingerprint only': lambda x: x.z}
    for lam in (0.05, 0.1, 0.15, 0.25, 0.4):
        forms[f'z+{lam}pop'] = lambda x, lam=lam: x.z + lam * x['pop']
    forms['z+0.15pop+1np (pipeline-like)'] = lambda x: x.z + 0.15 * x['pop'] + 1.0 * x.npf
    for mu, nu in ((0.5, 0.5), (1, 1), (1, 2), (2, 2)):
        forms[f'z+{mu}plant+{nu}np'] = lambda x, mu=mu, nu=nu: x.z + mu * x.plantf + nu * x.npf
    for lam in (0.05, 0.1, 0.15):
        for mu, nu in ((1, 1), (1, 2)):
            forms[f'z+{lam}pop+{mu}plant+{nu}np'] = lambda x, lam=lam, mu=mu, nu=nu: x.z + lam * x['pop'] + mu * x.plantf + nu * x.npf
    rows = []
    for name, f in forms.items():
        by, allm = mrr_by(c, f(c), m.stratum)
        rows.append(dict(form=name, **{f'pubmed {k}': round(v, 3) for k, v in by.items()}, all=round(allm, 3)))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/eval_obscure/obscure_eval')
    main(ap.parse_args().dir)
