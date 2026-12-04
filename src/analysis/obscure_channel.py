"""The PubChem channel's actual prior vs added plant / NP terms, on real held-out natural products.

Channel (frozen pipeline, Section 2): S = z + 0.15 * (pop + 1.0*np + 0.5*ln(1+LOTUS refs) + 0.5*ln(1+synonyms))
(the +0.5 spectral-library depositor bonus is omitted: no source mask in the eval rows).
python -m src.analysis.obscure_channel
"""
import numpy as np
import pandas as pd

from src.analysis.obscure_priors import mrr_by

D = 'data/eval_obscure/obscure_eval'


def main():
    c = pd.read_parquet(f'{D}/candidates.parquet')
    m = pd.read_parquet(f'{D}/molecules.parquet').set_index('molecule')
    c['pop'] = c.lsid.astype(float) + c.lpmid.astype(float)
    c['npf'] = (c.np > 0).astype(float)
    c['plantf'] = c.plant.astype(float)
    g = c.groupby('molecule').score
    c['z'] = (c.score - g.transform('mean')) / (g.transform('std') + 1e-6)
    chan = c['pop'] + 1.0 * c.npf + 0.5 * np.log1p(c.lotus_refs.astype(float)) + 0.5 * c.lsyn.astype(float)
    forms = {'channel (0.15 x prior)': c.z + 0.15 * chan}
    for lam in (0.1, 0.15, 0.2):
        for mu in (0.0, 0.5, 1.0, 1.5):
            for nu in (0.0, 0.5, 1.0):
                if mu == nu == 0 and lam == 0.15:
                    continue
                forms[f'z+{lam}*prior +{mu}plant +{nu}np'] = c.z + lam * chan + mu * c.plantf + nu * c.npf
    rows = []
    for name, s in forms.items():
        by, allm = mrr_by(c, s, m.stratum)
        rows.append(dict(form=name, **{f'pm {k}': round(v, 3) for k, v in by.items()}, all=round(allm, 3)))
    t = pd.DataFrame(rows)
    base = t.iloc[0]
    print(t.iloc[:1].to_string(index=False))
    print(t.iloc[1:].sort_values('all', ascending=False).head(14).to_string(index=False))


if __name__ == '__main__':
    main()
