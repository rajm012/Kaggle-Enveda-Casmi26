"""Do-no-harm check of the final plant/NP re-rank on the replay's real lists (class 2: answer in the pool, no library
spectra): re-rank each top 25 by -ln(rank) + a*plant + b*np and score against answers.csv.

python -m src.analysis.replay_rerank data/replay/work_0517/stages/final.csv
"""
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
K = 'data/external/dmitriigluzdov__casmi26-natural-product-knowledge-table'
GRID = ((0.25, 0.25), (0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 0.0), (0.0, 0.5))


def ik(s):
    m = Chem.MolFromSmiles(s)
    try:
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        return None


def main(f):
    g = pd.read_parquet(f'{K}/lotus_structure_genus.parquet', columns=['ik14', 'kingdom'])
    plant = set(g.loc[g.kingdom.astype(str).str.contains('Archaeplastida', na=False), 'ik14'])
    npk = set(pd.read_parquet(f'{K}/natural_products.parquet', columns=['ik14']).ik14) | set(g.ik14)
    cache = json.load(open('data/val/ik14_cache.json'))                    # tautomer-canonical (metric) keys
    ans = pd.read_csv('data/replay/answers.csv', dtype=str)
    truth = {m: cache[s] for m, s in zip(ans.molecule_id, ans.normalized_smiles)}
    sub = pd.read_csv(f, dtype=str, keep_default_na=False)
    rows = []
    for m, x in zip(sub.molecule_id, sub.iloc[:, 1]):
        for r, s in enumerate([t for t in x.split(';') if t][:25], 1):
            k = ik(s)
            rows.append(dict(molecule=m, r=r, truth=cache.get(s) == truth[m], plant=float(k in plant), np=float(k in npk)))
    d = pd.DataFrame(rows)
    n = sub.molecule_id.nunique()
    print(f'{f}: plant share of candidates {d.plant.mean():.3f}, np {d.np.mean():.3f}; answers plant '
          f'{d[d.truth].plant.mean():.3f} np {d[d.truth].np.mean():.3f}; rank-1 plant {d[d.r == 1].plant.mean():.3f}')

    def mrr(score):
        o = d.assign(s=score).sort_values(['molecule', 's'], ascending=[True, False])
        o['nr'] = o.groupby('molecule').cumcount() + 1
        return float((1 / o[o.truth].groupby('molecule').nr.min()).sum() / n)
    out = [f'base {mrr(-np.log(d.r)):.4f}']
    for a, b in GRID:
        out.append(f'p{a}/n{b} {mrr(-np.log(d.r) + a * d.plant + b * d.np):.4f}')
    print('  '.join(out))


if __name__ == '__main__':
    for f in sys.argv[1:]:
        main(f)

