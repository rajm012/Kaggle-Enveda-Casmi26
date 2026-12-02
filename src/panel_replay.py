"""Replay a spectral-analog rerank on the public pipeline's own candidate lists (NP panel benchmark).

The panel (dmitriigluzdov/casmi26-natural-product-panel-benchmark) holds the main list of the public pipeline
for the 250 enveda-np-examples molecules in three scenarios. The hardest, structure_removed_from_pool (MRR
0.361), is the most test-like. The panel stores InChIKey-14s, not SMILES, so structures come from our v2np
candidates and train structures. Generated candidates that are not in PubChem stay unknown, so baseline and
rerank are both scored on the same restricted lists (rows with a known structure).

Analog neighbours are the cached v2np ones (library without any spectrum of the answer structure).

python -m src.panel_replay
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import analog
from src.fp import NBITS

D = 'data/external/dmitriigluzdov__casmi26-natural-product-panel-benchmark'
FEATS = ('an_max', 'an_top', 'an_wmean', 'an_k3', 'an_prof', 'an_prof_ll', 'an_mx_max')


def features():
    m = pd.read_parquet(f'{D}/main_candidates.parquet')
    m['scenario'] = m.scenario.astype(str)
    m['molecule'] = m.molecule.astype(str)
    smi = pd.concat([pd.read_parquet('data/val/v2np_cands.parquet', columns=['ik14', 'smiles']),
                     pd.read_parquet('data/interim/structures.parquet', columns=['inchikey14', 'smiles'])
                     .rename(columns={'inchikey14': 'ik14'})]).drop_duplicates('ik14').set_index('ik14').smiles
    m['smiles'] = m.candidate_key.map(smi)
    q = pd.read_parquet('data/val/v2np_queries.parquet', columns=['molecule_id', 'inchikey14']).drop_duplicates('inchikey14')
    mid_of = dict(zip(q.inchikey14, q.molecule_id))
    nbs_ik = analog.neighbours('v2np')
    fpz = np.load('data/interim/struct_fp.npz')
    code = pd.Series(np.arange(len(fpz['ik14'])), index=fpz['ik14'])
    u = m.dropna(subset=['smiles']).drop_duplicates(['molecule', 'candidate_key'])[['molecule', 'candidate_key', 'smiles']]
    out = []
    for mol, g in u.groupby('molecule'):
        ik, w = nbs_ik.get(mid_of.get(mol, ''), (np.zeros(0, 'U14'), np.zeros(0, np.float32)))
        ok = np.isin(ik, code.index)
        P = np.unpackbits(fpz['fp'][code[ik[ok]].to_numpy()], axis=1)[:, :NBITS] if ok.any() else None
        w = w[ok]
        f1 = analog._cand_features((g.smiles.tolist(), None if P is None else P[:, :4096], w))
        f2 = analog._cand_features_v2((g.smiles.tolist(), P, w))
        out.append(g[['molecule', 'candidate_key']].assign(**f1, **f2, has_nb=P is not None))
    f = pd.concat(out, ignore_index=True)
    return m.merge(f, on=['molecule', 'candidate_key'], how='left')


def mrr(df, score):
    tot = 0.0
    for _, g in df.groupby('molecule', sort=False):
        g = g.sort_values(score, ascending=False)
        hit = np.flatnonzero(g.is_truth.to_numpy())
        if len(hit) and hit[0] < 25:
            tot += 1.0 / (hit[0] + 1)
    return tot / 250


def main():
    m = features()
    m.to_parquet('data/val/panel_main_analog.parquet', index=False)
    r = m.dropna(subset=['smiles']).copy()
    r['base'] = -np.log(r['rank'].astype(float))
    for k in FEATS:
        grp = r.groupby(['scenario', 'molecule'])[k]
        r[f'z_{k}'] = ((r[k] - grp.transform('mean')) / (grp.transform('std') + 1e-6)).fillna(0)
    rows = []
    for sc, g in r.groupby('scenario'):
        top = g[g['rank'] <= 50]                                # rerank within the public top 50
        res = {'scenario': sc, 'base(full list)': mrr(m[m.scenario == sc].assign(b=-m['rank']), 'b'),
               'base(restricted)': mrr(top, 'base')}
        for k in ('an_max', 'an_k3', 'an_prof_ll', 'an_mx_max'):
            for wt in (0.25, 0.5, 1.0):
                res[f'{k}*{wt}'] = mrr(top.assign(s=top.base + wt * top[f'z_{k}']), 's')
        rows.append(res)
    t = pd.DataFrame(rows).set_index('scenario').T.round(3)
    print(t.to_string())
    print('neighbours found for', m.drop_duplicates('molecule').has_nb.fillna(False).mean().round(3), 'of panel molecules')


if __name__ == '__main__':
    main()
