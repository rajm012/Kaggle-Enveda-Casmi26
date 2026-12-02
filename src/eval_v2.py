"""Score V2 candidate sets with simple rankers and report MRR@25.

Fast MRR uses plain-IK14 answer matching (is_answer); `--exact` re-scores the top-25 lists with the
official metric (tautomer-canonical IK14).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def mrr_from_scores(c: pd.DataFrame, score: str, k=25):
    c = c.assign(_s=c[score].fillna(-1e9)).sort_values(['molecule_id', '_s'], ascending=[True, False])
    c['_r'] = c.groupby('molecule_id').cumcount() + 1
    hit = c[c.is_answer & (c._r <= k)].groupby('molecule_id')._r.min()
    mols = c.molecule_id.unique()
    rr = (1.0 / hit).reindex(mols, fill_value=0.0)
    return rr.mean(), (hit == 1).reindex(mols, fill_value=False).mean(), hit.reindex(mols).notna().mean()


def exact_mrr(c, score, queries, k=25):
    from src import metric
    c = c.assign(_s=c[score].fillna(-1e9)).sort_values(['molecule_id', '_s'], ascending=[True, False])
    top = c.groupby('molecule_id').head(k).groupby('molecule_id').smiles.agg(';'.join)
    ans = queries.drop_duplicates('molecule_id').set_index('molecule_id').answer_smiles
    sub = pd.DataFrame({'molecule_id': ans.index, 'smiles': top.reindex(ans.index).fillna('C').to_numpy()})
    sol = pd.DataFrame({'molecule_id': ans.index, 'smiles': ans.to_numpy()})
    return metric.score(sol, sub, 'molecule_id')


def add_priors(c):
    f = lambda col: c[col].fillna(0) if col in c else 0.0
    c['pop'] = f('pc_lsid') + f('pc_lpmid')
    np_bits = f('pc_np').astype(int) if 'pc_np' in c else 0
    nat = (np_bits > 0) | c.get('src_coconut', False) | c.get('src_lotus', False)
    c['pop_np'] = c['pop'] + 1.0 * nat.astype(float) + 0.3 * f('pc_lsynonyms') + 0.2 * np.log1p(f('pc_lotus_refs'))
    if 'f_score' in c:   # formula fragment score (src.formula), as a soft term
        c['pop_np_f'] = c['pop_np'] + 16.0 * c['f_score']
    c['random'] = np.random.default_rng(0).random(len(c))
    return c


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*', default=['v2np'])
    ap.add_argument('--scores', nargs='*', default=['random', 'pop', 'pop_np'])
    ap.add_argument('--exact', action='store_true')
    a = ap.parse_args()
    a.scores = [x for x in a.scores] + (['pop_np_f'] if 'pop_np_f' not in a.scores else [])
    for name in a.names:
        from src.formula import load
        c = add_priors(load(name))
        q = pd.read_parquet(f'data/val/{name}_queries.parquet')
        print(f'== {name}  molecules {c.molecule_id.nunique()}  coverage {c.groupby("molecule_id").is_answer.any().mean():.3f}')
        for s in [x for x in a.scores if x in c]:
            m, top1, in25 = mrr_from_scores(c, s)
            line = f'  {s:10s} MRR@25 {m:.4f}  top1 {top1:.3f}  in-top25 {in25:.3f}'
            if a.exact:
                line += f'  exact {exact_mrr(c, s, q):.4f}'
            print(line, flush=True)
