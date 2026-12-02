"""MRR of saved out-of-fold reranker scores on validation subsets that look more like the hidden test.

The hidden answers are Enveda natural products. They are probably less documented than the library compounds
in our validation sets, so the subsets are:
  np         answer has a COCONUT / LOTUS / NPAtlas bit (npb_*)
  np_obscure np and the answer's pc_lsid is below the set's median answer pc_lsid
  obscure    answer's pc_lsid below the set's median answer pc_lsid

python -m src.subsets rerank_all4_r1000_analog rerank_all4_r1000_an2_nosrc ... [--suffix _r1000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.rerank import mrr

SETS = ('v2f0', 'v1f0', 'v2np', 'v1np')


def answer_info(name, suffix):
    d = pd.read_parquet(f'data/val/{name}_rr{suffix}.parquet',
                        columns=['molecule_id', 'is_answer', 'npb_coconut', 'npb_lotus', 'npb_npatlas', 'pc_lsid'])
    a = d[d.is_answer].drop_duplicates('molecule_id').set_index('molecule_id')
    mids = pd.read_parquet(f'data/val/{name}_queries.parquet').molecule_id.unique()
    a = a.reindex(mids)
    np_ = (a[['npb_coconut', 'npb_lotus', 'npb_npatlas']].fillna(0).astype(bool)).any(axis=1)
    obscure = a.pc_lsid.fillna(0) < a.pc_lsid.median()
    return {'all': pd.Series(True, index=mids), 'np': np_, 'obscure': obscure, 'np_obscure': np_ & obscure}


def main(runs, suffix):
    info = {n: answer_info(n, suffix) for n in SETS}
    rows = []
    for run in runs:
        oof = pd.read_parquet(f'runs/{run}/oof.parquet', columns=['set', 'molecule_id', 'is_answer', 'lgb'])
        for n in SETS:
            o = oof[oof.set == n].copy()
            o['molecule_id'] = o.molecule_id.str.split(':', n=1).str[1]
            for sub, mask in info[n].items():
                keep = set(mask[mask].index)
                rows.append(dict(run=run, set=n, subset=sub, n=len(keep),
                                 mrr=mrr(o[o.molecule_id.isin(keep)], 'lgb', len(keep)) if keep else np.nan))
    t = pd.DataFrame(rows)
    print(t.pivot_table(index=['set', 'subset', 'n'], columns='run', values='mrr').round(3).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--suffix', default='_r1000')
    a = ap.parse_args()
    main(a.runs, a.suffix)
