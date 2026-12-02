"""End-to-end prediction: test parquet -> submission.csv using the full local pipeline.

  build_test -> build_candidates -> formula -> fp_score -> libfeat -> rerank.build -> analog -> LightGBM -> top 25

Each molecule's ranked list is deduplicated by the metric's own key (stereo-stripped, tautomer-canonical
InChIKey14) so tautomers/stereoisomers of one structure don't use up several of the 25 slots.

python -m src.predict [--test data/raw/test.parquet] [--model runs/rerank_v1/lgb.txt] [--out submissions/x.csv]
       [--name test] [--rtop 1000 --suffix _r1000] [--skip ...stages]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

STAGES = ('queries', 'cands', 'formula', 'fp', 'lib', 'rr', 'analog')


def run_stages(name, test_path, fp_run, skip=(), r_top=None, suffix='', model_path=None):
    t = time.time()
    if 'queries' not in skip:
        from src import build_test
        build_test.main(test_path)
    if 'cands' not in skip:
        from src import build_candidates
        build_candidates.main([name])
    if 'formula' not in skip:
        from src import formula
        formula.annotate(name)
    if 'fp' not in skip:
        from src import fp_score
        fp_score.predict(name, fp_run)
        fp_score.score(name)
    if 'lib' not in skip:
        from src import libfeat
        libfeat.annotate(name)
    if 'rr' not in skip:
        from src import rerank
        rerank.build(name, r_top, suffix)
    if 'analog' not in skip:
        from src import analog
        analog.annotate(name, suffix)
        if model_path and 'an_prof' in open(model_path).read():   # v2 analog features only if the model uses them
            analog.annotate(name, suffix, v2=True)
    print(f'stages done {time.time() - t:.0f}s', flush=True)


def rank_lists(name, model_path, k=25, depth=80, suffix=''):
    import os

    import lightgbm as lgb

    from src.chem import canon_ik14
    df = pd.read_parquet(f'data/val/{name}_rr{suffix}.parquet')
    for e in ('analog', 'analog2'):                 # row-aligned extras (src.analog)
        ap = f'data/val/{name}_rr{suffix}_{e}.parquet'
        if os.path.exists(ap):
            x = pd.read_parquet(ap)
            assert len(x) == len(df), ap
            df = pd.concat([df, x], axis=1)
    model = lgb.Booster(model_file=model_path)
    feats = model.feature_name()
    missing = [f for f in feats if f not in df]
    assert not missing, f'features missing from {name}_rr: {missing}'
    df['score'] = model.predict(df[feats].to_numpy(np.float32))
    df = df.sort_values(['molecule_id', 'score'], ascending=[True, False])
    out = {}
    for mid, g in df.groupby('molecule_id', sort=False):
        seen, lst = set(), []
        for smi in g.smiles.head(depth):
            key = canon_ik14(smi) or smi
            if key not in seen:
                seen.add(key)
                lst.append(smi)
            if len(lst) == k:
                break
        out[mid] = lst
    return out


def write_submission(lists, test_path, out_path):
    mids = pd.read_parquet(test_path, columns=['molecule_id']).molecule_id.astype(str).unique()
    sub = pd.DataFrame({'molecule_id': mids, 'smiles': [';'.join(lists.get(m) or ['C']) for m in mids]})
    n_empty = sum(1 for m in mids if not lists.get(m))
    sub.to_csv(out_path, index=False)
    print(f'wrote {out_path}: {len(sub)} molecules, {n_empty} without candidates')
    return sub


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', default='data/raw/test.parquet')
    ap.add_argument('--name', default='test')
    ap.add_argument('--fp_run', default='runs/fp_v1')
    ap.add_argument('--model', default='runs/rerank_v1/lgb.txt')
    ap.add_argument('--out', default='submissions/local_test.csv')
    ap.add_argument('--skip', nargs='*', default=[], choices=STAGES)
    ap.add_argument('--rtop', type=int, default=None, help='retrieval depth (rerank.R_TOP if unset)')
    ap.add_argument('--suffix', default='', help='rr file suffix, e.g. _r1000')
    a = ap.parse_args()
    run_stages(a.name, a.test, a.fp_run, a.skip, a.rtop, a.suffix, a.model)
    write_submission(rank_lists(a.name, a.model, suffix=a.suffix), a.test, a.out)
