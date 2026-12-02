"""LightGBM LambdaRank reranker over prior + formula + fingerprint signals.

Signals: priors (pop*), formula (f_*), fingerprint (fp_*), library match (lib_*, src.libfeat).
Two stages:
  retrieve  per molecule keep the union of the top-R candidates by pop_np_f and by fp_ll, plus the top
            R_LIB library matches,
            build features -> data/val/{name}_rr.parquet  (python -m src.rerank build v2np v2f0)
  rank      LambdaRank on the retrieved set (python -m src.rerank cv v2f0 --test v2np)

Leakage rules for V2 (hidden class-2 answers have no public spectra and are not in train):
  - no in_train / n_spec (every V2 answer is a train structure)
  - src_mask bit 1 ("spectral library depositor") is dropped; other depositor bits are kept
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval_v2 import add_priors
from src.sidecar import load

R_TOP = 300
R_LIB = 50
PC = ['pc_lsid', 'pc_lpmid', 'pc_lpatent', 'pc_lmesh', 'pc_lsynonyms', 'pc_n_depositors', 'pc_n_vendors',
      'pc_lotus_refs', 'pc_formula_isomers', 'pc_np', 'pc_src_mask']
SRC = ['in_pubchem', 'src_coconut', 'src_lotus', 'src_chebi_lmsd', 'src_pubchemlite']
READ = ['molecule_id', 'smiles', 'ik14', 'mass', 'dppm', *PC, *SRC]
MASK_BITS = {2: 'metab_db', 4: 'np_db', 8: 'chebi', 16: 'lipidmaps', 32: 'drug_db', 128: 'tox', 256: 'vendor',
             512: 'wikidata'}
NP_BITS = {1: 'coconut', 2: 'lotus', 4: 'npatlas'}


def _rank_in_group(mid_codes, score):
    """1-based descending rank of score within each molecule (rows need not be sorted)."""
    order = np.lexsort((-score, mid_codes))
    r = np.empty(len(score), np.int32)
    g = mid_codes[order]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    pos = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    r[order] = pos + 1
    return r


def build(name):
    t = time.time()
    import pyarrow.parquet as pq
    has_ans = 'is_answer' in pq.ParquetFile(f'data/val/{name}_cands.parquet').schema_arrow.names
    c = add_priors(load(name, columns=READ + (['is_answer'] if has_ans else [])))
    if not has_ans:
        c['is_answer'] = False
    for k in SRC:
        c[k] = c[k].astype('boolean').fillna(False).astype(np.int8)
    for k in c.columns:
        if c[k].dtype == np.float64 and k not in ('mass', 'dppm'):
            c[k] = c[k].astype(np.float32)
    codes = pd.factorize(c.molecule_id)[0]
    c['n_cands'] = np.bincount(codes)[codes]
    c['r_pop'] = _rank_in_group(codes, c.pop_np.to_numpy())
    c['r_popf'] = _rank_in_group(codes, c.pop_np_f.to_numpy())
    c['r_fp'] = _rank_in_group(codes, c.fp_ll.to_numpy())
    has_lib = 'lib_cos' in c
    if has_lib:
        c['r_lib'] = _rank_in_group(codes, (c.lib_cos + 1e-3 * c.lib_n).to_numpy())
    keep = (c.r_popf <= R_TOP) | (c.r_fp <= R_TOP) | ((c.r_lib <= R_LIB) & (c.lib_cos > 0) if has_lib else False)
    nm = c.molecule_id.nunique()
    cov = c[keep & c.is_answer].molecule_id.nunique() / nm
    print(f'  {name}: retrieve top{R_TOP} popf ∪ fp -> {keep.sum():,} rows, answer coverage {cov:.3f} '
          f'(popf alone {c[(c.r_popf <= R_TOP) & c.is_answer].molecule_id.nunique() / nm:.3f}, '
          f'fp alone {c[(c.r_fp <= R_TOP) & c.is_answer].molecule_id.nunique() / nm:.3f})', flush=True)
    # molecule-level stats over ALL candidates, then subset
    g = c.groupby('molecule_id', sort=False)
    for k in ('fp_ll', 'pop_np', 'f_score') + (('lib_cos',) if has_lib else ()):
        mu, sd, mx = g[k].transform('mean'), g[k].transform('std'), g[k].transform('max')
        c[f'z_{k}'] = ((c[k] - mu) / (sd + 1e-6)).astype(np.float32)
        c[f'd_{k}'] = (c[k] - mx).astype(np.float32)
        c[f'm_{k}'] = mx.astype(np.float32)          # molecule context: how strong is the best candidate
    c = c[keep].reset_index(drop=True)
    # within-retrieved-set ranks + bit features
    codes = pd.factorize(c.molecule_id)[0]
    c['rr_fp_cos'] = _rank_in_group(codes, c.fp_cos.to_numpy())
    c['rr_fp_tani'] = _rank_in_group(codes, c.fp_tani.to_numpy())
    m = c.pc_src_mask.fillna(0).astype(np.int64)
    for b, nmb in MASK_BITS.items():
        c[f'dep_{nmb}'] = ((m & b) > 0).astype(np.int8)
    npb = c.pc_np.fillna(0).astype(np.int64)
    for b, nmb in NP_BITS.items():
        c[f'npb_{nmb}'] = ((npb & b) > 0).astype(np.int8)
    c['abs_dppm'] = c.dppm.abs().astype(np.float32)
    for k in c.columns:
        if c[k].dtype == bool and k != 'is_answer':
            c[k] = c[k].astype(np.int8)
    c = c.drop(columns=['pc_src_mask', 'pc_np', 'dppm'])
    c.to_parquet(f'data/val/{name}_rr.parquet', index=False)
    print(f'  {name}: wrote {len(c):,} rows {time.time() - t:.0f}s', flush=True)


EXCLUDE = {'molecule_id', 'is_answer', 'smiles', 'ik14', 'formula', 'random', '_s'}


def features(df):
    return [k for k in df.columns if k not in EXCLUDE]


def mrr(df, score, n_total):
    """MRR@25 over n_total molecules (molecules with no answer in df count as 0)."""
    r = _rank_in_group(pd.factorize(df.molecule_id)[0], df[score].to_numpy())
    hit = df.assign(_r=r)[df.is_answer.to_numpy() & (r <= 25)].groupby('molecule_id')._r.min()
    return float((1.0 / hit).sum() / n_total)


PARAMS = dict(objective='lambdarank', metric='ndcg', eval_at=[1, 5, 25], lambdarank_truncation_level=30,
              learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=12)


def _ds(df, feats):
    import lightgbm as lgb
    df = df.sort_values('molecule_id', kind='stable')
    return lgb.Dataset(df[feats], df.is_answer.astype(int), group=df.groupby('molecule_id', sort=False).size().to_numpy(),
                       free_raw_data=False), df


def fit(train, feats, rounds=400):
    import lightgbm as lgb
    tr = train[train.groupby('molecule_id').is_answer.transform('any')]   # queries need a positive
    d, _ = _ds(tr, feats)
    return lgb.train(PARAMS, d, num_boost_round=rounds)


def _read(name):
    df = pd.read_parquet(f'data/val/{name}_rr.parquet')
    df['base_mid'] = df.molecule_id
    df['molecule_id'] = name + ':' + df.molecule_id          # twins (v1x/v2x) share molecule ids
    df['set'] = name
    return df, pd.read_parquet(f'data/val/{name}_queries.parquet').molecule_id.nunique()


SCORES = ('pop_np', 'pop_np_f', 'fp_ll', 'lib_cos', 'blend', 'lgb')


def _report(df, n_mol, label):
    df['blend'] = df.pop_np_f + 0.5 * df.z_fp_ll
    r = {s: round(mrr(df, s, n_mol), 4) for s in SCORES if s in df}
    print(f'== {label}: ' + '  '.join(f'{k} {v}' for k, v in r.items()), flush=True)
    return r


def cv(train_names, test=(), folds=5, rounds=400, tag='v1', drop=()):
    parts = [_read(n) for n in train_names]
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    n_mol = {n: p[1] for n, p in zip(train_names, parts)}
    feats = [f for f in features(df) if not any(f.startswith(d) or f.endswith(d) for d in drop)]
    print(f'   {len(feats)} features' + (f' (dropped {drop})' if drop else ''), flush=True)
    base = df.base_mid.unique()
    fold = dict(zip(base, np.random.default_rng(0).permutation(len(base)) % folds))
    df['_fold'] = df.base_mid.map(fold)                       # twins always land in the same fold
    df['lgb'] = np.nan
    for k in range(folds):
        m = fit(df[df._fold != k], feats, rounds)
        te = (df._fold == k).to_numpy()
        df.loc[te, 'lgb'] = m.predict(df.loc[te, feats])
    res = {f'cv:{n}': _report(df[df.set == n].copy(), n_mol[n], f'{folds}-fold CV {n}') for n in train_names}
    model = fit(df, feats, rounds)
    out = Path(f'runs/rerank_{tag}'); out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / 'lgb.txt'))
    imp = pd.Series(model.feature_importance('gain'), feats).sort_values(ascending=False)
    print('   top features (gain):', ', '.join(f'{k} {v / imp.sum():.2f}' for k, v in imp.head(15).items()))
    keep_cols = ['set', 'molecule_id', 'smiles', 'is_answer', 'lgb', 'lib_cos', 'lib_n', 'm_lib_cos']
    df[[k for k in keep_cols if k in df]].to_parquet(out / 'oof.parquet', index=False)
    for tn in test:
        t, nm = _read(tn)
        t['lgb'] = model.predict(t[feats])
        res[f'test:{tn}'] = _report(t, nm, f'train {"+".join(train_names)} -> test {tn}')
        t[[k for k in keep_cols if k in t]].to_parquet(out / f'pred_{tn}.parquet', index=False)
    json.dump({'train': train_names, 'features': feats, 'params': PARAMS, 'rounds': rounds, 'results': res,
               'importance': (imp / imp.sum()).round(4).to_dict()}, open(out / 'result.json', 'w'), indent=1)


EXCLUDE.update({'base_mid', 'set', '_fold', 'lgb', 'blend'})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'cv'])
    ap.add_argument('names', nargs='+')
    ap.add_argument('--test', nargs='*', default=[])
    ap.add_argument('--rounds', type=int, default=400)
    ap.add_argument('--tag', default='v1')
    ap.add_argument('--drop', nargs='*', default=[], help='drop features with these prefixes/suffixes')
    a = ap.parse_args()
    if a.cmd == 'build':
        for nm in a.names:
            build(nm)
    else:
        cv(a.names, a.test, rounds=a.rounds, tag=a.tag, drop=tuple(a.drop))
