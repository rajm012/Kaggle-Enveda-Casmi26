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
import os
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


def build(name, r_top=None, suffix=''):
    r_top = r_top or R_TOP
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
    g0 = c.groupby('molecule_id', sort=False).fp_ll
    zfp = ((c.fp_ll - g0.transform('mean')) / (g0.transform('std') + 1e-6)).to_numpy()
    c['r_comb'] = _rank_in_group(codes, c.pop_np_f.to_numpy() + 2 * zfp)   # pop + spectrum, for retrieval
    keep = (c.r_popf <= r_top) | (c.r_fp <= r_top) | (c.r_comb <= r_top) | \
        ((c.r_lib <= R_LIB) & (c.lib_cos > 0) if has_lib else False)
    nm = c.molecule_id.nunique()
    cov = c[keep & c.is_answer].molecule_id.nunique() / nm
    print(f'  {name}: retrieve top{r_top} popf ∪ fp ∪ comb -> {keep.sum():,} rows, answer coverage {cov:.3f} '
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
    c.to_parquet(f'data/val/{name}_rr{suffix}.parquet', index=False)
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
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=os.cpu_count() or 4)


TRAIN_TOP = 300      # training rows: top ranks of each retriever + answers + a random share of the rest
TRAIN_RAND = 0.10


def train_mask(df, seed=0):
    m = df.is_answer.to_numpy().copy()
    for col, k in (('r_popf', TRAIN_TOP), ('r_fp', TRAIN_TOP), ('r_comb', TRAIN_TOP), ('r_lib', 50)):
        if col in df:
            m |= df[col].to_numpy() <= k
    return m | (np.random.default_rng(seed).random(len(df)) < TRAIN_RAND)


def fit(train, feats, rounds=400):
    """LambdaRank on a subsample of rows (memory: v2f0 at depth 1000 is 2.3M rows per set)."""
    import lightgbm as lgb
    tr = train[train.groupby('molecule_id').is_answer.transform('any').to_numpy() & train_mask(train)]
    tr = tr.sort_values('molecule_id', kind='stable')
    X = tr[feats].to_numpy(np.float32)
    d = lgb.Dataset(X, tr.is_answer.astype(int).to_numpy(), group=tr.groupby('molecule_id', sort=False).size().to_numpy(),
                    feature_name=list(feats), free_raw_data=True)
    del tr
    return lgb.train(PARAMS, d, num_boost_round=rounds)


def predict_chunked(model, df, feats, chunk=500_000):
    out = np.empty(len(df), np.float64)
    for s0 in range(0, len(df), chunk):
        out[s0:s0 + chunk] = model.predict(df.iloc[s0:s0 + chunk][feats].to_numpy(np.float32))
    return out


def _read(name, suffix='', extra=('analog', 'analog2')):
    df = pd.read_parquet(f'data/val/{name}_rr{suffix}.parquet')
    for e in extra:                                            # row-aligned extras computed on the rr rows
        pth = Path(f'data/val/{name}_rr{suffix}_{e}.parquet')
        if pth.exists():
            x = pd.read_parquet(pth)
            assert len(x) == len(df), pth
            df = pd.concat([df, x], axis=1)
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


def cv(train_names, test=(), folds=5, rounds=400, tag='v1', drop=(), suffix=''):
    parts = [_read(n, suffix) for n in train_names]
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    n_mol = {n: p[1] for n, p in zip(train_names, parts)}
    del parts[:]
    for k in df.columns:                                       # halve memory: features as float32
        if df[k].dtype == np.float64:
            df[k] = df[k].astype(np.float32)
    feats = [f for f in features(df) if not any(f.startswith(d) or f.endswith(d) for d in drop)]
    print(f'   {len(feats)} features' + (f' (dropped {drop})' if drop else ''), flush=True)
    base = df.base_mid.unique()
    fold = dict(zip(base, np.random.default_rng(0).permutation(len(base)) % folds))
    df['_fold'] = df.base_mid.map(fold)                       # twins always land in the same fold
    df['lgb'] = np.nan
    for k in range(folds):
        m = fit(df[df._fold != k], feats, rounds)
        te = (df._fold == k).to_numpy()
        df.loc[te, 'lgb'] = predict_chunked(m, df[te], feats)
    res = {f'cv:{n}': _report(df[df.set == n].copy(), n_mol[n], f'{folds}-fold CV {n}') for n in train_names}
    model = fit(df, feats, rounds)
    out = Path(f'runs/rerank_{tag}'); out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / 'lgb.txt'))
    imp = pd.Series(model.feature_importance('gain'), feats).sort_values(ascending=False)
    print('   top features (gain):', ', '.join(f'{k} {v / imp.sum():.2f}' for k, v in imp.head(15).items()))
    keep_cols = ['set', 'molecule_id', 'smiles', 'is_answer', 'lgb', 'lib_cos', 'lib_n', 'm_lib_cos']
    df[[k for k in keep_cols if k in df]].to_parquet(out / 'oof.parquet', index=False)
    for tn in test:
        t, nm = _read(tn, suffix)
        t['lgb'] = predict_chunked(model, t, feats)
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
    ap.add_argument('--rtop', type=int, default=None, help='retrieval depth per ranker (default R_TOP)')
    ap.add_argument('--suffix', default='', help='rr file suffix, e.g. _r1000')
    ap.add_argument('--drop', nargs='*', default=[], help='drop features with these prefixes/suffixes')
    a = ap.parse_args()
    if a.cmd == 'build':
        for nm in a.names:
            build(nm, a.rtop, a.suffix)
    else:
        cv(a.names, a.test, rounds=a.rounds, tag=a.tag, drop=tuple(a.drop), suffix=a.suffix)
