"""Library-match features per candidate -> row-aligned data/val/{name}_lib.parquet

  lib_cos   mean over the molecule's query spectra of the best cosine (src.libsearch, 0.01 Da) against the
            candidate's same-polarity library spectra (0 if the candidate has none)
  lib_max   max over query spectra of that best cosine
  lib_n     log1p(number of library spectra of the candidate)

The library is train rows allowed by data/val/{name}_libmask.npy (all train rows for the test set).

Class-1 twins of the V2 sets (same candidates and side files, library keeps the answer's spectra from
other libraries / identity groups' other sources) teach the reranker when a library hit is trustworthy:
    python -m src.libfeat make_v1 v2np v1np   # library = every train row outside enveda-np-examples
    python -m src.libfeat make_v1 v2f0 v1f0   # library = all train rows except the query spectra
    python -m src.libfeat annotate v2np v2f0 v1np v1f0 test
"""
from __future__ import annotations

import os
import shutil
import sys

import numpy as np
import pandas as pd
import pyarrow as pa

from src import sidecar
from src.libsearch import TOL, Store, cosine_many  # noqa: F401  (TOL documents the tolerance)

SCHEMA = pa.schema([('lib_cos', pa.float32()), ('lib_max', pa.float32()), ('lib_n', pa.float32())])
_L = {}


def _prepare(libmask):
    meta = pd.read_parquet('data/interim/train_meta.parquet', columns=['inchikey14', 'ionization_mode'])
    rows = np.flatnonzero(libmask)
    ik = meta.inchikey14.astype(str).to_numpy()[rows]
    codes, uniq = pd.factorize(ik)
    order = np.argsort(codes, kind='stable')
    _L.update(store=Store('data/interim/train_spec.npz'), rows=rows[order],
              starts=np.searchsorted(codes[order], np.arange(len(uniq) + 1)),
              code=pd.Series(np.arange(len(uniq)), index=uniq),
              pos=(meta.ionization_mode.astype(str).to_numpy()[rows[order]] == 'positive'))


def _worker(job):
    ik14, qspecs = job
    n = len(ik14)
    code = _L['code'].reindex(ik14).to_numpy()
    has = np.flatnonzero(~np.isnan(code))
    out_cos, out_max, out_n = np.zeros(n), np.zeros(n), np.zeros(n)
    if len(has) and qspecs:
        st = _L['starts']
        c = code[has].astype(int)
        seg = [np.arange(st[k], st[k + 1]) for k in c]
        idx = np.concatenate(seg)
        owner = np.repeat(np.arange(len(c)), [len(s) for s in seg])
        lmz, lit, lpos = _L['store'].batch(_L['rows'][idx])
        lpol = _L['pos'][idx]
        acc, mx = np.zeros(len(c)), np.zeros(len(c))
        for qmz, qit, qpos in qspecs:
            s = cosine_many(qmz, qit, lmz, lit, lpos, len(idx))
            s = np.where(lpol == qpos, s, 0.0)
            best = np.zeros(len(c))
            np.maximum.at(best, owner, s)
            acc += best
            mx = np.maximum(mx, best)
        out_cos[has] = acc / len(qspecs)
        out_max[has] = mx
        out_n[has] = np.log1p(np.diff(st)[c])
    return {'lib_cos': out_cos, 'lib_max': out_max, 'lib_n': out_n}


def annotate(name, procs=None):
    q = pd.read_parquet(f'data/val/{name}_queries.parquet')
    mp = f'data/val/{name}_libmask.npy'
    n_train = len(np.load('data/interim/train_spec.npz')['offsets']) - 1
    libmask = np.load(mp) if os.path.exists(mp) else np.ones(n_train, bool)
    _prepare(libmask)                      # before the pool forks: workers share it copy-on-write
    qs = Store(sidecar.spec_path(name))
    qg = {m: [(*qs.get(r), mode == 'positive') for r, mode in zip(g.row, g.ionization_mode)]
          for m, g in q.groupby('molecule_id')}
    sidecar.stream(name, 'lib', SCHEMA, lambda mid, u: (u.ik14.tolist(), qg.get(mid, [])), _worker, procs,
                   read_cols=('smiles', 'ik14'))


def make_v1(src, dst):
    """Class-1 twin of a V2 set: same queries/candidates/side files, library keeps the answer's other spectra."""
    q = pd.read_parquet(f'data/val/{src}_queries.parquet')
    meta = pd.read_parquet('data/interim/train_meta.parquet', columns=['inchikey14', 'ingest_lib'])
    if src == 'v2np':
        libmask = (meta.ingest_lib.astype(str) != 'enveda-np-examples').to_numpy()
    else:   # (group, library) exclusion would leave only 12% of fold-0 answers in the library
        libmask = np.ones(len(meta), bool)
    libmask[q.row.to_numpy()] = False
    q.to_parquet(f'data/val/{dst}_queries.parquet', index=False)
    np.save(f'data/val/{dst}_libmask.npy', libmask)
    for side in ('cands', 'formula', 'fpscore', 'fppred'):
        ext = 'npz' if side == 'fppred' else 'parquet'
        s, d = f'data/val/{src}_{side}.{ext}', f'data/val/{dst}_{side}.{ext}'
        if os.path.exists(s):
            if os.path.lexists(d):
                os.remove(d)
            os.symlink(os.path.basename(s), d)
    in_lib = set(meta.inchikey14.astype(str)[libmask])
    cov = q.drop_duplicates('molecule_id').inchikey14.astype(str).isin(in_lib).mean()
    print(f'{dst}: library rows {libmask.sum():,}; answers with library spectra {cov:.3f}')


if __name__ == '__main__':
    cmd, *args = sys.argv[1:]
    if cmd == 'make_v1':
        make_v1(*args)
    else:
        for nm in args:
            annotate(nm)
