"""Row-aligned side files for candidate sets.

Candidate files (data/val/{name}_cands.parquet) are large (v2f0: 11.75M rows), so per-candidate
features are computed by streaming the file one molecule at a time and written to
data/val/{name}_{side}.parquet in the same row order. load() joins them back.
"""
from __future__ import annotations

import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SIDES = ('formula', 'fpscore', 'lib')


def spec_path(name):
    """Spectrum store that the query file's `row` column indexes."""
    return 'data/interim/test_spec.npz' if name.startswith('test') else 'data/interim/train_spec.npz'


def n_procs(procs=None):
    return procs or int(os.environ.get('CASMI_PROCS', os.cpu_count() or 4))


def stream(name, side, schema: pa.Schema, make_job, worker, procs=None, read_cols=('smiles', 'dppm'),
           pool_init=None, pool_args=()):
    """For each molecule (contiguous rows in the candidate file):
        job = make_job(mid, u)   # u: that molecule's rows deduped by smiles
        res = worker(job)        # dict {column: sequence aligned with u}, run in a process pool
    and write res expanded back to every candidate row."""
    t = time.time()
    pf = pq.ParquetFile(f'data/val/{name}_cands.parquet')
    out_path = f'data/val/{name}_{side}.parquet'
    writer = pq.ParquetWriter(out_path + '.tmp', schema)
    cols = ['molecule_id', *read_cols]
    carry, seen, n = None, set(), 0
    with Pool(n_procs(procs), initializer=pool_init, initargs=pool_args) as pool:
        def flush(df):
            mids = df.molecule_id.to_numpy()
            cut = np.flatnonzero(mids[1:] != mids[:-1]) + 1
            jobs, metas = [], []
            for a, b in zip(np.r_[0, cut], np.r_[cut, len(df)]):
                mid = mids[a]
                assert mid not in seen, f'molecule {mid} is not contiguous in the candidate file'
                seen.add(mid)
                sub = df.iloc[a:b]
                u = sub.drop_duplicates('smiles')
                jobs.append(make_job(mid, u))
                metas.append(pd.Index(u.smiles).get_indexer(sub.smiles))
            for pos, res in zip(metas, pool.imap(worker, jobs)):
                tab = {}
                for f in schema:
                    v = np.asarray(res[f.name], dtype=object if pa.types.is_string(f.type) else None)[pos]
                    tab[f.name] = pa.array(v.tolist() if v.dtype == object else v, type=f.type)
                writer.write_table(pa.table(tab, schema=schema))

        for gi in range(pf.num_row_groups):
            df = pf.read_row_group(gi, columns=cols).to_pandas()
            if carry is not None:
                df = pd.concat([carry, df], ignore_index=True)
            last_group = gi == pf.num_row_groups - 1
            tail = df.molecule_id.eq(df.molecule_id.iloc[-1]).to_numpy()
            carry = None if last_group else df[tail].reset_index(drop=True)
            done = df if last_group else df[~tail]
            if len(done):
                flush(done.reset_index(drop=True))
            n += len(done)
            print(f'  {name}/{side}: row group {gi + 1}/{pf.num_row_groups}, {n:,} rows, {len(seen)} molecules, '
                  f'{time.time() - t:.0f}s', flush=True)
    writer.close()
    assert pq.ParquetFile(out_path + '.tmp').metadata.num_rows == pf.metadata.num_rows
    os.replace(out_path + '.tmp', out_path)
    print(f'  {name}/{side}: wrote {out_path} {time.time() - t:.0f}s', flush=True)


def load(name, columns=None, sides=SIDES):
    """Candidates joined (row-aligned) with whichever side files exist."""
    c = pd.read_parquet(f'data/val/{name}_cands.parquet', columns=columns)
    parts = [c]
    for s in sides:
        p = f'data/val/{name}_{s}.parquet'
        if os.path.exists(p):
            f = pd.read_parquet(p)
            assert len(f) == len(c), (p, len(f), len(c))
            parts.append(f)
    return pd.concat(parts, axis=1) if len(parts) > 1 else c
