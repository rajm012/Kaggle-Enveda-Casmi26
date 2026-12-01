"""Build a compact, RAM-friendly spectra store from train.parquet / test.parquet.

Per spectrum: drop peaks > precursor+2 Da and < MIN_REL of base peak, keep TOP_K most intense,
store m/z (float32, sorted) and sqrt-intensity, L2-normalised (float32) in flat arrays + offsets.

Output: data/interim/{name}_spec.npz with mz, inten, offsets (len n+1), row index aligned to parquet order.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pyarrow.parquet as pq

TOP_K = 64
MIN_REL = 0.005


def compact(mz_list, int_list, prec):
    """mz_list/int_list: pyarrow ListArrays; prec: np array. Returns flat mz, inten, offsets."""
    off = mz_list.offsets.to_numpy()
    mz = mz_list.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
    it = int_list.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
    n = len(off) - 1
    sid = np.repeat(np.arange(n), np.diff(off))
    # per-spectrum max for relative floor (train intensities are already base-normalised, but be safe)
    mx = np.zeros(n)
    np.maximum.at(mx, sid, it)
    keep = (mz <= prec[sid] + 2.0) & (it >= MIN_REL * mx[sid]) & np.isfinite(mz) & np.isfinite(it)
    mz, it, sid = mz[keep], it[keep], sid[keep]
    # top-K by intensity per spectrum
    order = np.lexsort((-it, sid))
    mz, it, sid = mz[order], it[order], sid[order]
    starts = np.searchsorted(sid, np.arange(n))
    rank = np.arange(len(sid)) - starts[sid]
    keep = rank < TOP_K
    mz, it, sid = mz[keep], it[keep], sid[keep]
    # sort by m/z within spectrum
    order = np.lexsort((mz, sid))
    mz, it, sid = mz[order], it[order], sid[order]
    it = np.sqrt(it)
    nrm = np.zeros(n)
    np.add.at(nrm, sid, it * it)
    it = it / np.sqrt(np.maximum(nrm[sid], 1e-12))
    counts = np.bincount(sid, minlength=n)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    return mz.astype(np.float32), it.astype(np.float32), offsets.astype(np.int64)


def build(path, out):
    pf = pq.ParquetFile(path)
    mzs, its, offs, base = [], [], [], 0
    t = time.time()
    for g in range(pf.num_row_groups):
        tb = pf.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz'])
        mz, it, off = compact(tb.column('ms2_mzs').combine_chunks(),
                              tb.column('ms2_normalized_intensities').combine_chunks(),
                              tb.column('precursor_mz').to_numpy())
        mzs.append(mz); its.append(it); offs.append(off[:-1] + base)
        base += off[-1]
        print(f'rg {g+1}/{pf.num_row_groups}  peaks so far {base:,}  {time.time()-t:.0f}s', flush=True)
    offsets = np.concatenate(offs + [np.array([base])])
    np.savez(out, mz=np.concatenate(mzs), inten=np.concatenate(its), offsets=offsets)
    print('saved', out, 'spectra', len(offsets) - 1, 'peaks', base)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data/raw/train.parquet')
    ap.add_argument('--out', default='data/interim/train_spec.npz')
    a = ap.parse_args()
    build(a.src, a.out)
