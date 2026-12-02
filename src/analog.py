"""Spectral analog features: structures of the most spectrally similar *library* compounds tell us what the
unknown looks like (derivatives / glycosides / isomers share fragments and neutral losses).

1. Library = train spectra allowed by data/val/{name}_libmask.npy, as a sparse matrix over 0.01 Da bins of
   fragments + neutral losses (top-32 peaks, sqrt intensity, L2). Query bins are smeared +-1 bin.
2. Per query spectrum: top-K same-polarity library spectra by dot product -> neighbour structures with
   weight = similarity; per molecule keep the best weight per neighbour structure (top N_NB).
3. Per retrieved candidate (rows of {name}_rr{suffix}.parquet): Morgan-4096 Tanimoto to the neighbours ->
     an_max   max_j w_j * tani_j          an_top   tani to the best-matching neighbour
     an_wmean sum w_j tani_j / sum w_j    an_w1    best neighbour similarity (molecule context)
   -> row-aligned data/val/{name}_rr{suffix}_analog.parquet
4. v2 (--v2): full 4263-bit fingerprints (Morgan + MACCS) ->
     an_mx_max / an_mx_wmean  MACCS Tanimoto (compound-class level similarity)
     an_k3                    mean of the top-3 w*tani
     an_prof                  cosine to the similarity-weighted mean neighbour fingerprint (kNN fp prediction)
     an_prof_ll               mean log(p_b + 0.02) over the candidate's on-bits under that profile
   -> data/val/{name}_rr{suffix}_analog2.parquet
   Neighbours are cached in data/val/{name}_analog_nbs.npz so v1/v2 features don't redo the library search.

python -m src.analog v2np v1np v2f0 v1f0 test [--suffix _r1000] [--v2]
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import sidecar
from src.fp import NBITS, NBITS_MORGAN, fp_bits

TOPP = 32          # library peaks per spectrum
NL_OFF = 200_000   # neutral-loss bins live after fragment bins (fragments < 2000 Da)
NBIN = 2 * NL_OFF
K_SPEC = 30        # library hits per query spectrum
N_NB = 20          # neighbour structures per molecule


def _bins(mz, it, prec):
    keep = np.argsort(-it)[:TOPP]
    mz, it = mz[keep], it[keep]
    fb = np.clip(np.rint(mz * 100).astype(np.int64), 0, NL_OFF - 1)
    nl = prec - mz
    ok = nl > 0.5
    nb = NL_OFF + np.clip(np.rint(nl[ok] * 100).astype(np.int64), 0, NL_OFF - 1)
    idx = np.r_[fb, nb]
    val = np.r_[it, it[ok]].astype(np.float32)
    n = np.linalg.norm(val)
    return idx, val / (n if n > 0 else 1)


def build_library(libmask):
    t = time.time()
    d = np.load('data/interim/train_spec.npz')
    mz, it, off = d['mz'], d['inten'], d['offsets']
    meta = pd.read_parquet('data/interim/train_meta.parquet', columns=['inchikey14', 'ionization_mode', 'precursor_mz'])
    rows = np.flatnonzero(libmask)
    prec = meta.precursor_mz.to_numpy()
    R, C, V = [], [], []
    for j, r in enumerate(rows):
        a, b = off[r], off[r + 1]
        if b > a:
            i, v = _bins(mz[a:b], it[a:b], prec[r])
            R.append(np.full(len(i), j, np.int32)); C.append(i.astype(np.int32)); V.append(v)
    L = sp.csc_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(len(rows), NBIN),
                      dtype=np.float32)
    print(f'  library {L.shape[0]:,} spectra, nnz {L.nnz:,}, {time.time() - t:.0f}s', flush=True)
    return L, rows, meta.inchikey14.astype(str).to_numpy()[rows], meta.ionization_mode.astype(str).eq('positive').to_numpy()[rows]


def query_neighbours(L, lib_ik, lib_pos, qmz, qit, prec, pos):
    i, v = _bins(qmz, qit, prec)
    cols = np.r_[i - 1, i, i + 1]
    vals = np.r_[v, v, v]
    cols, inv = np.unique(np.clip(cols, 0, NBIN - 1), return_inverse=True)
    qv = np.zeros(len(cols), np.float32)
    np.maximum.at(qv, inv, vals)
    s = np.asarray(L[:, cols] @ qv).ravel()
    s[lib_pos != pos] = 0
    top = np.argpartition(-s, K_SPEC)[:K_SPEC] if len(s) > K_SPEC else np.arange(len(s))
    return [(lib_ik[j], float(s[j])) for j in top if s[j] > 0]


def _fp_morgan(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS_MORGAN)
    out = np.zeros((len(smiles), NBITS_MORGAN), np.uint8)
    for k, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[k] = gen.GetFingerprintAsNumPy(m)
    return out


def _cand_features(args):
    smiles, nb_fp, w = args
    n = len(smiles)
    if nb_fp is None or not len(w):
        z = np.zeros(n, np.float32)
        return {'an_max': z, 'an_top': z, 'an_wmean': z, 'an_w1': z}
    C = _fp_morgan(smiles).astype(np.float32)
    N = nb_fp.astype(np.float32)
    inter = C @ N.T
    tani = inter / (C.sum(1, keepdims=True) + N.sum(1)[None, :] - inter + 1e-9)
    return {'an_max': (tani * w[None, :]).max(1).astype(np.float32),
            'an_top': tani[:, int(np.argmax(w))].astype(np.float32),
            'an_wmean': ((tani * w[None, :]).sum(1) / w.sum()).astype(np.float32),
            'an_w1': np.full(n, float(w.max()), np.float32)}


def neighbours(name):
    """{molecule_id: (ik14 array, weight array)} of the top N_NB library neighbour structures, cached."""
    cache = f'data/val/{name}_analog_nbs.npz'
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        out, o = {}, z['off']
        for i, mid in enumerate(z['mid']):
            out[str(mid)] = (z['ik'][o[i]:o[i + 1]], z['w'][o[i]:o[i + 1]])
        return out
    t = time.time()
    mp = f'data/val/{name}_libmask.npy'
    n_train = len(np.load('data/interim/train_spec.npz')['offsets']) - 1
    libmask = np.load(mp) if os.path.exists(mp) else np.ones(n_train, bool)
    L, rows, lib_ik, lib_pos = build_library(libmask)
    q = pd.read_parquet(f'data/val/{name}_queries.parquet')
    qs = np.load(sidecar.spec_path(name))
    qmz, qit, qoff = qs['mz'], qs['inten'], qs['offsets']
    out = {}
    for mid, g in q.groupby('molecule_id'):
        best = {}
        for r, p, mode in zip(g.row, g.precursor_mz, g.ionization_mode):
            for ik, s in query_neighbours(L, lib_ik, lib_pos, qmz[qoff[r]:qoff[r + 1]], qit[qoff[r]:qoff[r + 1]],
                                          p, mode == 'positive'):
                best[ik] = max(best.get(ik, 0.0), s)
        top = sorted(best.items(), key=lambda x: -x[1])[:N_NB]
        out[str(mid)] = (np.array([ik for ik, _ in top], dtype='U14'), np.array([s for _, s in top], np.float32))
    del L
    mids = list(out)
    off = np.r_[0, np.cumsum([len(out[m][0]) for m in mids])]
    np.savez(cache, mid=np.array(mids), off=off,
             ik=np.concatenate([out[m][0] for m in mids]) if mids else np.zeros(0, 'U14'),
             w=np.concatenate([out[m][1] for m in mids]) if mids else np.zeros(0, np.float32))
    print(f'  {name}: neighbours for {sum(len(v[0]) > 0 for v in out.values())}/{len(out)} molecules '
          f'{time.time() - t:.0f}s', flush=True)
    return out


def _cand_features_v2(args):
    smiles, nb_fp, w = args
    n = len(smiles)
    keys = ('an_mx_max', 'an_mx_wmean', 'an_k3', 'an_prof', 'an_prof_ll')
    if nb_fp is None or not len(w):
        return {k: np.zeros(n, np.float32) for k in keys}
    C = np.stack([fp_bits(s) for s in smiles]).astype(np.float32)
    N = nb_fp.astype(np.float32)

    def tani(a, b):
        inter = a @ b.T
        return inter / (a.sum(1, keepdims=True) + b.sum(1)[None, :] - inter + 1e-9)
    tm = tani(C[:, :NBITS_MORGAN], N[:, :NBITS_MORGAN]) * w[None, :]
    tx = tani(C[:, NBITS_MORGAN:], N[:, NBITS_MORGAN:])
    k3 = -np.sort(-tm, 1)[:, :3].mean(1)
    prof = (N * w[:, None]).sum(0) / w.sum()
    cn = np.sqrt(C.sum(1)) + 1e-9
    return {'an_mx_max': (tx * w[None, :]).max(1).astype(np.float32),
            'an_mx_wmean': ((tx * w[None, :]).sum(1) / w.sum()).astype(np.float32),
            'an_k3': k3.astype(np.float32),
            'an_prof': (C @ prof / (cn * np.linalg.norm(prof) + 1e-9)).astype(np.float32),
            'an_prof_ll': ((C @ np.log(prof + 0.02)) / (C.sum(1) + 1e-9)).astype(np.float32)}


def annotate(name, suffix='', v2=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = time.time()
    nbs_ik = neighbours(name)
    fpz = np.load('data/interim/struct_fp.npz')
    code = pd.Series(np.arange(len(fpz['ik14'])), index=fpz['ik14'])
    nbs = {}
    for mid, (ik, w) in nbs_ik.items():
        ok = np.isin(ik, code.index)
        if ok.any():
            P = np.unpackbits(fpz['fp'][code[ik[ok]].to_numpy()], axis=1)[:, :NBITS]
            nbs[mid] = (P if v2 else P[:, :NBITS_MORGAN], w[ok])
    rr = pd.read_parquet(f'data/val/{name}_rr{suffix}.parquet', columns=['molecule_id', 'smiles'])
    jobs, idxs = [], []
    for mid, g in rr.groupby('molecule_id', sort=False):
        P, w = nbs.get(str(mid), (None, np.zeros(0, np.float32)))
        jobs.append((g.smiles.tolist(), P, w)); idxs.append(g.index.to_numpy())
    fn = _cand_features_v2 if v2 else _cand_features
    cols = None
    with Pool(sidecar.n_procs()) as p:
        for ix, res in zip(idxs, p.imap(fn, jobs, chunksize=2)):
            if cols is None:
                cols = {k: np.zeros(len(rr), np.float32) for k in res}
            for k, v in res.items():
                cols[k][ix] = v
    out = f'data/val/{name}_rr{suffix}_analog{"2" if v2 else ""}.parquet'
    pq.write_table(pa.table(cols), out)
    print(f'  {name}: wrote {out} ({len(rr):,} rows) {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+')
    ap.add_argument('--suffix', default='')
    ap.add_argument('--v2', action='store_true', help='MACCS / profile features -> _analog2')
    a = ap.parse_args()
    for n in a.names:
        annotate(n, a.suffix, a.v2)
