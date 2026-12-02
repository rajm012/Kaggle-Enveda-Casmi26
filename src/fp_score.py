"""Score candidates against the spectrum->fingerprint model (src.train_fp).

1. predict(): run the model on each query spectrum, average bit probabilities over the molecule's
   spectra -> data/val/{name}_fppred.npz
2. score(): stream candidates per molecule, compute RDKit fingerprints (src.fp) and compare with the
   predicted probabilities -> row-aligned data/val/{name}_fpscore.parquet:
     fp_ll    Bernoulli log-likelihood of the candidate's bits (up to a per-molecule constant):
              sum over on-bits of logit(p)
     fp_cos   cosine(bits, p)
     fp_tani  soft Tanimoto  b.p / (|b| + |p|^2 - b.p)
     fp_rank  rank of fp_ll within the molecule (1 = best)

python -m src.fp_score v2np v2f0 [--run runs/fp_v1]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pyarrow as pa

from src import sidecar
from src.fp import NBITS, fp_bits

K = 64
SCHEMA = pa.schema([('fp_ll', pa.float32()), ('fp_cos', pa.float32()), ('fp_tani', pa.float32()),
                    ('fp_rank', pa.int32())])


def predict(name, run='runs/fp_v1', spec_path=None):
    import torch

    from src.train_fp import PeakTransformer, batch_tensors, build_meta
    from src.chem import TEST_ADDUCTS
    q = pd.read_parquet(f'data/val/{name}_queries.parquet')
    rows = q.row.to_numpy()
    d = np.load(spec_path or sidecar.spec_path(name))
    mz_all, it_all, off = d['mz'], d['inten'], d['offsets']
    n = len(rows)
    P_mz, P_it, lens = np.zeros((n, K), np.float32), np.zeros((n, K), np.float16), np.zeros(n, np.int64)
    for i, r in enumerate(rows):
        m = mz_all[off[r]:off[r + 1]][:K]
        P_mz[i, :len(m)] = m
        P_it[i, :len(m)] = it_all[off[r]:off[r] + len(m)]
        lens[i] = len(m)
    if 'ce' in q:   # test-style queries carry their own metadata
        aid = {a: i for i, a in enumerate(TEST_ADDUCTS)}
        meta = pd.DataFrame({'prec': q.precursor_mz.to_numpy(np.float32),
                             'adduct_id': q.adduct.map(aid).fillna(-1).astype(np.int16).to_numpy(),
                             'pos': q.ionization_mode.eq('positive').to_numpy(),
                             'tims': q.instrument_type.eq('timsTOF').to_numpy(),
                             'ce': q.ce.to_numpy(np.float32)})
    else:
        meta = build_meta().iloc[rows].reset_index(drop=True)
    meta_np = {c: meta[c].to_numpy() for c in ['prec', 'adduct_id', 'pos', 'tims', 'ce']}
    meta_np['pos'] = meta_np['pos'].astype(np.float32); meta_np['tims'] = meta_np['tims'].astype(np.float32)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(f'{run}/model.pt', map_location=dev, weights_only=False)
    model = PeakTransformer(d=ck['args']['d'], layers=ck['args']['layers']).to(dev).eval()
    model.load_state_dict(ck['model'])
    probs = np.zeros((n, NBITS), np.float32)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
        for s in range(0, n, 1024):
            idx = np.arange(s, min(n, s + 1024))
            probs[idx] = torch.sigmoid(model(*batch_tensors(idx, P_mz, P_it, lens, meta_np, dev)).float()).cpu().numpy()
    df = pd.DataFrame({'molecule_id': q.molecule_id.to_numpy()})
    mids = df.molecule_id.unique()
    pm = np.stack([probs[np.flatnonzero(df.molecule_id.to_numpy() == m)].mean(0) for m in mids])
    np.savez(f'data/val/{name}_fppred.npz', molecule_id=mids.astype(str), p=pm.astype(np.float32))
    print(f'  {name}: predicted {n} spectra -> {len(mids)} molecules', flush=True)


def _score_molecule(args):
    smiles, p = args
    p = np.clip(p.astype(np.float64), 1e-4, 1 - 1e-4)
    w = np.log(p / (1 - p))
    pp = (p * p).sum()
    ll, cos, tani = [], [], []
    for s in range(0, len(smiles), 4000):
        B = np.stack([fp_bits(x) for x in smiles[s:s + 4000]]).astype(np.float32)
        bp, nb = B @ p, B.sum(1)
        ll.append(B @ w)
        cos.append(bp / (np.sqrt(nb * pp) + 1e-9))
        tani.append(bp / (nb + pp - bp + 1e-9))
    ll = np.concatenate(ll)
    rank = (-ll).argsort().argsort() + 1
    return {'fp_ll': ll, 'fp_cos': np.concatenate(cos), 'fp_tani': np.concatenate(tani), 'fp_rank': rank}


def score(name, procs=None):
    z = np.load(f'data/val/{name}_fppred.npz')
    pred = dict(zip(z['molecule_id'], z['p']))
    sidecar.stream(name, 'fpscore', SCHEMA, lambda mid, u: (u.smiles.tolist(), pred[mid]), _score_molecule,
                   procs, read_cols=('smiles',))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*', default=['v2np'])
    ap.add_argument('--run', default='runs/fp_v1')
    ap.add_argument('--skip_predict', action='store_true')
    a = ap.parse_args()
    for nm in a.names:
        if not a.skip_predict:
            predict(nm, a.run)
        score(nm)
