"""Spectrum -> fingerprint model (peak transformer). Trained on fold_identity != 0, excluding the
v2np held-out identity groups, so both V2 sets are clean.

python -m src.train_fp --epochs 6 --out runs/fp_v1
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.chem import ADDUCT_SHIFT, TEST_ADDUCTS
from src.fp import NBITS

K = 64
ADDUCT_ID = {a: i for i, a in enumerate(TEST_ADDUCTS)}
FOLDS = 'data/external/dmitriigluzdov__casmi26-identity-disjoint-validation-folds/spectra_folds.parquet'


# ----------------------------------------------------------------------------- data
def padded_store(path='data/interim/train_spec.npz'):
    d = np.load(path)
    mz, it, off = d['mz'], d['inten'], d['offsets']
    n = len(off) - 1
    lens = np.minimum(np.diff(off), K)
    P_mz = np.zeros((n, K), np.float32)
    P_it = np.zeros((n, K), np.float16)
    sid = np.repeat(np.arange(n), np.diff(off))
    rank = np.arange(len(mz)) - off[sid]
    keep = rank < K
    P_mz[sid[keep], rank[keep]] = mz[keep]
    P_it[sid[keep], rank[keep]] = it[keep]
    return P_mz, P_it, lens


def ce_mean(path='data/raw/train.parquet'):
    pf = pq.ParquetFile(path)
    out = []
    for g in range(pf.num_row_groups):
        col = pf.read_row_group(g, columns=['collision_energy_ev']).column(0).to_pylist()
        out.append(np.array([np.mean(x) if x else np.nan for x in col], np.float32))
    return np.concatenate(out)


def build_meta():
    cache = Path('data/interim/train_fpmeta.parquet')
    if cache.exists():
        return pd.read_parquet(cache)
    m = pd.read_parquet('data/interim/train_meta.parquet',
                        columns=['inchikey14', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz',
                                 'precursor_error_ppm'])
    f = pd.read_parquet(FOLDS, columns=['identity_group', 'fold_identity'])
    out = pd.DataFrame({
        'ik14': m.inchikey14.astype(str).to_numpy(),
        'adduct_id': m.adduct.astype(str).map(ADDUCT_ID).fillna(-1).astype(np.int16).to_numpy(),
        'pos': (m.ionization_mode.astype(str) == 'positive').to_numpy(),
        'tims': (m.instrument_type.astype(str) == 'timsTOF').to_numpy(),
        'prec': m.precursor_mz.to_numpy(np.float32),
        'ppm_ok': m.precursor_error_ppm.abs().lt(20).to_numpy(),
        'ce': ce_mean(),
        'group': f.identity_group.to_numpy(),
        'fold': f.fold_identity.to_numpy(),
    })
    out.to_parquet(cache)
    return out


# ----------------------------------------------------------------------------- model
def sinus(x, n_freq=32, min_period=1e-3, max_period=1e4):
    """x: (...,) -> (..., 2*n_freq) multi-scale sinusoid (resolves ~1 mDa)."""
    freqs = torch.exp(torch.linspace(math.log(2 * math.pi / max_period), math.log(2 * math.pi / min_period),
                                     n_freq, device=x.device))
    a = x.unsqueeze(-1) * freqs
    return torch.cat([a.sin(), a.cos()], -1)


class PeakTransformer(nn.Module):
    def __init__(self, d=256, layers=4, heads=8, nbits=NBITS, dropout=0.1):
        super().__init__()
        self.peak = nn.Sequential(nn.Linear(64 + 64 + 1, d), nn.GELU(), nn.Linear(d, d))
        self.glob = nn.Sequential(nn.Linear(64 + 3, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(len(TEST_ADDUCTS) + 1, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True,
                                         activation='gelu')
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1024), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(1024, nbits))

    def forward(self, mz, it, lens, prec, adduct, pos, tims, ce):
        B = mz.shape[0]
        nl = (prec.unsqueeze(1) - mz).clamp(min=0)
        x = self.peak(torch.cat([sinus(mz), sinus(nl), it.unsqueeze(-1)], -1))
        g = torch.cat([sinus(prec), pos.unsqueeze(1), tims.unsqueeze(1), (ce / 100).unsqueeze(1)], -1)
        g = self.glob(g) + self.adduct(adduct + 1)
        x = torch.cat([g.unsqueeze(1), x], 1)
        mask = torch.arange(K + 1, device=mz.device).unsqueeze(0) > lens.unsqueeze(1)  # True = pad
        h = self.enc(x, src_key_padding_mask=mask)
        return self.head(h[:, 0])


def batch_tensors(idx, P_mz, P_it, lens, meta_np, dev):
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt).to(dev, non_blocking=True)
    return (t(P_mz[idx]), t(P_it[idx].astype(np.float32)), t(lens[idx], torch.long), t(meta_np['prec'][idx]),
            t(meta_np['adduct_id'][idx], torch.long), t(meta_np['pos'][idx]), t(meta_np['tims'][idx]),
            t(np.nan_to_num(meta_np['ce'][idx], nan=30.0)))


# ----------------------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--tims_weight', type=float, default=2.0, help='oversample timsTOF spectra')
    ap.add_argument('--out', default='runs/fp_v1')
    ap.add_argument('--max_steps', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    torch.manual_seed(0); np.random.seed(0)

    meta = build_meta()
    held_np = set(pd.read_parquet('data/val/v2np_queries.parquet').group)
    usable = (meta.adduct_id >= 0) & meta.ppm_ok
    train_mask = usable & (meta.fold != 0) & ~meta.group.isin(held_np)
    val_idx = np.flatnonzero(usable & (meta.fold == 0))
    val_idx = np.random.default_rng(0).choice(val_idx, 20000, replace=False)
    tr_idx = np.flatnonzero(train_mask)
    w = np.where(meta.tims.to_numpy()[tr_idx], a.tims_weight, 1.0); w /= w.sum()
    print(f'train spectra {len(tr_idx):,}  val {len(val_idx):,}', flush=True)

    fpz = np.load('data/interim/struct_fp.npz')
    code = pd.Series(np.arange(len(fpz['ik14'])), index=fpz['ik14'])
    y_row = code.reindex(meta.ik14).to_numpy()
    assert not np.isnan(y_row[tr_idx].astype(float)).any()
    Y = torch.as_tensor(np.unpackbits(fpz['fp'], axis=1)[:, :NBITS])  # uint8 on CPU (~1.2 GB)

    P_mz, P_it, lens = padded_store()
    meta_np = {c: meta[c].to_numpy() for c in ['prec', 'adduct_id', 'pos', 'tims', 'ce']}
    meta_np['pos'] = meta_np['pos'].astype(np.float32); meta_np['tims'] = meta_np['tims'].astype(np.float32)

    model = PeakTransformer(d=a.d, layers=a.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps_per_epoch = len(tr_idx) // a.bs
    total = a.max_steps or a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.03)
    print(f'params {sum(p.numel() for p in model.parameters())/1e6:.1f}M, steps {total}', flush=True)

    def evaluate():
        model.eval(); losses, tani = [], []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for s in range(0, len(val_idx), 2048):
                idx = val_idx[s:s + 2048]
                logit = model(*batch_tensors(idx, P_mz, P_it, lens, meta_np, dev)).float()
                y = Y[y_row[idx]].to(dev).float()
                losses.append(F.binary_cross_entropy_with_logits(logit, y).item())
                p = (logit > 0).float()
                tani.append(((p * y).sum(1) / ((p + y).clamp(max=1).sum(1) + 1e-6)).mean().item())
        model.train()
        return float(np.mean(losses)), float(np.mean(tani))

    step, t0, log = 0, time.time(), []
    model.train()
    while step < total:
        idx = np.random.choice(tr_idx, a.bs, p=w)
        x = batch_tensors(idx, P_mz, P_it, lens, meta_np, dev)
        y = Y[y_row[idx]].to(dev, non_blocking=True).float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logit = model(*x)
        loss = F.binary_cross_entropy_with_logits(logit.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 500 == 0:
            print(f'step {step}/{total} loss {loss.item():.4f} {time.time()-t0:.0f}s', flush=True)
        if step % steps_per_epoch == 0 or step == total:
            vl, vt = evaluate()
            log.append({'step': step, 'val_bce': vl, 'val_tanimoto@0.5': vt, 'time': time.time() - t0})
            print('VAL', log[-1], flush=True)
            torch.save({'model': model.state_dict(), 'args': vars(a)}, out / 'model.pt')
            json.dump(log, open(out / 'log.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
