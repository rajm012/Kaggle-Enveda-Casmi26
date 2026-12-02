"""Contrastive spectrum<->molecule model (CLIP-style), trained to rank the true structure above
isobaric PubChem decoys (src.hardneg) - i.e. directly on the test-time ranking problem.

Spectrum encoder: PeakTransformer trunk initialised from fp_v1 (keeps its fingerprint head as an
auxiliary BCE loss). Molecule encoder: MLP on the 4263-bit fingerprint. Loss per spectrum: softmax over
[true structure, its K hard negatives, other structures in the batch].

Same split as fp_v1 (fold_identity != 0, minus v2np groups), so v2f0/v2np stay clean.
python -m src.train_clr --epochs 3 --out runs/clr_v1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.fp import NBITS
from src.train_fp import K, PeakTransformer, batch_tensors, build_meta, padded_store, sinus


class SpecEnc(nn.Module):
    def __init__(self, trunk: PeakTransformer, dim=512):
        super().__init__()
        self.t = trunk
        d = trunk.head[1].in_features
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim))

    def forward(self, mz, it, lens, prec, adduct, pos, tims, ce):
        t = self.t
        nl = (prec.unsqueeze(1) - mz).clamp(min=0)
        x = t.peak(torch.cat([sinus(mz), sinus(nl), it.unsqueeze(-1)], -1))
        g = torch.cat([sinus(prec), pos.unsqueeze(1), tims.unsqueeze(1), (ce / 100).unsqueeze(1)], -1)
        g = t.glob(g) + t.adduct(adduct + 1)
        x = torch.cat([g.unsqueeze(1), x], 1)
        mask = torch.arange(K + 1, device=mz.device).unsqueeze(0) > lens.unsqueeze(1)
        h = t.enc(x, src_key_padding_mask=mask)[:, 0]
        return F.normalize(self.proj(h), dim=-1), t.head(h)


class MolEnc(nn.Module):
    def __init__(self, dim=512, hidden=1536, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NBITS, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, b):
        return F.normalize(self.net(b), dim=-1)


class CLR(nn.Module):
    def __init__(self, trunk, dim=512):
        super().__init__()
        self.spec = SpecEnc(trunk, dim)
        self.mol = MolEnc(dim)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))


def unpack(packed_rows):
    return torch.from_numpy(np.unpackbits(packed_rows, axis=1)[:, :NBITS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--k', type=int, default=16, help='hard negatives per spectrum')
    ap.add_argument('--aux', type=float, default=0.3, help='weight of the fingerprint BCE loss')
    ap.add_argument('--init', default='runs/fp_v1/model.pt')
    ap.add_argument('--out', default='runs/clr_v1')
    ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--n_val', type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = a.device
    torch.manual_seed(0); np.random.seed(0)

    meta = build_meta()
    held_np = set(pd.read_parquet('data/val/v2np_queries.parquet').group)
    usable = (meta.adduct_id >= 0) & meta.ppm_ok
    tr_idx = np.flatnonzero(usable & (meta.fold != 0) & ~meta.group.isin(held_np))
    val_idx = np.random.default_rng(0).choice(np.flatnonzero(usable & (meta.fold == 0)), a.n_val, replace=False)
    w = np.where(meta.tims.to_numpy()[tr_idx], 2.0, 1.0); w /= w.sum()

    fpz = np.load('data/interim/struct_fp.npz')
    code = pd.Series(np.arange(len(fpz['ik14'])), index=fpz['ik14'])
    y_row = code.reindex(meta.ik14).to_numpy()
    POS = fpz['fp']                                   # packed (n_struct, 533)
    hn = np.load('data/interim/hardneg.npz')
    assert (hn['ik14'] == fpz['ik14']).all()
    NEG_IDX, NEG_FP = hn['neg'][:, :a.k], hn['fp']
    print(f'train {len(tr_idx):,} spectra, val {len(val_idx):,}; negatives {NEG_FP.shape[0]:,}', flush=True)

    P_mz, P_it, lens = padded_store()
    meta_np = {c: meta[c].to_numpy() for c in ['prec', 'adduct_id', 'pos', 'tims', 'ce']}
    meta_np['pos'] = meta_np['pos'].astype(np.float32); meta_np['tims'] = meta_np['tims'].astype(np.float32)

    ck = torch.load(a.init, map_location='cpu', weights_only=False)
    trunk = PeakTransformer(d=ck['args']['d'], layers=ck['args']['layers'])
    trunk.load_state_dict(ck['model'])
    model = CLR(trunk).to(dev)
    opt = torch.optim.AdamW([{'params': model.spec.t.parameters(), 'lr': a.lr * 0.5},
                             {'params': list(model.spec.proj.parameters()) + list(model.mol.parameters())
                              + [model.logit_scale], 'lr': a.lr}], weight_decay=0.01)
    spe = len(tr_idx) // a.bs
    total = a.max_steps or a.epochs * spe
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr * 0.5, a.lr], total_steps=total, pct_start=0.05)

    def batch(idx):
        x = batch_tensors(idx, P_mz, P_it, lens, meta_np, dev)
        s = y_row[idx].astype(np.int64)
        pos = unpack(POS[s]).to(dev, non_blocking=True).float()
        ni = NEG_IDX[s]                                   # (B, k), -1 = missing
        neg = unpack(NEG_FP[np.maximum(ni, 0).ravel()]).to(dev, non_blocking=True).float()
        return x, s, pos, neg, torch.as_tensor(ni >= 0, device=dev)

    def logits_for(model, x, pos, neg, valid, s):
        z, fp_logit = model.spec(*x)
        B = z.shape[0]
        mp = model.mol(pos)
        mn = model.mol(neg).view(B, -1, mp.shape[1])
        scale = model.logit_scale.exp().clamp(max=100)
        l_pos = (z * mp).sum(-1, keepdim=True)
        l_hard = torch.einsum('bd,bkd->bk', z, mn).masked_fill(~valid, -1e4)
        l_batch = z @ mp.T
        same = torch.as_tensor(s[:, None] == s[None, :], device=z.device)
        l_batch = l_batch.masked_fill(same, -1e4)          # also removes the diagonal (own positive)
        return scale * torch.cat([l_pos, l_hard, l_batch], 1), fp_logit, l_pos, l_hard

    def evaluate():
        model.eval(); acc, mrr, acc_fp, mrr_fp = [], [], [], []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            for st in range(0, len(val_idx), 512):
                idx = val_idx[st:st + 512]
                x, s, pos, neg, valid = batch(idx)
                _, fp_logit, l_pos, l_hard = logits_for(model, x, pos, neg, valid, s)
                r = 1 + ((l_hard.float() > l_pos.float()) & valid).sum(1)
                acc.append((r == 1).float().mean().item()); mrr.append((1.0 / r).mean().item())
                lw = fp_logit.float()                         # fp-head log-likelihood ranking (fp_v1-style)
                ll_pos = (pos * lw).sum(1, keepdim=True)
                ll_neg = torch.einsum('bkn,bn->bk', neg.view(len(idx), -1, NBITS), lw)
                r2 = 1 + ((ll_neg > ll_pos) & valid).sum(1)
                acc_fp.append((r2 == 1).float().mean().item()); mrr_fp.append((1.0 / r2).mean().item())
        model.train()
        return {'clr_top1': np.mean(acc), 'clr_mrr17': np.mean(mrr), 'fphead_top1': np.mean(acc_fp),
                'fphead_mrr17': np.mean(mrr_fp)}

    print('VAL step 0', evaluate(), flush=True)
    step, t0, log = 0, time.time(), []
    model.train()
    while step < total:
        idx = np.random.choice(tr_idx, a.bs, p=w)
        x, s, pos, neg, valid = batch(idx)
        with torch.autocast(dev, dtype=torch.bfloat16):
            lg, fp_logit, _, _ = logits_for(model, x, pos, neg, valid, s)
        loss_c = F.cross_entropy(lg.float(), torch.zeros(len(idx), dtype=torch.long, device=dev))
        loss_a = F.binary_cross_entropy_with_logits(fp_logit.float(), pos)
        loss = loss_c + a.aux * loss_a
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 500 == 0:
            print(f'step {step}/{total} loss {loss_c.item():.3f} aux {loss_a.item():.4f} '
                  f'T {1 / model.logit_scale.exp().item():.3f} {time.time() - t0:.0f}s', flush=True)
        if step % spe == 0 or step == total:
            v = evaluate(); v.update(step=step, time=time.time() - t0); log.append(v)
            print('VAL', v, flush=True)
            torch.save({'model': model.state_dict(), 'args': vars(a), 'trunk_args': ck['args']}, out / 'model.pt')
            json.dump(log, open(out / 'log.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
