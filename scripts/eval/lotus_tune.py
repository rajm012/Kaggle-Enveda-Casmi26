"""Tune the LOTUS rescue gate on the held-out rare-NP panel."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get('CASMI_ROOT', r'C:\Users\GPU2\casmi26'))
sys.path.insert(0, str(ROOT / 'code_v3'))
from casmi import chem, fpnet  # noqa: E402

NB = 10226
PPMS = tuple(float(x) for x in os.environ.get('PPMS', '3,5,7,10').split(','))
t0 = time.time()


def log(*args):
    print(f'[{time.time()-t0:7.1f}s]', *args, flush=True)


def zscore(values):
    values = np.asarray(values, np.float64)
    values = np.where(np.isfinite(values), values, -1e9)
    std = values.std()
    return (values - values.mean()) / std if std > 1e-9 else np.zeros_like(values)


def main():
    q = np.load(ROOT / 'obscure_items.npz')
    meta = np.load(ROOT / 'obscure_meta.npz')
    lot = pd.read_parquet(ROOT / 'lotus_cand.parquet')
    lot_fp = np.load(ROOT / 'lotus_fp_packed.npy', mmap_mode='r')
    items = []
    for i in range(len(q['off']) - 1):
        a, b = int(q['off'][i]), int(q['off'][i + 1])
        mz, it = fpnet.prep_peaks(q['mz'][a:b], q['it'][a:b], float(q['prec'][i]))
        items.append(dict(mz=mz, it=it, prec=float(q['prec'][i]), adduct_ix=int(q['adix'][i]),
                          ce=float(np.nan_to_num(q['ce'][i])), ce_known=float(q['ce_known'][i]),
                          n_merged=min(int(q['n_merged'][i]), 8), mode=float(q['mode'][i])))
    bank = fpnet.ModelBank([ROOT / 'fpnet_fold0.pt'], 'cuda')
    logits = bank.logits(items, bs=64).astype(np.float32)
    log('logits ready', logits.shape)

    mo = np.asarray(meta['molecule'], np.int64)
    truth = np.asarray(meta['truth'], bool)
    meta_ik = np.char.decode(meta['ik14']).astype(str)
    fpn = np.asarray(meta['score'], np.float64)
    channel = (np.asarray(meta['lsid'], np.float64) + np.asarray(meta['lpmid'], np.float64)
               + (np.asarray(meta['np'], np.float64) > 0)
               + 0.5 * np.log1p(np.asarray(meta['lotus_refs'], np.float64))
               + 0.5 * np.asarray(meta['lsyn'], np.float64))
    plant = np.asarray(meta['plant'], np.float64)
    npf = (np.asarray(meta['np'], np.float64) > 0).astype(np.float64)
    mi = np.asarray(q['mol_idx'], np.int64)
    neutral = chem.neutral_mass(np.asarray(q['prec'], np.float64),
                                np.asarray(chem.ADDUCT_LIST, dtype=object)[np.asarray(q['adix'], np.int64)])
    lot_mass = lot.monoisotopic_mass.to_numpy(np.float64)
    lot_ik = lot.inchikey14.astype(str).to_numpy()
    mols = np.unique(mo)
    pool_keys = set(pd.read_parquet(ROOT / 'pool_meta.parquet').key.astype(str).str[:14])

    base_order, base_rr, absent = [], [], []
    for mol in mols:
        ix = np.flatnonzero(mo == mol)
        t = int(np.flatnonzero(truth[ix])[0])
        is_absent = meta_ik[ix[t]] not in pool_keys
        if is_absent:
            ix = ix[~truth[ix]]
        score = zscore(fpn[ix]) + 0.2 * channel[ix] + plant[ix] + npf[ix]
        order = np.argsort(-score, kind='stable')
        rank = 999 if is_absent else int(np.flatnonzero(order == t)[0]) + 1
        base_order.append(ix[order[:25]])
        base_rr.append(1.0 / rank if rank <= 25 else 0.0)
        absent.append(is_absent)
    base_mrr = float(np.mean(base_rr))
    log('base mrr', round(base_mrr, 6), 'absent', int(sum(absent)))

    windows = {}
    for ppm in PPMS:
        window = []
        for mol in mols:
            si = np.flatnonzero(mi == mol)
            rows: set[int] = set()
            for mass in neutral[si]:
                if not np.isfinite(mass):
                    continue
                lo = int(np.searchsorted(lot_mass, mass * (1 - ppm * 1e-6), 'left'))
                hi = int(np.searchsorted(lot_mass, mass * (1 + ppm * 1e-6), 'right'))
                rows.update(range(lo, hi))
            rows = np.asarray(sorted(rows), np.int64)
            if not len(rows):
                window.append((rows, np.zeros((len(si), 0), np.float32)))
                continue
            fp = fpnet.unpack_gpu(torch.from_numpy(np.asarray(lot_fp[rows])).to('cuda'), NB)
            z = torch.from_numpy(logits[si]).to('cuda')
            window.append((rows, (z @ fp.T).float().cpu().numpy()))
        windows[ppm] = window
        log('window', ppm, 'mean', round(float(np.mean([len(r) for r, _ in window])), 1),
            'max', max(len(r) for r, _ in window))

    scores = {}
    for ppm in PPMS:
        for method in ('mean', 'median', 'top2'):
            vals = []
            for qi, (rows, x) in enumerate(windows[ppm]):
                if not len(rows):
                    vals.append((rows, np.zeros(0)))
                elif method == 'mean':
                    vals.append((rows, x.mean(0)))
                elif method == 'median':
                    vals.append((rows, np.median(x, 0)))
                else:
                    vals.append((rows, np.sort(x, 0)[-2:].mean(0) if len(x) > 1 else x[0]))
            scores[ppm, method] = vals
    log('candidate scores ready')

    raw_cache = {}
    pool_fp = np.load(ROOT / 'obscure_fp_packed.npy', mmap_mode='r')
    def current_raw(qi, method):
        key = (qi, method)
        if key not in raw_cache:
            si = np.flatnonzero(mi == qi)
            fp = fpnet.unpack_gpu(torch.from_numpy(np.asarray(pool_fp[base_order[qi]])).to('cuda'), NB)
            x = (torch.from_numpy(logits[si]).to('cuda') @ fp.T).float().cpu().numpy()
            if method == 'mean':
                raw_cache[key] = x.mean(0)
            elif method == 'median':
                raw_cache[key] = np.median(x, 0)
            else:
                raw_cache[key] = np.sort(x, 0)[-2:].mean(0) if len(x) > 1 else x[0]
        return raw_cache[key]

    def evaluate(ppm, method, max_pos, margin, gap=0.0, consensus=False):
        rr, rows_out = [], []
        rescued = lost = 0
        for qi, mol in enumerate(mols):
            ix = np.flatnonzero(mo == mol)
            t = int(np.flatnonzero(truth[ix])[0])
            truth_ik = meta_ik[ix[t]]
            cur_ik = [meta_ik[j] for j in base_order[qi]]
            cur_score = list(current_raw(qi, method))
            rows, cand_score = scores[ppm, method][qi]
            old_rank = next((i + 1 for i, k in enumerate(cur_ik) if k == truth_ik), 999)
            if len(rows):
                keep = np.asarray([k not in cur_ik for k in lot_ik[rows]])
                rows, cand_score = rows[keep], cand_score[keep]
            chosen = []
            if len(rows):
                take = np.argsort(-cand_score, kind='stable')[:3]
                chosen = [(int(rows[i]), float(cand_score[i])) for i in take]
            if consensus and len(chosen):
                cons_rows, cons_score = scores[ppm, 'mean'][qi]
                if len(cons_rows):
                    best_mean = int(cons_rows[int(np.argmax(cons_score))])
                    chosen = [x for x in chosen if x[0] == best_mean]
            if gap > 0 and len(chosen) > 1 and chosen[0][1] - chosen[1][1] < gap:
                chosen = []
            for row, score in chosen:
                if score <= cur_score[-1] + margin:
                    continue
                pos = int(np.sum(np.asarray(cur_score) > score))
                if pos > max_pos:
                    continue
                cur_ik.insert(min(pos, 24), str(lot_ik[row]))
                cur_score.insert(min(pos, 24), score)
                cur_ik, cur_score = cur_ik[:25], cur_score[:25]
                break
            new_rank = next((i + 1 for i, k in enumerate(cur_ik) if k == truth_ik), 999)
            if new_rank < old_rank:
                rescued += 1
            elif new_rank > old_rank:
                lost += 1
            if absent[qi]:
                rows_out.append((truth_ik, old_rank, new_rank, chosen[:1]))
            rr.append(1.0 / new_rank if new_rank <= 25 else 0.0)
        return float(np.mean(rr)), rescued, lost, rows_out

    results = []
    for ppm in PPMS:
        for method in ('mean', 'median', 'top2'):
            for max_pos in (0, 1, 2, 3, 4, 5, 7, 10, 24):
                for margin in (0, 2, 5, 7.5, 10, 12.5, 15, 20):
                    for gap in (0, 2, 5, 10):
                        mrr, rescued, lost, _ = evaluate(ppm, method, max_pos, margin, gap)
                        results.append(dict(ppm=ppm, method=method, max_pos=max_pos, margin=margin,
                                            gap=gap, mrr=mrr, delta=mrr - base_mrr,
                                            rescued=rescued, lost=lost))
            log('grid', ppm, method, 'done')
    results.sort(key=lambda r: -r['mrr'])
    out = pd.DataFrame(results)
    out.to_csv(ROOT / 'lotus_tune.csv', index=False)
    for row in results[:30]:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    best = results[0]
    _, _, _, detail = evaluate(best['ppm'], best['method'], best['max_pos'], best['margin'], best['gap'])
    print('DETAILS')
    for item in detail:
        print(item)
    print('DONE')


if __name__ == '__main__':
    main()
