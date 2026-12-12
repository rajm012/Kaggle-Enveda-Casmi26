"""Evaluate a LOTUS mass-window rescue on the held-out rare-NP panel."""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get('CASMI_ROOT', 'casmi26'))
sys.path.insert(0, str(ROOT / 'code_v3'))
from casmi import chem, fpnet  # noqa: E402

NB = 10226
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
    log('items', len(items))
    bank = fpnet.ModelBank([ROOT / 'fpnet_fold0.pt'], 'cuda')
    logits = bank.logits(items, bs=64).astype(np.float32)
    log('logits', logits.shape)

    mo = np.asarray(meta['molecule'], np.int64)
    truth = np.asarray(meta['truth'], bool)
    meta_ik = np.char.decode(meta['ik14']).astype(str)
    fpn = np.asarray(meta['score'], np.float64)
    lsid = np.asarray(meta['lsid'], np.float64)
    lpmid = np.asarray(meta['lpmid'], np.float64)
    npf = (np.asarray(meta['np'], np.float64) > 0).astype(np.float64)
    lotus_refs = np.log1p(np.asarray(meta['lotus_refs'], np.float64))
    lsyn = np.asarray(meta['lsyn'], np.float64)
    plant = np.asarray(meta['plant'], np.float64)
    channel = lsid + lpmid + npf + 0.5 * lotus_refs + 0.5 * lsyn

    mi = np.asarray(q['mol_idx'], np.int64)
    neutral = chem.neutral_mass(np.asarray(q['prec'], np.float64),
                                np.asarray(chem.ADDUCT_LIST, dtype=object)[np.asarray(q['adix'], np.int64)])
    lot_mass = lot.monoisotopic_mass.to_numpy(np.float64)
    lot_ik = lot.inchikey14.astype(str).to_numpy()
    mols = np.unique(mo)

    pool = pd.read_parquet(ROOT / 'pool_meta.parquet')
    pool_keys = set(pool.key.astype(str).str[:14])
    base_order = []
    base_rr = []
    base_ranks = []
    for mol in mols:
        ix = np.flatnonzero(mo == mol)
        t = int(np.flatnonzero(truth[ix])[0])
        truth_ik = meta_ik[ix[t]]
        absent = truth_ik not in pool_keys
        if absent:
            ix = ix[~truth[ix]]
        score = zscore(fpn[ix]) + 0.2 * channel[ix] + plant[ix] + npf[ix]
        order = np.argsort(-score, kind='stable')
        rank = 999 if absent else int(np.flatnonzero(order == t)[0]) + 1
        base_order.append(ix[order[:25]])
        base_ranks.append(rank)
        base_rr.append(1.0 / rank if rank <= 25 else 0.0)
    log('base mrr', round(float(np.mean(base_rr)), 6), 'top1', int(sum(r == 1 for r in base_ranks)),
        'in25', int(sum(r <= 25 for r in base_ranks)))

    # Reusable item x candidate scores for each window tolerance.
    windows = {}
    for ppm in (10.0, 20.0, 50.0):
        window = []
        for mol in mols:
            si = np.flatnonzero(mi == mol)
            masses = neutral[si]
            masses = masses[np.isfinite(masses)]
            rows: set[int] = set()
            for mass in masses:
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
        log('window', ppm, 'mean', round(float(np.mean([len(r) for r, _ in window])), 2),
            'max', max(len(r) for r, _ in window))

    pool_fp = np.load(ROOT / 'obscure_fp_packed.npy', mmap_mode='r')
    base_raw = {name: [] for name in ('mean', 'max', 'median', 'top2', 'merged')}
    for qi, mol in enumerate(mols):
        si = np.flatnonzero(mi == mol)
        current = base_order[qi]
        fp = fpnet.unpack_gpu(torch.from_numpy(np.asarray(pool_fp[current])).to('cuda'), NB)
        x = (torch.from_numpy(logits[si]).to('cuda') @ fp.T).float().cpu().numpy()
        base_raw['mean'].append(x.mean(0))
        base_raw['max'].append(x.max(0))
        base_raw['median'].append(np.median(x, 0))
        base_raw['top2'].append(np.sort(x, 0)[-2:].mean(0) if len(si) > 1 else x[0])
        merged = [i for i in si if int(q['kind'][i]) == 1] or list(si)
        pos = {int(j): i for i, j in enumerate(si)}
        base_raw['merged'].append(x[[pos[j] for j in merged]].mean(0))
    log('base raw scores ready')

    methods = ['mean', 'max', 'median', 'top2', 'merged']
    overlap = {m: ([], []) for m in methods}
    for qi, mol in enumerate(mols):
        rows, x = windows[10.0][qi]
        if not len(rows):
            continue
        ix = np.flatnonzero(mo == mol)
        lookup = {meta_ik[j]: fpn[j] for j in ix}
        mask = np.asarray([k in lookup for k in lot_ik[rows]])
        if not mask.any():
            continue
        si = np.flatnonzero(mi == mol)
        merged = [i for i in si if int(q['kind'][i]) == 1]
        merged = merged or list(si)
        for name in methods:
            if name == 'mean':
                score = x.mean(0)
            elif name == 'max':
                score = x.max(0)
            elif name == 'median':
                score = np.median(x, 0)
            elif name == 'top2':
                score = np.sort(x, 0)[-2:].mean(0) if len(si) > 1 else x[0]
            else:
                pos = {int(j): i for i, j in enumerate(si)}
                score = x[[pos[j] for j in merged]].mean(0)
            overlap[name][0].extend(score[mask].tolist())
            overlap[name][1].extend([lookup[k] for k in lot_ik[rows][mask]])
    calibration = {}
    for name in methods:
        x, y = map(np.asarray, overlap[name])
        r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else 0.0
        b, a = np.polyfit(x, y, 1) if len(x) > 2 else (1.0, 0.0)
        calibration[name] = (float(a), float(b))
        log('calib', name, 'n', len(x), 'corr', round(r, 4), 'a,b', round(float(a), 3), round(float(b), 3))

    def candidate_scores(qi, ppm, method, calibrate=True):
        rows, x = windows[ppm][qi]
        if not len(rows):
            return rows, np.zeros(0)
        if method == 'mean':
            score = x.mean(0)
        elif method == 'max':
            score = x.max(0)
        elif method == 'median':
            score = np.median(x, 0)
        elif method == 'top2':
            score = np.sort(x, 0)[-2:].mean(0) if x.shape[0] > 1 else x[0]
        else:
            si = np.flatnonzero(mi == mols[qi])
            merged = [i for i in si if int(q['kind'][i]) == 1] or list(si)
            pos = {int(j): i for i, j in enumerate(si)}
            score = x[[pos[j] for j in merged]].mean(0)
        if calibrate:
            a, b = calibration[method]
            score = a + b * score
        return rows, score

    log('truth candidates (mean, 10 ppm, tail threshold):')
    for qi, mol in enumerate(mols):
        ix = np.flatnonzero(mo == mol)
        t = int(np.flatnonzero(truth[ix])[0])
        truth_ik = meta_ik[ix[t]]
        if truth_ik in pool_keys:
            continue
        rows, score = candidate_scores(qi, 10.0, 'mean')
        hit = np.flatnonzero(lot_ik[rows] == truth_ik) if len(rows) else []
        current = base_order[qi]
        log(truth_ik, 'base_rank', base_ranks[qi], 'nwin', len(rows),
            'hit', int(hit[0]) if len(hit) else -1,
            'cand', round(float(score[hit[0]]), 2) if len(hit) else None,
            'gate', round(float(fpn[current[-1]]), 2),
            'range', (round(float(score.min()), 2), round(float(score.max()), 2)) if len(rows) else None)

    def evaluate(ppm, method, policy, k=3, margin=0.0, calibrate=True):
        rr = []
        rescued = lost = changed = 0
        details = []
        for qi, mol in enumerate(mols):
            ix = np.flatnonzero(mo == mol)
            t = int(np.flatnonzero(truth[ix])[0])
            truth_ik = meta_ik[ix[t]]
            current_ik = [str(meta_ik[j]) for j in base_order[qi]]
            current_score = ([float(fpn[j]) for j in base_order[qi]] if calibrate
                             else list(base_raw[method][qi]))
            old_rank = next((i + 1 for i, j in enumerate(current_ik) if j == truth_ik), 999)
            rows, cand_score = candidate_scores(qi, ppm, method, calibrate)
            if len(rows):
                keep = [i for i, k in enumerate(lot_ik[rows]) if k not in current_ik]
                rows, cand_score = rows[keep], cand_score[keep]
                take = np.argsort(-cand_score, kind='stable')[:k]
                chosen = [(int(rows[i]), float(cand_score[i])) for i in take]
            else:
                chosen = []
            if policy == 'tail':
                threshold = current_score[-1]
                accepted = [(r, s) for r, s in chosen if s > threshold + margin]
                if accepted:
                    row, score = accepted[0]
                    current_ik = current_ik[:24] + [str(lot_ik[row])]
                    current_score = current_score[:24] + [score]
            elif policy == 'rank':
                for row, score in chosen:
                    if score <= current_score[-1] + margin:
                        continue
                    pos = int(np.sum(np.asarray(current_score) > score))
                    current_ik.insert(min(pos, 24), str(lot_ik[row]))
                    current_score.insert(min(pos, 24), score)
                    current_ik = current_ik[:25]
                    current_score = current_score[:25]
            elif policy.startswith('rankP') or policy == 'leader':
                max_pos = 0 if policy == 'leader' else int(policy[5:])
                for row, score in chosen:
                    if score <= current_score[-1] + margin:
                        continue
                    pos = int(np.sum(np.asarray(current_score) > score))
                    if pos > max_pos:
                        continue
                    current_ik.insert(min(pos, 24), str(lot_ik[row]))
                    current_score.insert(min(pos, 24), score)
                    current_ik = current_ik[:25]
                    current_score = current_score[:25]
            elif policy == 'top':
                for row, score in chosen:
                    if score > current_score[-1] + margin:
                        current_ik = [str(lot_ik[row])] + current_ik[:24]
                        current_score = [score] + current_score[:24]
            new_rank = next((i + 1 for i, j in enumerate(current_ik) if j == truth_ik), 999)
            if (ppm == 10.0 and method == 'median' and policy == 'rank' and k == 1 and margin == 5.0
                    and truth_ik not in pool_keys):
                details.append(dict(truth=truth_ik, old=old_rank, new=new_rank,
                                    chosen=[(str(lot_ik[r]), round(s, 2)) for r, s in chosen]))
            if new_rank < old_rank:
                rescued += 1
            elif new_rank > old_rank:
                lost += 1
            changed += current_ik != [str(meta_ik[j]) for j in base_order[qi]]
            rr.append(1.0 / new_rank if new_rank <= 25 else 0.0)
        return float(np.mean(rr)), rescued, lost, changed, details

    rows = []
    exact = os.environ.get('EXACT', '0') == '1'
    policies = ('tail', 'rank', 'rankP3', 'rankP5', 'rankP10', 'leader')
    for ppm in ((10.0,) if exact else (10.0, 20.0, 50.0)):
        for method in methods:
            for policy in policies:
                for k in ((1, 3) if exact else (1, 3, 6)):
                    for margin in (0.0, 2.0, 5.0, 10.0):
                        mrr, rescued, lost, changed, details = evaluate(ppm, method, policy, k, margin, not exact)
                        rows.append(dict(ppm=ppm, method=method, policy=policy, k=k, margin=margin, exact=exact,
                                         mrr=round(mrr, 6), delta=round(mrr - float(np.mean(base_rr)), 6),
                                         rescued=rescued, lost=lost, changed=changed))
                        if details:
                            for item in details:
                                print('DETAIL', item)
    rows.sort(key=lambda r: -r['mrr'])
    pd.DataFrame(rows).to_csv(ROOT / ('lotus_rescue_exact.csv' if exact else 'lotus_rescue_results.csv'), index=False)
    for row in rows[:30]:
        print(row)
    print('DONE')


if __name__ == '__main__':
    main()
