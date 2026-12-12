"""Score LOTUS windows for the local replay and export rescue candidates."""
from __future__ import annotations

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
PPM = 10.0
t0 = time.time()


def log(*args):
    print(f'[{time.time()-t0:7.1f}s]', *args, flush=True)


def parse_ce(value):
    try:
        if hasattr(value, '__len__') and not isinstance(value, (str, bytes)):
            vals = [float(x) for x in value if x is not None and not pd.isna(x)]
            return float(np.mean(vals)) if vals else np.nan
        if value is not None and not pd.isna(value):
            return float(value)
    except (TypeError, ValueError):
        pass
    return np.nan


def merge_pairs(pairs, tol=0.005, max_peaks=160):
    mzs, its = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, np.float64)
        it = np.asarray(it, np.float64)
        if not len(mz) or it.max() <= 0:
            continue
        mzs.append(mz)
        its.append(it / it.max())
    if not mzs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz = np.concatenate(mzs)
    it = np.concatenate(its)
    order = np.argsort(mz)
    mz, it = mz[order], it[order]
    keep = np.ones(len(mz), bool)
    last = 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < tol:
            if it[j] >= it[last]:
                keep[last] = False
                last = j
            else:
                keep[j] = False
        else:
            last = j
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        top = np.argsort(-it)[:max_peaks]
        top.sort()
        mz, it = mz[top], it[top]
    return mz.astype(np.float32), it.astype(np.float32)


def main():
    q = pd.read_parquet(ROOT / 'replay_effective.parquet')
    lot = pd.read_parquet(ROOT / 'lotus_cand.parquet')
    lot_fp = np.load(ROOT / 'lotus_fp_packed.npy', mmap_mode='r')
    mols = sorted(q.molecule_id.astype(str).unique())
    midx = {m: i for i, m in enumerate(mols)}

    mz_list, it_list, pre, adix, cev, cekn, nmrg, modes, mol_idx, kind = ([] for _ in range(10))
    for mid, group in q.groupby('molecule_id', sort=False):
        for row in group.itertuples(index=False):
            mz, it = fpnet.prep_peaks(row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz))
            if len(mz) < 3:
                continue
            ce = parse_ce(row.collision_energy_ev)
            mz_list.append(mz)
            it_list.append(it)
            pre.append(float(row.precursor_mz))
            adix.append(chem.adduct_index(str(row.adduct)))
            cev.append(0.0 if np.isnan(ce) else float(ce))
            cekn.append(0.0 if np.isnan(ce) else 1.0)
            nmrg.append(1)
            modes.append(1.0 if str(row.ionization_mode).lower().startswith('pos') else -1.0)
            mol_idx.append(midx[str(mid)])
            kind.append(0)
        for pos, gg in group.groupby(group.ionization_mode.astype(str).str.lower().str.startswith('pos'), sort=False):
            if len(gg) < 2:
                continue
            mz, it = merge_pairs(list(zip(gg.ms2_mzs, gg.ms2_normalized_intensities)))
            if len(mz) < 3:
                continue
            ces = [parse_ce(x) for x in gg.collision_energy_ev]
            ces = [x for x in ces if np.isfinite(x)]
            ads = gg.adduct.astype(str).tolist()
            mz_list.append(mz)
            it_list.append(it)
            pre.append(float(np.median(gg.precursor_mz)))
            adix.append(chem.adduct_index(max(set(ads), key=ads.count)))
            cev.append(float(np.mean(ces)) if ces else 0.0)
            cekn.append(1.0 if ces else 0.0)
            nmrg.append(min(len(gg), 8))
            modes.append(1.0 if bool(pos) else -1.0)
            mol_idx.append(midx[str(mid)])
            kind.append(1)

    items = []
    for i in range(len(pre)):
        mz = it = None
        items.append(dict(mz=mz_list[i], it=it_list[i], prec=pre[i], adduct_ix=adix[i],
                          ce=cev[i], ce_known=cekn[i], n_merged=nmrg[i], mode=modes[i]))
    log('items', len(items), 'molecules', len(mols))
    bank = fpnet.ModelBank([ROOT / 'fpnet_fold0.pt'], 'cuda')
    logits = bank.logits(items, bs=64).astype(np.float32)
    log('logits', logits.shape)

    mi = np.asarray(mol_idx, np.int64)
    neutral = chem.neutral_mass(np.asarray(pre, np.float64),
                                np.asarray(chem.ADDUCT_LIST, dtype=object)[np.asarray(adix, np.int64)])
    lot_mass = lot.monoisotopic_mass.to_numpy(np.float64)
    rows_out = []
    for qi, mid in enumerate(mols):
        si = np.flatnonzero(mi == qi)
        rows: set[int] = set()
        for m in neutral[si]:
            if not np.isfinite(m):
                continue
            lo = int(np.searchsorted(lot_mass, m * (1 - PPM * 1e-6), 'left'))
            hi = int(np.searchsorted(lot_mass, m * (1 + PPM * 1e-6), 'right'))
            rows.update(range(lo, hi))
        rows = np.asarray(sorted(rows), np.int64)
        if not len(rows):
            continue
        fp = fpnet.unpack_gpu(torch.from_numpy(np.asarray(lot_fp[rows])).to('cuda'), NB)
        x = (torch.from_numpy(logits[si]).to('cuda') @ fp.T).float().cpu().numpy()
        scores = dict(mean=x.mean(0), max=x.max(0), median=np.median(x, 0),
                      top2=np.sort(x, 0)[-2:].mean(0) if len(si) > 1 else x[0])
        merged = [i for i in si if kind[i] == 1] or list(si)
        scores['merged'] = x[[list(si).index(i) for i in merged]].mean(0)
        best = np.argsort(-scores['median'], kind='stable')[:10]
        for local in best:
            row = rows[local]
            out = dict(molecule_id=mid, lotus_row=int(row), smiles=str(lot.iloc[row].smiles),
                       inchikey14=str(lot.iloc[row].inchikey14), formula=str(lot.iloc[row].formula),
                       mass=float(lot.iloc[row].monoisotopic_mass), n_window=len(rows))
            out.update({f'score_{name}': float(scores[name][local]) for name in scores})
            rows_out.append(out)
        if (qi + 1) % 25 == 0:
            log('scored', qi + 1, '/', len(mols))
    pd.DataFrame(rows_out).to_parquet(ROOT / 'lotus_replay_top.parquet', index=False)
    log('DONE rows', len(rows_out))


if __name__ == '__main__':
    main()
