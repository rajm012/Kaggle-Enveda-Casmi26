"""Fail-closed LOTUS mass-window rescue for the final submission."""
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

WORK = Path('/kaggle/working')
SUB = WORK / 'submission.csv'
_INP = Path('/kaggle/input')


def _locate(name, prefer):
    # Kaggle mounts inputs as /kaggle/input/{datasets/<owner>,competitions}/<slug>/...; search instead of assuming.
    hits = [p for p in _INP.rglob(name) if p.is_file()]
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=lambda p: (prefer not in str(p), len(str(p))))[0]


PPM = 3.0
MARGIN = 2.0
GAP = 10.0
MAX_POS = 7
MAX_CAND = 30000
try:
    import psutil as _ps
    _T_START = float(globals().get('NB_T0') or _ps.Process().create_time())
except Exception:
    _T_START = time.time()
DEADLINE = _T_START + 8.55 * 3600   # hard stop well inside the 9 h limit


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


def run():
    TEST = _locate('test.parquet', 'mass-spectra')
    FS = _locate('fpnet_fold0.pt', 'fold-safe-fpnet').parent
    LOT = _locate('candidates_lotus.parquet', 'lotus-candidates')
    assert (FS / 'fp_bits.npy').is_file(), FS
    print('[LOTUS] inputs', TEST, FS, LOT, flush=True)
    code = Path('/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-v3-models/code')
    if not (code / 'casmi/fpnet.py').is_file():
        code = next(Path('/kaggle/input').rglob('casmi26-v3-models/code'))
    sys.path.insert(0, str(code))
    from casmi import chem, fpnet

    bits = np.load(FS / 'fp_bits.npy')
    bank = fpnet.ModelBank([str(FS / 'fpnet_fold0.pt')], 'cuda')
    lot = pd.read_parquet(LOT)
    order = np.argsort(lot.monoisotopic_mass.to_numpy(), kind='stable')
    lot = lot.iloc[order].reset_index(drop=True)
    lot_mass = lot.monoisotopic_mass.to_numpy(np.float64)
    lot_ik = lot.inchikey14.astype(str).to_numpy()
    query = pd.read_parquet(TEST, columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities',
                                           'precursor_mz', 'adduct', 'ionization_mode',
                                           'collision_energy_ev'])
    sub = pd.read_csv(SUB, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub else 'predicted_smiles'
    assert sub.molecule_id.is_unique and set(sub.molecule_id) <= set(query.molecule_id)
    fp_cache = {}

    def packed(smiles):
        if smiles not in fp_cache:
            fp = chem.raw_fingerprint(smiles)
            fp_cache[smiles] = None if fp is None else np.packbits(fp[bits])
        return fp_cache[smiles]

    audit = dict(molecules=len(sub), inserted=0, windows=0, candidates=0,
                 changed_leaders=0, skipped=0, errors=0)
    out = sub.copy()
    groups = {str(k): g for k, g in query.groupby('molecule_id', sort=False)}
    for i, (mid, raw) in enumerate(zip(sub.molecule_id, out[col])):
        if time.time() > DEADLINE:
            audit['timeout_at'] = i
            break
        sep = ';' if ';' in raw else ' '
        cands = [s for s in raw.split(sep) if s]
        if not cands:
            continue
        group = groups.get(str(mid))
        if group is None:
            audit['skipped'] += 1
            continue
        try:
            items, neutral = [], []
            for row in group.head(16).itertuples(index=False):
                mz, it = fpnet.prep_peaks(row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz))
                if len(mz) < 3:
                    continue
                ad = chem.adduct_index(str(row.adduct))
                ce = parse_ce(row.collision_energy_ev)
                items.append(dict(mz=mz, it=it, prec=float(row.precursor_mz), adduct_ix=ad,
                                  ce=0.0 if np.isnan(ce) else ce, ce_known=0.0 if np.isnan(ce) else 1.0,
                                  n_merged=1, mode=1.0 if str(row.ionization_mode).lower().startswith('pos') else -1.0))
                neutral.append(float(chem.neutral_mass([float(row.precursor_mz)], [str(row.adduct)])[0]))
            for pos, gg in group.groupby(group.ionization_mode.astype(str).str.lower().str.startswith('pos'), sort=False):
                if len(gg) < 2:
                    continue
                mz, it = merge_pairs(list(zip(gg.ms2_mzs, gg.ms2_normalized_intensities)))
                if len(mz) < 3:
                    continue
                ads = gg.adduct.astype(str).tolist()
                adstr = max(set(ads), key=ads.count)
                ces = [parse_ce(x) for x in gg.collision_energy_ev]
                ces = [x for x in ces if np.isfinite(x)]
                items.append(dict(mz=mz, it=it, prec=float(np.median(gg.precursor_mz)),
                                  adduct_ix=chem.adduct_index(adstr), ce=float(np.mean(ces)) if ces else 0.0,
                                  ce_known=1.0 if ces else 0.0, n_merged=min(len(gg), 8),
                                  mode=1.0 if bool(pos) else -1.0))
                neutral.append(float(chem.neutral_mass([float(np.median(gg.precursor_mz))], [adstr])[0]))
            neutral = np.asarray([x for x in neutral if np.isfinite(x)], np.float64)
            if not items or not len(neutral):
                audit['skipped'] += 1
                continue
            rows = set()
            for mass in neutral:
                lo = int(np.searchsorted(lot_mass, mass * (1 - PPM * 1e-6), 'left'))
                hi = int(np.searchsorted(lot_mass, mass * (1 + PPM * 1e-6), 'right'))
                rows.update(range(lo, hi))
            rows = np.asarray(sorted(rows), np.int64)
            if not len(rows) or len(rows) > MAX_CAND:
                audit['skipped'] += 1
                continue
            current_ik = {chem.raw_key(s) for s in cands}
            available = [r for r in rows if lot_ik[r] not in current_ik]
            if not available:
                continue
            available = np.asarray(available, np.int64)
            fps = [packed(str(lot.iloc[r].smiles)) for r in available]
            ok = np.asarray([x is not None for x in fps])
            if not ok.any():
                continue
            available = available[ok]
            fmat = np.stack([fps[i] for i in np.flatnonzero(ok)])
            z = bank.logits(items, bs=64).astype(np.float32)
            fgpu = fpnet.unpack_gpu(torch.from_numpy(fmat).to('cuda'), bank.nbits)
            cand_score = np.median((torch.from_numpy(z).to('cuda') @ fgpu.T).float().cpu().numpy(), 0)
            cur_fp = [packed(s) for s in cands]
            valid = [j for j, f in enumerate(cur_fp) if f is not None]
            if not valid:
                continue
            cgpu = fpnet.unpack_gpu(torch.from_numpy(np.stack([cur_fp[j] for j in valid])).to('cuda'), bank.nbits)
            cur_score = np.full(len(cands), -np.inf)
            cur_score[valid] = np.median((torch.from_numpy(z).to('cuda') @ cgpu.T).float().cpu().numpy(), 0)
            cand_order = np.argsort(-cand_score, kind='stable')
            best = int(cand_order[0])
            score = float(cand_score[best])
            second = float(cand_score[cand_order[1]]) if len(cand_order) > 1 else -np.inf
            if not np.isfinite(score) or score <= float(cur_score[-1]) + MARGIN:
                continue
            if score - second < GAP:
                continue
            pos = int(np.sum(cur_score > score))
            if pos > MAX_POS:
                continue
            new = list(cands)
            new.insert(pos, str(lot.iloc[int(available[best])].smiles))
            new = new[:25]
            out.at[i, col] = sep.join(new)
            audit['inserted'] += 1
            audit['changed_leaders'] += int(pos == 0)
        except Exception:
            audit['errors'] += 1
            traceback.print_exc(limit=1)
    if not audit['inserted']:
        print('[LOTUS] no insertions; submission unchanged', json.dumps(audit))
        return
    tmp = WORK / 'submission_lotus.tmp.csv'
    out.to_csv(tmp, index=False)
    check = pd.read_csv(tmp, dtype=str, keep_default_na=False)
    assert check.equals(out) and check.molecule_id.tolist() == sub.molecule_id.tolist()
    shutil.copy2(SUB, WORK / 'submission_before_lotus.csv')
    os.replace(tmp, SUB)
    (WORK / 'lotus_rescue_audit.json').write_text(json.dumps(audit, indent=2))
    print('[LOTUS]', json.dumps(audit))


try:
    if SUB.is_file() and time.time() < DEADLINE - 600:
        run()
    elif SUB.is_file():
        print('[LOTUS] skipped: time budget')
    else:
        print('[LOTUS] skipped: no submission.csv')
except Exception:
    traceback.print_exc()
    print('[LOTUS] FAIL-CLOSED: submission left unchanged')
