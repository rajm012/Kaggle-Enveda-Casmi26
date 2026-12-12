"""Append a fail-closed final D2 rerank cell to the public 0.530 notebook."""
import json, re, shutil
from pathlib import Path

SRC = Path('kaggle/repro/apex530_v1')
NB = SRC / 'casmi26-apex-530.ipynb'
CELL = r'''# ===== FINAL D2 SPECTRUM->FINGERPRINT RERANK (rank 1 protected by default) =====
# D2 predicts a 10,226-bit structural fingerprint from the query MS/MS; candidates are scored by fp . z.
# It is applied only to the candidate list the pipeline already produced.  No outside candidates are added.
import gc, glob, importlib.util, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

D2_ENABLED = True
D2_UNLOCK = __UNLOCK__
D2_WEIGHT = __WEIGHT__
D2_MIN_GOOD = 3
D2_BATCH = 32
_D2_T0 = time.time()
_D2_WORK = Path(globals().get('ROOT', '/kaggle/working'))
_D2_SUB = _D2_WORK / 'submission.csv'
_D2_BACKUP = _D2_WORK / 'submission_before_d2.csv'
_D2_TMP = _D2_WORK / 'submission_d2.tmp.csv'
_D2_AUDIT = _D2_WORK / 'd2_audit.json'


def _d2log(*a):
    print(f'[D2 {time.time()-_D2_T0:7.1f}s]', *a, flush=True)


def _d2_find(patterns, prefer=None):
    hits = []
    for pat in patterns:
        hits.extend(glob.glob(pat, recursive=True))
    hits = sorted(set(hits), key=lambda p: (prefer not in p.replace('\\', '/').lower() if prefer else False, len(p)))
    return Path(hits[0]) if hits else None


def _d2_prep(mz, it, prec, max_peaks=160, floor=1e-3):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    k = (mz <= prec + 2.0) & (mz > 0); mz, it = mz[k], it[k]
    if len(mz) == 0 or it.max() <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    it = it / it.max(); k = it >= floor; mz, it = mz[k], it[k]
    if len(mz) > max_peaks:
        s = np.argsort(-it)[:max_peaks]; mz, it = mz[s], it[s]
    o = np.argsort(mz)
    return mz[o].astype(np.float32), np.sqrt(it[o]).astype(np.float32)


def _d2_ce(v):
    try:
        if hasattr(v, '__len__') and not isinstance(v, (str, bytes)):
            xs = [float(x) for x in v if x is not None and not pd.isna(x)]
            return float(np.mean(xs)) if xs else np.nan
        if v is not None and not pd.isna(v):
            return float(v)
    except Exception:
        pass
    return np.nan


def _d2_merge(pairs, tol=0.005, max_peaks=160):
    ms, ins = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, float); it = np.asarray(it, float)
        if len(mz) == 0 or it.max() <= 0:
            continue
        ms.append(mz); ins.append(it / it.max())
    if not ms:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz = np.concatenate(ms); it = np.concatenate(ins)
    o = np.argsort(mz); mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool); last = 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < tol:
            if it[j] >= it[last]: keep[last] = False; last = j
            else: keep[j] = False
        else:
            last = j
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        s = np.argsort(-it)[:max_peaks]; s.sort(); mz, it = mz[s], it[s]
    return mz.astype(np.float32), it.astype(np.float32)


def _d2_item(row, chem_mod, n_merged=1):
    pm, pi = _d2_prep(row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz))
    if len(pm) < 3:
        return None
    ce = _d2_ce(getattr(row, 'collision_energy_ev', np.nan))
    mode = 1.0 if str(getattr(row, 'ionization_mode', 'positive')).lower().startswith('pos') else -1.0
    return dict(mz=pm, it=pi, prec=float(row.precursor_mz), adduct_ix=chem_mod.adduct_index(str(row.adduct)),
                ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                n_merged=min(int(n_merged), 8), mode=mode)


def _d2_z(v):
    v = np.asarray(v, float)
    v = np.where(np.isfinite(v), v, -1e9)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-9 else np.zeros_like(v)


def run_d2():
    if not D2_ENABLED:
        _d2log('disabled'); return
    if not _D2_SUB.is_file():
        _d2log('no submission.csv; skipped'); return
    ckpt = _d2_find(['/kaggle/input/**/dreamsfp_d2.pt'], 'dreamsfp')
    model_py = ckpt.parent / 'dreams_model.py' if ckpt else None
    asset_q = _d2_find(['/kaggle/input/**/effective_query_spectra.parquet'], 'replay')
    bits_path = asset_q.parent / 'fp_bits.npy' if asset_q else _d2_find(['/kaggle/input/**/fp_bits.npy'], 'fold-safe')
    chem_path = asset_q.parent / 'chem.py' if asset_q else None
    tests = [p for p in glob.glob('/kaggle/input/**/test.parquet', recursive=True)
             if 'sample_submission' not in p.lower()]
    tests = sorted(tests, key=lambda p: ('enveda' not in p.lower(), len(p)))
    if not (ckpt and model_py and model_py.is_file() and bits_path and bits_path.is_file()
            and chem_path and chem_path.is_file() and tests):
        _d2log('missing assets/input; skipped', ckpt, asset_q, bits_path, tests[:1]); return

    spec = importlib.util.spec_from_file_location('dreams_model', model_py)
    dm = importlib.util.module_from_spec(spec); sys.modules['dreams_model'] = dm
    spec.loader.exec_module(dm)
    cspec = importlib.util.spec_from_file_location('d2_replay_chem', chem_path)
    chem_mod = importlib.util.module_from_spec(cspec); sys.modules['d2_replay_chem'] = chem_mod
    cspec.loader.exec_module(chem_mod)
    BITS = np.load(bits_path)
    _d2log('assets', ckpt.parent, asset_q.parent, 'bits', len(BITS))

    q = pd.read_parquet(tests[0]); q['molecule_id'] = q.molecule_id.astype(str)
    by_mid = {m: g for m, g in q.groupby('molecule_id', sort=False)}
    single_items, single_mid, merged_items, merged_mid = [], [], [], []
    for mid, g in by_mid.items():
        for row in g.itertuples(index=False):
            item = _d2_item(row, chem_mod)
            if item is not None:
                single_items.append(item); single_mid.append(mid)
        for pos, gg in g.groupby(g.ionization_mode.astype(str).str.lower().str.startswith('pos'), sort=False):
            mz, it = _d2_merge([(r.ms2_mzs, r.ms2_normalized_intensities) for r in gg.itertuples(index=False)])
            if len(mz) < 3:
                continue
            ces = [x for x in (_d2_ce(v) for v in gg.collision_energy_ev) if np.isfinite(x)]
            ads = gg.adduct.astype(str).tolist(); ad = max(set(ads), key=ads.count)
            merged_items.append(dict(mz=mz, it=it, prec=float(np.median(gg.precursor_mz)),
                                     adduct_ix=chem_mod.adduct_index(ad), ce=float(np.mean(ces)) if ces else 0.0,
                                     ce_known=1.0 if ces else 0.0, n_merged=min(len(gg), 8),
                                     mode=1.0 if bool(pos) else -1.0))
            merged_mid.append(mid)
    _d2log('spectra', len(single_items), len(merged_items), 'molecules', len(by_mid))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        _d2log('GPU unavailable; skipped'); return
    gc.collect(); torch.cuda.empty_cache()
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = True
    model = dm.load_dreams_fp(str(ckpt), device).eval()
    model.backbone.cfg.fourier_fp32 = True; model.backbone.cfg.attn_fp32 = True
    for att in model.backbone.transformer_encoder.atts:
        att.fp32 = True

    @torch.inference_mode()
    def encode(items):
        out = []
        for st in range(0, len(items), D2_BATCH):
            args = dm.dreams_collate(items[st:st + D2_BATCH], device, n_peaks=model.n_peaks)
            with torch.autocast('cuda', dtype=torch.float16):
                z, _ = model.forward_spec(*args)
            out.append(z.float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, model.nbits), np.float32)

    zs = encode(single_items); zm = encode(merged_items)
    def mean_z(z, ids):
        out = {}
        for mid in set(ids):
            ix = np.array([i for i, x in enumerate(ids) if x == mid], int)
            out[mid] = z[ix].mean(0)
        return out
    a, b = mean_z(zs, single_mid), mean_z(zm, merged_mid)
    Z = {mid: 0.5 * a[mid] + (0.5 * b[mid] if mid in b else 0.0) for mid in a}
    _d2log('encoded', zs.shape, zm.shape)

    sub = pd.read_csv(_D2_SUB, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub.columns else sub.columns[1]
    rows, changed, rank1_changed, covered = [], 0, 0, 0
    for mid, raw in zip(sub.molecule_id, sub[col]):
        sep = ';' if ';' in raw else ' '
        L = [s for s in raw.split(sep) if s][:25]
        z = Z.get(str(mid))
        if len(L) < 3 or z is None:
            rows.append(raw); continue
        vals = []
        for smi in L:
            f = chem_mod.raw_fingerprint(smi)
            vals.append(float(f[BITS].astype(np.float32) @ z) if f is not None else np.nan)
        vals = np.asarray(vals, float); good = np.isfinite(vals)
        if good.sum() < D2_MIN_GOOD:
            rows.append(raw); continue
        vals = np.where(good, vals, np.nanmean(vals[good]))
        base = -np.log(np.arange(1, len(L) + 1))
        fused = _d2_z(base) + D2_WEIGHT * _d2_z(vals)
        if D2_UNLOCK:
            order = np.argsort(-fused, kind='stable')
        else:
            order = np.r_[0, (np.arange(1, len(L))[np.argsort(-fused[1:], kind='stable')])]
        L2 = [L[i] for i in order]
        covered += 1
        changed += int(L2 != L)
        rank1_changed += int(L2[0] != L[0])
        rows.append(sep.join(L2))
    _d2log('covered', covered, 'changed', changed, 'rank1_changed', rank1_changed)
    audit = dict(enabled=True, unlock=bool(D2_UNLOCK), weight=float(D2_WEIGHT), covered=int(covered),
                 changed=int(changed), rank1_changed=int(rank1_changed), molecules=int(len(sub)))
    if not D2_UNLOCK:
        assert rank1_changed == 0
    if changed:
        shutil.copy2(_D2_SUB, _D2_BACKUP)
        out = sub.copy(); out[col] = rows
        out.to_csv(_D2_TMP, index=False)
        chk = pd.read_csv(_D2_TMP, dtype=str, keep_default_na=False)
        assert chk.columns.tolist() == sub.columns.tolist()
        assert chk.molecule_id.tolist() == sub.molecule_id.tolist()
        assert len(chk[col]) == len(sub)
        os.replace(_D2_TMP, _D2_SUB)
    _D2_AUDIT.write_text(json.dumps(audit, indent=2))
    _d2log('done', json.dumps(audit))

try:
    run_d2()
except Exception as e:
    for p in (_D2_TMP,):
        if p.is_file():
            p.unlink()
    print('[D2] non-fatal error; original submission preserved:', repr(e), flush=True)
'''

def build(name, unlock, weight):
    out = Path('kaggle') / name
    out.mkdir(parents=True, exist_ok=True)
    nb = json.load(open(NB))
    cell_src = CELL.replace('__UNLOCK__', 'True' if unlock else 'False').replace('__WEIGHT__', str(weight))
    nb['cells'].append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': cell_src})
    code_file = f'{name}.ipynb'
    json.dump(nb, open(out / code_file, 'w'))
    meta = json.load(open(SRC / 'kernel-metadata.json'))
    slug = {'d2_lock': 'casmi26-d2-lock', 'd2_bold': 'casmi26-d2-bold'}[name]
    meta['id'] = f'oppenheimer6th/{slug}-v1'
    meta['title'] = f'{slug}-v1'
    meta['code_file'] = code_file
    meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] + [
        'ahmedberatozer/casmi26-dreamsfp-d2',
        'oppenheimer6th/casmi26-replay-d2-assets']))
    json.dump(meta, open(out / 'kernel-metadata.json', 'w'), indent=1)
    print(out, 'unlock', unlock, 'weight', weight, 'cells', len(nb['cells']))

build('d2_lock', False, 1.5)
build('d2_bold', True, 3.0)
