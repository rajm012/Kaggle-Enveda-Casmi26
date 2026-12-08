from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()

def log(*a):
    print(f'[{time.time()-t0:8.1f}s]', *a, flush=True)

# Official competition RDKit for candidate fingerprint layout.
wheel = sorted(glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True))
if wheel:
    target = next((w for w in wheel if f'cp{sys.version_info.major}{sys.version_info.minor}' in w), wheel[0])
    log('installing', target)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--force-reinstall', target],
                   check=True, stdout=subprocess.DEVNULL)
else:
    log('rdkit wheel not found, using image rdkit')

ASSET = Path(next(p for p in glob.glob('/kaggle/input/**/effective_query_spectra.parquet', recursive=True))).parent
sys.path.insert(0, str(ASSET))
import chem

def prep_peaks(mz, it, prec_mz, max_peaks=160, floor=1e-3):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = (mz <= prec_mz + 2.0) & (mz > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0 or it.max() <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    it = it / it.max()
    keep = it >= floor
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        sel = np.argsort(-it)[:max_peaks]
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    return mz[o].astype(np.float32), np.sqrt(it[o]).astype(np.float32)


D2DIR = Path(next(p for p in glob.glob('/kaggle/input/**/dreamsfp_d2.pt', recursive=True))).parent
spec = importlib.util.spec_from_file_location('dreams_model', D2DIR / 'dreams_model.py')
dm = importlib.util.module_from_spec(spec)
sys.modules['dreams_model'] = dm
spec.loader.exec_module(dm)
log('loaded modules', ASSET, D2DIR)

torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
assert device == 'cuda', 'GPU required'
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

model = dm.load_dreams_fp(str(D2DIR / 'dreamsfp_d2.pt'), device)
model.eval()
# Same precision recipe as the v16 engine on T4.
model.backbone.cfg.fourier_fp32 = True
model.backbone.cfg.attn_fp32 = True
for att in model.backbone.transformer_encoder.atts:
    att.fp32 = True
log('model ready', sum(p.numel() for p in model.parameters()) / 1e6, 'M params', 'n_peaks', model.n_peaks)

BITS = np.load(ASSET / 'fp_bits.npy', allow_pickle=False)
ans = pd.read_csv(ASSET / 'answers.csv', dtype=str)
truth = dict(zip(ans.molecule_id.astype(str), ans.inchikey14.astype(str)))
sub = pd.read_csv(ASSET / 'submission_pre_icegl2.csv', dtype=str, keep_default_na=False)
subcol = 'smiles' if 'smiles' in sub.columns else sub.columns[1]
base = {str(m): [s for s in x.split(';') if s][:25] for m, x in zip(sub.molecule_id, sub[subcol])}
eng = json.loads((ASSET / 'eng_lists.json').read_text())
allc = {}
for mid, L in base.items():
    extra = list(eng.get(mid, {}).get('smiles', []))
    allc[mid] = list(dict.fromkeys(L + [s for s in extra if s]))
log('base', len(base), 'candidate union', len(set(s for v in allc.values() for s in v)))

ik_cache = json.loads((ASSET / 'ik14_cache.json').read_text())

def parse_ce(v):
    try:
        if hasattr(v, '__len__') and not isinstance(v, (str, bytes)):
            xs = [float(x) for x in v if x is not None and not pd.isna(x)]
            return float(np.mean(xs)) if xs else np.nan
        if v is not None and not pd.isna(v):
            return float(v)
    except Exception:
        pass
    return np.nan

def merge_pairs(pairs, mz_tol=0.005, max_peaks=160):
    mzs, its = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        if len(mz) == 0 or it.max() <= 0:
            continue
        mzs.append(mz); its.append(it / it.max())
    if not mzs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz = np.concatenate(mzs); it = np.concatenate(its)
    o = np.argsort(mz); mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool); last = 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < mz_tol:
            if it[j] >= it[last]:
                keep[last] = False; last = j
            else:
                keep[j] = False
        else:
            last = j
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        top = np.argsort(-it)[:max_peaks]; top.sort()
        mz, it = mz[top], it[top]
    return mz.astype(np.float32), it.astype(np.float32)

q = pd.read_parquet(ASSET / 'effective_query_spectra.parquet')
q['molecule_id'] = q.molecule_id.astype(str)
by_mid = {m: g for m, g in q.groupby('molecule_id', sort=False)}

def item_from_row(r, n_merged=1):
    pm, pi = prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), max_peaks=160)
    if len(pm) < 3:
        return None
    ce = parse_ce(getattr(r, 'collision_energy_ev', np.nan))
    mode = 1.0 if str(getattr(r, 'ionization_mode', 'positive')).lower().startswith('pos') else -1.0
    return dict(mz=pm, it=pi, prec=float(r.precursor_mz), adduct_ix=chem.adduct_index(str(r.adduct)),
                ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                n_merged=min(int(n_merged), 8), mode=mode)

single_items, single_mid = [], []
for mid, g in by_mid.items():
    for r in g.itertuples(index=False):
        it = item_from_row(r)
        if it is not None:
            single_items.append(it); single_mid.append(mid)
log('single spectra items', len(single_items), 'molecules', len(set(single_mid)))

merged_items, merged_mid = [], []
for mid, g in by_mid.items():
    for mode, gg in g.groupby(g.ionization_mode.astype(str).str.lower().str.startswith('pos'), sort=False):
        pairs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in gg.itertuples(index=False)]
        mz, it = merge_pairs(pairs)
        if len(mz) < 3:
            continue
        ce = [parse_ce(x) for x in gg.collision_energy_ev]
        ce = [x for x in ce if np.isfinite(x)]
        ads = gg.adduct.astype(str).tolist()
        ad = max(set(ads), key=ads.count)
        merged_items.append(dict(mz=mz, it=it, prec=float(np.median(gg.precursor_mz)),
                                 adduct_ix=chem.adduct_index(ad), ce=float(np.mean(ce)) if ce else 0.0,
                                 ce_known=1.0 if ce else 0.0,
                                 n_merged=min(int(sum(max(1, len(x) if hasattr(x, '__len__') else 1)
                                                     for x in gg.collision_energy_orig)), 8),
                                 mode=1.0 if bool(mode) else -1.0))
log('merged items', len(merged_items), 'molecules', len(set(merged_mid) if merged_mid else []))

@torch.inference_mode()
def encode_items(items, bs=32):
    out = []
    for st in range(0, len(items), bs):
        args = dm.dreams_collate(items[st:st+bs], device, n_peaks=model.n_peaks)
        with torch.autocast('cuda', dtype=torch.float16):
            z, _ = model.forward_spec(*args)
        out.append(z.float().cpu().numpy())
        if st % (bs * 10) == 0:
            log('encoded', st + len(args[0]), '/', len(items))
    return np.concatenate(out, 0) if out else np.zeros((0, model.nbits), np.float32)

z_single = encode_items(single_items)
z_merged = encode_items(merged_items)
log('encoded logits', z_single.shape, z_merged.shape)

def mean_by_mid(z, mids):
    out = {}
    for m in set(mids):
        ix = np.array([i for i, x in enumerate(mids) if x == m], dtype=int)
        out[m] = z[ix].mean(0)
    return out

zs = mean_by_mid(z_single, single_mid)
zm = mean_by_mid(z_merged, merged_mid)

uniq = list(dict.fromkeys(s for v in allc.values() for s in v))
fp = {}
bad = []
for i, s in enumerate(uniq):
    f = chem.raw_fingerprint(s)
    if f is None:
        bad.append(s); continue
    fp[s] = f[BITS].astype(np.uint8)
log('candidate fingerprints', len(fp), 'bad', len(bad))

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

rows = []
for mid, L in allc.items():
    if mid not in zs:
        continue
    z = 0.5 * zs[mid] + (0.5 * zm[mid] if mid in zm else 0.0)
    pz = sigmoid(z)
    for rank, s in enumerate(L, 1):
        f = fp.get(s)
        if f is None:
            continue
        nz = int(f.sum())
        fz = float(f.astype(np.float32) @ z)
        cos = float((f.astype(np.float32) @ pz) / (math.sqrt(max(nz, 1)) * np.linalg.norm(pz) + 1e-9))
        rows.append(dict(molecule_id=mid, smiles=s, cand_rank=rank, d2_score=fz, d2_cos=cos))
feat = pd.DataFrame(rows)
feat.to_parquet(OUT / 'd2_replay_features.parquet', index=False)
log('d2 features', feat.shape)

def formula(s):
    m = chem.Chem.MolFromSmiles(s) if hasattr(chem, 'Chem') else None
    if m is None:
        try:
            from rdkit import Chem
            m = Chem.MolFromSmiles(s)
        except Exception:
            return ''
    if m is None:
        return ''
    try:
        from rdkit.Chem import rdMolDescriptors
        return rdMolDescriptors.CalcMolFormula(m)
    except Exception:
        return ''

# Build formula cache and per-molecule scores.
fmap = {s: formula(s) for s in uniq}
by_feat = {m: g.set_index('smiles') for m, g in feat.groupby('molecule_id', sort=False)}
def score_map(mid, col='d2_score'):
    g = by_feat.get(mid)
    return {} if g is None else g[col].astype(float).to_dict()

def zvals(vals):
    vals = np.asarray(vals, dtype=float)
    sd = vals.std()
    return (vals - vals.mean()) / sd if sd > 1e-9 else np.zeros_like(vals)

def mrr_for(order, mid):
    for i, s in enumerate(order[:25], 1):
        if ik_cache.get(s) == truth[mid]:
            return 1.0 / i
    return 0.0

def simulate_undocumented(L, seed):
    t = next((i for i, s in enumerate(L) if ik_cache.get(s) == truth[mid]), None)
    if t is None:
        return L
    f = fmap.get(L[t], '')
    group = [i for i, s in enumerate(L) if fmap.get(s, '') == f]
    if len(group) < 2:
        return L
    rng = np.random.default_rng(seed)
    target = int(rng.choice(group))
    out = list(L)
    out[t], out[target] = out[target], out[t]
    return out

def fuse(L, mid, signals, lams, keep1=True):
    start = 1 if keep1 and len(L) > 2 else 0
    idx_all = list(range(start, min(25, len(L))))
    groups = {}
    for i in idx_all:
        groups.setdefault(fmap.get(L[i], ''), []).append(i)
    order = list(range(len(L)))
    for idx in groups.values():
        if len(idx) < 2:
            continue
        cols = []
        for sig, lam in zip(signals, lams):
            if abs(lam) < 1e-12:
                continue
            sm = score_map(mid, sig)
            vals = np.array([sm.get(L[i], np.nan) for i in idx], float)
            good = np.isfinite(vals)
            if good.sum() < 2:
                continue
            fill = np.nanmean(vals[good])
            vals = np.where(good, vals, fill)
            cols.append((zvals(vals), lam))
        if not cols:
            continue
        basev = np.array([1.0 / (i + 1) for i in idx], float)
        fused = zvals(basev)
        for zz, lam in cols:
            fused = fused + lam * zz
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return [L[i] for i in order]

# Load the 0.520 dual-neural signals.
pub = pd.read_parquet(ASSET / 'neural_public.parquet')
our = pd.read_parquet(ASSET / 'neural_ours.parquet')
score_tables = {'d2_score': by_feat}
for name, df in [('public', pub), ('ours', our)]:
    table = {str(m): g.set_index('smiles') for m, g in df.groupby('molecule_id', sort=False)}
    for mid, g in table.items():
        renamed = g[['neural_score']].rename(columns={'neural_score': f'{name}_score'})
        if mid not in by_feat:
            by_feat[mid] = renamed
        else:
            by_feat[mid] = by_feat[mid].join(renamed, how='outer')

def get_score(mid, sig):
    g = by_feat.get(mid)
    if g is None:
        return {}
    col = {'public': 'public_score', 'ours': 'ours_score'}.get(sig, sig)
    if col not in g.columns:
        return {}
    return g[col].astype(float).to_dict()

# patch fuse to use score_tables columns correctly
def fuse2(L, mid, signals, lams, keep1=True):
    start = 1 if keep1 and len(L) > 2 else 0
    idx_all = list(range(start, min(25, len(L))))
    groups = {}
    for i in idx_all:
        groups.setdefault(fmap.get(L[i], ''), []).append(i)
    order = list(range(len(L)))
    for idx in groups.values():
        if len(idx) < 2:
            continue
        cols = []
        for sig, lam in zip(signals, lams):
            if abs(lam) < 1e-12:
                continue
            sm = get_score(mid, sig)
            vals = np.array([sm.get(L[i], np.nan) for i in idx], float)
            good = np.isfinite(vals)
            if good.sum() < 2:
                continue
            vals = np.where(good, vals, np.nanmean(vals[good]))
            cols.append((zvals(vals), lam))
        if not cols:
            continue
        fused = zvals(np.array([1.0 / (i + 1) for i in idx], float))
        for zz, lam in cols:
            fused = fused + lam * zz
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return [L[i] for i in order]

results = []
# baselines
base_rr = [mrr_for(base[m], m) for m in base]
results.append(dict(kind='base', **{'mrr': float(np.mean(base_rr)), 'r1': int(sum(r == 1 for r in base_rr))}))
for sig in ['d2_score', 'd2_cos']:
    rr = []
    for m in base:
        sm = get_score(m, sig)
        L = sorted(base[m], key=lambda s: -sm.get(s, -1e9))
        rr.append(mrr_for(L, m))
    results.append(dict(kind='standalone', signal=sig, mrr=float(np.mean(rr)), r1=int(sum(r == 1 for r in rr))))

# Fusion grid on famous and simulated-undocumented lists.
for label in ['famous', 'undocumented']:
    for lam in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
        for keep1 in [True, False]:
            rr = []
            moved = 0
            for m in base:
                L = base[m] if label == 'famous' else simulate_undocumented(base[m], 11)
                out = fuse2(L, m, ['d2_score'], [lam], keep1=keep1)
                rr.append(mrr_for(out, m)); moved += out[0] != L[0]
            results.append(dict(kind='fuse_d2', scenario=label, lam=lam, keep1=keep1,
                                mrr=float(np.mean(rr)), r1=int(sum(r == 1 for r in rr)), moved_r1=moved))

# Three-signal SDR-style rerank: consensus minus dispersion, ranks 2-25 only.
for label in ['famous', 'undocumented']:
    for wd in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
        for lam in [0.0, 0.05, 0.1, 0.2, 0.3]:
            rr = []
            for m in base:
                L = base[m] if label == 'famous' else simulate_undocumented(base[m], 11)
                sms = [get_score(m, 'public'), get_score(m, 'ours'), get_score(m, 'd2_score')]
                out = fuse2(L, m, ['public', 'ours', 'd2_score'], [0.25, 0.25, wd], keep1=True)
                rr.append(mrr_for(out, m))
            results.append(dict(kind='sdr3', scenario=label, wd=wd, lam=lam, mrr=float(np.mean(rr))))

res = pd.DataFrame(results)
res.to_csv(OUT / 'd2_replay_eval.csv', index=False)
log('eval head')
print(res.sort_values('mrr', ascending=False).head(30).to_string(index=False), flush=True)

# Outsider rescue diagnostics: candidates in eng lists outside the base top 25.
rescue = []
for m, L in base.items():
    extra = [s for s in allc[m] if s not in set(L)]
    sm = get_score(m, 'd2_score')
    extra = sorted(extra, key=lambda s: -sm.get(s, -1e9))
    in_truth = next((i for i, s in enumerate(L, 1) if ik_cache.get(s) == truth[m]), None)
    out_truth = next((i for i, s in enumerate(extra, 1) if ik_cache.get(s) == truth[m]), None)
    rescue.append(dict(molecule_id=m, in_rank=in_truth, outsider_rank=out_truth,
                       n_extra=len(extra), top_extra=extra[0] if extra else None,
                       top_extra_score=sm.get(extra[0], np.nan) if extra else np.nan,
                       top_extra_correct=(ik_cache.get(extra[0]) == truth[m]) if extra else False))
rd = pd.DataFrame(rescue)
rd.to_csv(OUT / 'd2_rescue.csv', index=False)
summary = dict(
    molecules=len(base), base_mrr=float(np.mean(base_rr)),
    base_misses=int(sum(x is None for x in rd.in_rank)),
    misses_with_outsider_truth=int(sum((rd.in_rank.isna()) & (rd.outsider_rank.notna()))),
    top_outsider_correct=int(rd.top_extra_correct.sum()),
    top_outsider_precision=float(rd.top_extra_correct.mean()),
)
# Tail replacement: add top-k outsiders at the end, preserving top 25.
for k in [1, 2, 3, 5]:
    rr = []
    for m in base:
        L = list(base[m])
        sm = get_score(m, 'd2_score')
        extra = sorted([s for s in allc[m] if s not in set(L)], key=lambda s: -sm.get(s, -1e9))[:k]
        out = (L + extra)[:25] if len(L) + len(extra) <= 25 else L[:25-k] + extra
        rr.append(mrr_for(out, m))
    summary[f'tail_replace_{k}_mrr'] = float(np.mean(rr))
(OUT / 'd2_summary.json').write_text(json.dumps(summary, indent=2))
log('SUMMARY', json.dumps(summary))
log('DONE')
