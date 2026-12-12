from __future__ import annotations

import glob
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()

def log(*a):
    print(f'[{time.time()-t0:8.1f}s]', *a, flush=True)

wheel = sorted(glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True))
if wheel:
    target = next((w for w in wheel if f'cp{sys.version_info.major}{sys.version_info.minor}' in w), wheel[0])
    log('installing', target)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--force-reinstall', target],
                   check=True, stdout=subprocess.DEVNULL)

ASSET = Path(next(p for p in glob.glob('/kaggle/input/**/effective_query_spectra.parquet', recursive=True))).parent
sys.path.insert(0, str(ASSET))
import chem
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

PCROOT = Path(next(p for p in glob.glob('/kaggle/input/**/pubchem_tier__pc_mass.npy', recursive=True))).parent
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
log('loaded', ASSET, PCROOT, D2DIR)

import torch
torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
assert device == 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True

model = dm.load_dreams_fp(str(D2DIR / 'dreamsfp_d2.pt'), device).eval()
model.backbone.cfg.fourier_fp32 = True
model.backbone.cfg.attn_fp32 = True
for att in model.backbone.transformer_encoder.atts:
    att.fp32 = True
log('model ready', sum(p.numel() for p in model.parameters()) / 1e6, 'M')

BITS = np.load(ASSET / 'fp_bits.npy', allow_pickle=False)
mass = np.load(PCROOT / 'pubchem_tier__pc_mass.npy', mmap_mode='r')
off = np.load(PCROOT / 'pubchem_tier__pc_off.npy', mmap_mode='r')
blob = np.load(PCROOT / 'pubchem_tier__pc_smiles.npy', mmap_mode='r')
log('pubchem arrays', mass.shape, off.shape, blob.shape)

ans = pd.read_csv(ASSET / 'answers.csv', dtype=str)
truth = dict(zip(ans.molecule_id.astype(str), ans.inchikey14.astype(str)))
canon_truth = {}
for m, s in zip(ans.molecule_id.astype(str), ans.normalized_smiles.astype(str)):
    mol = Chem.MolFromSmiles(s)
    canon_truth[m] = Chem.MolToSmiles(mol) if mol is not None else ''
sub = pd.read_csv(ASSET / 'submission_pre_icegl2.csv', dtype=str, keep_default_na=False)
subcol = 'smiles' if 'smiles' in sub.columns else sub.columns[1]
base = {str(m): [s for s in x.split(';') if s][:25] for m, x in zip(sub.molecule_id, sub[subcol])}
ik_cache = json.loads((ASSET / 'ik14_cache.json').read_text())
q = pd.read_parquet(ASSET / 'effective_query_spectra.parquet')
q['molecule_id'] = q.molecule_id.astype(str)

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

def item_from_row(r, nm=1):
    pm, pi = prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), max_peaks=160)
    if len(pm) < 3:
        return None
    ce = parse_ce(getattr(r, 'collision_energy_ev', np.nan))
    mode = 1.0 if str(getattr(r, 'ionization_mode', 'positive')).lower().startswith('pos') else -1.0
    return dict(mz=pm, it=pi, prec=float(r.precursor_mz), adduct_ix=chem.adduct_index(str(r.adduct)),
                ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                n_merged=min(int(nm), 8), mode=mode)

single_items, single_mid = [], []
for mid, g in q.groupby('molecule_id', sort=False):
    for r in g.itertuples(index=False):
        it = item_from_row(r)
        if it is not None:
            single_items.append(it); single_mid.append(mid)
merged_items, merged_mid = [], []
for mid, g in q.groupby('molecule_id', sort=False):
    for pos, gg in g.groupby(g.ionization_mode.astype(str).str.lower().str.startswith('pos'), sort=False):
        mz, it = merge_pairs([(r.ms2_mzs, r.ms2_normalized_intensities) for r in gg.itertuples(index=False)])
        if len(mz) < 3:
            continue
        ces = [parse_ce(x) for x in gg.collision_energy_ev]; ces = [x for x in ces if np.isfinite(x)]
        ads = gg.adduct.astype(str).tolist(); ad = max(set(ads), key=ads.count)
        merged_items.append(dict(mz=mz, it=it, prec=float(np.median(gg.precursor_mz)), adduct_ix=chem.adduct_index(ad),
                                 ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                                 n_merged=min(int(sum(max(1, len(x) if hasattr(x, '__len__') else 1)
                                                     for x in gg.collision_energy_orig)), 8),
                                 mode=1.0 if bool(pos) else -1.0))
log('items', len(single_items), len(merged_items))

@torch.inference_mode()
def encode(items, bs=32):
    out = []
    for st in range(0, len(items), bs):
        args = dm.dreams_collate(items[st:st+bs], device, n_peaks=model.n_peaks)
        with torch.autocast('cuda', dtype=torch.float16):
            z, _ = model.forward_spec(*args)
        out.append(z.float().cpu().numpy())
        if st % (bs * 10) == 0:
            log('encoded', st + len(out[-1]), '/', len(items))
    return np.concatenate(out, 0) if out else np.zeros((0, model.nbits), np.float32)

zS, zM = encode(single_items), encode(merged_items)
def mean_by(z, mids):
    out = {}
    for m in set(mids):
        ix = [i for i, x in enumerate(mids) if x == m]
        out[m] = z[ix].mean(0)
    return out
zs, zm = mean_by(zS, single_mid), mean_by(zM, merged_mid)
log('logits', zS.shape, zM.shape)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def zstd(v):
    v = np.asarray(v, float); sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-9 else np.zeros_like(v)

def formula(s):
    mol = Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ''

def canonical(s):
    mol = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(mol) if mol is not None else ''

def key14(mol):
    try:
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return ''

def norm_mass(mid):
    g = q[q.molecule_id == mid]
    return float(np.nanmedian(g.nm.astype(float)))

def retrieve_window(mid, ppm=15.0):
    nm = norm_mass(mid)
    tol = nm * ppm * 1e-6
    lo = int(np.searchsorted(mass, nm - tol, 'left'))
    hi = int(np.searchsorted(mass, nm + tol, 'right'))
    out = []
    seen = set()
    for i in range(lo, hi):
        s = bytes(blob[int(off[i]):int(off[i+1])]).decode('utf-8', 'ignore')
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return nm, out

def score_candidates(z, smiles):
    keys = np.zeros(len(smiles), np.int64)
    scores = np.zeros(len(smiles), np.float32)
    cos = np.zeros(len(smiles), np.float32)
    pz = sigmoid(z)
    for i, s in enumerate(smiles):
        f = chem.raw_fingerprint(s)
        if f is None:
            continue
        b = f[BITS]
        scores[i] = float(b.astype(np.float32) @ z)
        keys[i] = int(b.sum())
        cos[i] = float((b.astype(np.float32) @ pz) / (math.sqrt(max(keys[i], 1)) * np.linalg.norm(pz) + 1e-9))
    return scores, cos, keys

# Score all molecules' PubChem windows. Keep top candidates and truth rank diagnostics.
retrieval = {}
diag_rows = []
for j, mid in enumerate(base):
    if mid not in zs:
        continue
    z = 0.5 * zs[mid] + (0.5 * zm[mid] if mid in zm else 0)
    nm, smiles = retrieve_window(mid, 15.0)
    if not smiles:
        diag_rows.append(dict(molecule_id=mid, nm=nm, window=0, retrieval_rank=None, found=False))
        continue
    scores, cos, nbits = score_candidates(z, smiles)
    order = np.argsort(-scores, kind='stable')
    top = []
    seen_keys = set(); seen_canon = set(); truth_rank = None
    tk = truth[mid]; tc = canon_truth[mid]
    for pos in order:
        s = smiles[int(pos)]
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        k = key14(mol); cs = Chem.MolToSmiles(mol)
        if k and k in seen_keys:
            continue
        if cs and cs in seen_canon:
            continue
        if k:
            seen_keys.add(k)
        if cs:
            seen_canon.add(cs)
        if truth_rank is None and ((k == tk) or (cs == tc)):
            truth_rank = len(top) + 1
        if len(top) < 80:
            top.append(dict(smiles=s, score=float(scores[int(pos)]), cos=float(cos[int(pos)]), key=k, canon=cs))
        if len(top) >= 80 and truth_rank is not None:
            break
    retrieval[mid] = top
    diag_rows.append(dict(molecule_id=mid, nm=nm, window=len(smiles), retrieval_rank=truth_rank,
                          found=truth_rank is not None))
    if (j + 1) % 10 == 0:
        log('retrieval', j + 1, '/', len(base), 'window', len(smiles), 'truth_rank', truth_rank)

pd.DataFrame(diag_rows).to_csv(OUT / 'retrieval_diag.csv', index=False)
json.dump({k: v[:80] for k, v in retrieval.items()}, open(OUT / 'retrieval_top80.json', 'w'))
log('retrieval complete')

def is_truth(mid, s):
    if ik_cache.get(s) == truth[mid]:
        return True
    return canonical(s) == canon_truth[mid]

def mrr_of(L, mid):
    for i, s in enumerate(L[:25], 1):
        if is_truth(mid, s):
            return 1.0 / i
    return 0.0

def fm(mid, s):
    return formula(s)

def simulate_undocumented(mid, L, seed):
    t = next((i for i, s in enumerate(L) if is_truth(mid, s)), None)
    if t is None:
        return L
    f = fm(mid, L[t]); grp = [i for i, s in enumerate(L) if fm(mid, s) == f]
    if len(grp) < 2:
        return L
    rng = np.random.default_rng(seed); target = int(rng.choice(grp))
    out = list(L); out[t], out[target] = out[target], out[t]
    return out

def fuse_union(mid, L, extra, beta, keep1=True, max_rank=25):
    # Candidate list: base L first then retrieval extras not already present.
    cand = list(dict.fromkeys(L + [x['smiles'] for x in extra]))
    if len(cand) < 2:
        return L
    start = 1 if keep1 and len(L) > 2 else 0
    base_rank = {s: i + 1 for i, s in enumerate(L)}
    d2 = {s: 0.0 for s in cand}
    for x in extra:
        d2[x['smiles']] = x['score']
    # Include D2 scores for base candidates when available.
    for x in retrieval.get(mid, []):
        if x['smiles'] in d2:
            d2[x['smiles']] = x['score']
    groups = {}
    for i in range(start, min(max_rank, len(cand))):
        groups.setdefault(fm(mid, cand[i]), []).append(i)
    order = list(range(len(cand)))
    for idx in groups.values():
        if len(idx) < 2:
            continue
        basev = np.array([1.0 / base_rank.get(cand[i], 30.0) for i in idx], float)
        dv = np.array([d2.get(cand[i], -1e9) for i in idx], float)
        # D2 is normalized within the union, including extras.
        fused = zstd(basev) + beta * zstd(dv)
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return [cand[i] for i in order[:25]]

# Metrics.
rows = []
base_rr = [mrr_of(base[m], m) for m in base]
rows.append(dict(kind='base', mrr=float(np.mean(base_rr))))
diag = pd.DataFrame(diag_rows)
rows.append(dict(kind='retrieval', mrr=float(np.mean([1.0/r if pd.notna(r) and r <= 25 else 0.0 for r in diag.retrieval_rank])),
                 found=int(diag.found.sum()), window_median=float(diag.window.median())))

for scenario in ['famous', 'undocumented', 'missing']:
    for beta in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]:
        rr = []
        for m in base:
            L = base[m]
            if scenario == 'undocumented':
                L = simulate_undocumented(m, L, 11)
            if scenario == 'missing':
                # Remove the truth from the base list, as if the pipeline missed it.
                L = [s for s in L if not is_truth(m, s)]
            extra = [x for x in retrieval.get(m, []) if not any(x['canon'] == canonical(s) for s in L)][:40]
            out = fuse_union(m, L, extra, beta, keep1=True)
            rr.append(mrr_of(out, m))
        rows.append(dict(kind='union_fuse', scenario=scenario, beta=beta, mrr=float(np.mean(rr))))

# Tail replacement with top-k retrieval extras; keep existing list otherwise.
for k in [1, 2, 3, 5, 10]:
    rr = []
    for m in base:
        L = list(base[m])
        extras = []
        for x in retrieval.get(m, []):
            if any(x['canon'] == canonical(s) for s in L):
                continue
            extras.append(x['smiles'])
            if len(extras) >= k:
                break
        out = L[:max(0, 25 - len(extras))] + extras
        rr.append(mrr_of(out, m))
    rows.append(dict(kind='tail_retrieval', k=k, mrr=float(np.mean(rr))))

res = pd.DataFrame(rows)
res.to_csv(OUT / 'retrieval_eval.csv', index=False)
print(res.sort_values('mrr', ascending=False).head(40).to_string(index=False), flush=True)
summary = dict(rows=len(diag), found=int(diag.found.sum()), found_frac=float(diag.found.mean()),
               retrieval_rank_median=float(diag.retrieval_rank.dropna().median()) if diag.retrieval_rank.notna().any() else None,
               retrieval_mrr=float(np.mean([1.0/r if pd.notna(r) and r <= 25 else 0.0 for r in diag.retrieval_rank])))
json.dump(summary, open(OUT / 'retrieval_summary.json', 'w'), indent=2)
log('SUMMARY', json.dumps(summary))
log('DONE')
