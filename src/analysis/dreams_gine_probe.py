"""Score replay candidates with the public DreaMS-GINE fold-0 dual encoder.

The public pipeline currently has ICEBERG/GLACIER and FPNet signals.  This probe adds a
spectrum-tower cosine from the public DreaMS-GINE fold-0 checkpoint and reports
its standalone and fused ranks on the replay candidate lists.  It is deliberately
label-free at scoring time: labels are only joined after the candidate scores are written.

Run with the remote Python env:
    python src/analysis/dreams_gine_probe.py \
        --model-dir /home/gpu2/casmi26b/dreams_gine_fold0/dreams_gine_scorer \
        --out data/replay/work_0517/dreams_gine_features.parquet
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

W = Path("data/replay/work_0517")
ELECTRON_MASS = 0.000548579909
ADDUCTS_V2 = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+", "[M+K]+",
    "[M+Cl]-", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+", "[M]-", "[2M+H]+",
    "[2M-H]-", "[M+CH3OH+H]+", "[M+FA-H]-", "[M+Ac-H]-", "unknown",
]
ADID_V2 = {a: i for i, a in enumerate(ADDUCTS_V2[:-1])}


def parse_ce(ce) -> float:
    try:
        if hasattr(ce, "__len__") and not isinstance(ce, (str, bytes)):
            vals = [float(v) for v in ce if v is not None and not pd.isna(v)]
            return float(np.mean(vals)) if vals else 0.0
        if ce is not None and not pd.isna(ce):
            v = float(ce)
            return v if math.isfinite(v) else 0.0
    except Exception:
        pass
    return 0.0


def encode_peaks(mzs, its, precursor_mz, n_peaks=60, prec_intens=1.1, mz_shift=0.0):
    mz = np.asarray(mzs, dtype=np.float32).reshape(-1)
    it = np.asarray(its, dtype=np.float32).reshape(-1)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 3:
        return None
    if len(mz) > n_peaks:
        ix = np.argpartition(-it, n_peaks)[:n_peaks]
        ix = ix[np.argsort(mz[ix])]
        mz, it = mz[ix], it[ix]
    else:
        ix = np.argsort(mz)
        mz, it = mz[ix], it[ix]
    pmz = max(float(precursor_mz) + float(mz_shift), 1.0)
    mz = np.clip(mz + float(mz_shift), 1e-3, 2000.0)
    it_n = np.clip(it / max(float(it.max()), 1e-12), 0.0, 1.0)
    out = np.zeros((n_peaks + 1, 2), dtype=np.float32)
    out[0] = [min(pmz, 2000.0), float(prec_intens)]
    k = len(mz)
    out[1:1 + k, 0] = mz
    out[1:1 + k, 1] = it_n
    return out


def make_fp(smiles: str):
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return None
    g_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    g_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    g_rk = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=1024)
    fp = np.zeros(4263, dtype=np.uint8)
    fp[:2048] = np.clip(g_m2.GetCountFingerprintAsNumPy(m), 0, 255).astype(np.uint8)
    fp[2048:3072] = np.clip(g_m3.GetCountFingerprintAsNumPy(m), 0, 255).astype(np.uint8)
    fp[3072:4096] = g_rk.GetFingerprintAsNumPy(m).astype(np.uint8)
    mc = np.frombuffer(MACCSkeys.GenMACCSKeys(m).ToBitString().encode("ascii"), dtype=np.uint8) - 48
    fp[4096:4263] = mc[:167]
    return fp


def load_lists():
    sub = pd.read_csv(W / "submission_pre_icegl2.csv", dtype=str, keep_default_na=False)
    sub_l = dict(zip(sub.molecule_id.astype(str), sub.iloc[:, 1].astype(str)))
    eng = json.load(open(W / "eng_lists.json"))
    out = {}
    for mid in sub.molecule_id.astype(str):
        raw = list(eng.get(mid, {}).get("smiles", [])) + [t for t in sub_l[mid].split(";") if t]
        keep = []
        seen = set()
        for s in raw:
            if s and s not in seen:
                keep.append(s)
                seen.add(s)
        out[mid] = keep
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=str(W / "dreams_gine_features.parquet"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--mz-shift", choices=("auto", "none", "electron"), default="auto")
    ap.add_argument("--max-cands", type=int, default=80)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    sys.path.insert(0, str(model_dir))
    import dreams_gine_model as dgm
    import gine_encoder as ge

    cfg = json.loads((model_dir / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = dgm.DreaMSGINEDualEncoder(cfg).to(device)
    ck = torch.load(model_dir / "final_model.pt", map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    net.eval()

    cands_by_mid = load_lists()
    smiles = []
    for v in cands_by_mid.values():
        smiles.extend(v[:args.max_cands])
    uniq_smiles = list(dict.fromkeys(smiles))
    print(f"candidates: molecules={len(cands_by_mid)} unique_smiles={len(uniq_smiles)}", flush=True)

    fp = np.zeros((len(uniq_smiles), 4263), dtype=np.uint8)
    graphs = [None] * len(uniq_smiles)
    valid = np.zeros(len(uniq_smiles), dtype=bool)
    t0 = time.time()
    for i, s in enumerate(uniq_smiles):
        f = make_fp(s)
        g = ge.smiles_to_graph_arrays(s)
        if f is not None and g is not None:
            fp[i] = f
            graphs[i] = g
            valid[i] = True
    print(f"featurized {valid.sum()}/{len(uniq_smiles)} in {time.time()-t0:.1f}s", flush=True)

    z_mol = np.zeros((len(uniq_smiles), int(cfg["embedding"])), dtype=np.float32)
    z_fp = np.zeros_like(z_mol)
    z_g = np.zeros_like(z_mol)
    idx = np.flatnonzero(valid)
    with torch.inference_mode():
        for st in range(0, len(idx), args.batch_size):
            ch = idx[st:st + args.batch_size]
            ft = torch.as_tensor(fp[ch], device=device, dtype=torch.float32)
            gb = ge.pack_graph_batch([graphs[i] for i in ch], device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                zm, zf, zg = net.encode_molecules_parts(ft, graph_batch=gb)
            z_mol[ch] = zm.float().cpu().numpy()
            z_fp[ch] = zf.float().cpu().numpy()
            z_g[ch] = zg.float().cpu().numpy()
            if st % (args.batch_size * 10) == 0:
                print(f"molecules {st + len(ch)}/{len(idx)}", flush=True)

    q = pd.read_parquet(W / "effective_query_spectra.parquet")
    n_pk = int(cfg.get("n_peaks", 60))
    p_int = float(cfg.get("prec_intens", 1.1))
    xs, ms, ads, q_mid = [], [], [], []
    for r in q.itertuples(index=False):
        is_pos = str(r.ionization_mode).lower().startswith("pos")
        shift = 0.0
        if args.mz_shift == "electron" or (args.mz_shift == "auto" and is_pos):
            shift = -ELECTRON_MASS
        arr = encode_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, n_pk, p_int, shift)
        if arr is None:
            continue
        ce = parse_ce(getattr(r, "collision_energy_ev", 0.0))
        is_tims = "tims" in str(getattr(r, "instrument_type", "")).lower()
        xs.append(arr)
        ms.append([arr[0, 0] / 1000.0, float(np.clip(ce, 0, 500)) / 100.0, 1.0 if is_pos else -1.0, 1.0 if is_tims else 0.0])
        ads.append(ADID_V2.get(str(r.adduct), len(ADDUCTS_V2) - 1))
        q_mid.append(str(r.molecule_id))
    print(f"queries: spectra={len(xs)} molecules={len(set(q_mid))}", flush=True)

    zq = np.zeros((len(xs), int(cfg["embedding"])), dtype=np.float32)
    pq = np.zeros((len(xs), int(cfg["fp_bits"])), dtype=np.float32)
    with torch.inference_mode():
        for st in range(0, len(xs), 128):
            xt = torch.as_tensor(np.stack(xs[st:st + 128]), device=device, dtype=torch.float32)
            mt = torch.as_tensor(np.asarray(ms[st:st + 128], dtype=np.float32), device=device)
            at = torch.as_tensor(np.asarray(ads[st:st + 128], dtype=np.int64), device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                zs, pl = net.encode_spectra(xt, mt, at)
            zq[st:st + len(xt)] = zs.float().cpu().numpy()
            pq[st:st + len(xt)] = pl.float().cpu().numpy()
    print("encoded queries", flush=True)

    temp = float(cfg.get("temperature", 0.06))
    fpw = float(cfg.get("fp_score_weight", 0.6))
    nbits = float(cfg["fp_bits"])
    smi_ix = {s: i for i, s in enumerate(uniq_smiles)}
    rows = []
    for mid, cl in cands_by_mid.items():
        cl = cl[:args.max_cands]
        qix = [i for i, m in enumerate(q_mid) if m == mid]
        if not qix:
            continue
        for rank, s in enumerate(cl, 1):
            ci = smi_ix.get(s)
            if ci is None or not valid[ci]:
                continue
            cos = float(np.max(zq[qix] @ z_mol[ci]))
            fpa = float(np.max(pq[qix] @ (fp[ci] > 0).astype(np.float32)) / nbits)
            rows.append(dict(molecule_id=mid, smiles=s, cand_rank=rank, dreams_cos=cos,
                             dreams_fp_aux=fpa, dreams_comb=cos / temp + fpw * fpa))
    df = pd.DataFrame(rows)
    df.to_parquet(args.out, index=False)
    print(f"wrote {args.out} rows={len(df)} cols={len(df.columns)}", flush=True)


if __name__ == "__main__":
    main()
