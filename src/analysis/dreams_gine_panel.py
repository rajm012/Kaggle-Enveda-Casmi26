"""DreaMS-GINE scoring on the identity-disjoint NP panel scenarios."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from src.analysis.dreams_gine_probe import (  # noqa: E402
    ADDUCTS_V2, ADID_V2, ELECTRON_MASS, encode_peaks, make_fp, parse_ce,
)

B = Path("data/val")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default="data/val/dreams_gine_panel_features.parquet")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--shift", choices=("none", "electron"), default="electron")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    sys.path.insert(0, str(model_dir))
    import dreams_gine_model as dgm
    import gine_encoder as ge

    cand = pd.read_parquet(B / "panel_main_analog.parquet")
    cand = cand[cand.smiles.notna()].copy()
    cand["smiles"] = cand.smiles.astype(str)
    # Use the full scenario's own ranker ordering; candidate rows without structures are omitted,
    # but all truth rows have structures and we recompute the baseline on the same restriction.
    cand = cand.sort_values(["scenario", "molecule", "rank"], kind="mergesort").reset_index(drop=True)
    uniq = list(dict.fromkeys(cand.smiles))
    print(f"candidates rows={len(cand)} unique_smiles={len(uniq)}", flush=True)

    cfg = json.loads((model_dir / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = dgm.DreaMSGINEDualEncoder(cfg).to(device)
    ck = torch.load(model_dir / "final_model.pt", map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    net.eval()

    fp = np.zeros((len(uniq), 4263), dtype=np.uint8)
    graphs = [None] * len(uniq)
    valid = np.zeros(len(uniq), dtype=bool)
    t0 = time.time()
    for i, s in enumerate(uniq):
        f = make_fp(s)
        g = ge.smiles_to_graph_arrays(s)
        if f is not None and g is not None:
            fp[i] = f
            graphs[i] = g
            valid[i] = True
    print(f"featurized {valid.sum()}/{len(uniq)} in {time.time()-t0:.1f}s", flush=True)

    dim = int(cfg["embedding"])
    zm = np.zeros((len(uniq), dim), dtype=np.float32)
    zf = np.zeros_like(zm)
    zg = np.zeros_like(zm)
    ok = np.flatnonzero(valid)
    with torch.inference_mode():
        for st in range(0, len(ok), args.batch_size):
            ch = ok[st:st + args.batch_size]
            ft = torch.as_tensor(fp[ch], device=device, dtype=torch.float32)
            gb = ge.pack_graph_batch([graphs[i] for i in ch], device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                a, b, c = net.encode_molecules_parts(ft, graph_batch=gb)
            zm[ch] = a.float().cpu().numpy()
            zf[ch] = b.float().cpu().numpy()
            zg[ch] = c.float().cpu().numpy()
            if st % (args.batch_size * 20) == 0:
                print(f"molecules {st + len(ch)}/{len(ok)}", flush=True)

    q = pd.read_parquet("data/val/panel_query_spectra.parquet")
    q = q[q.ingest_lib == "enveda-np-examples"].copy()
    q["molecule_id"] = q.inchikey14.astype(str)
    print(f"query spectra={len(q)} molecules={q.molecule_id.nunique()}", flush=True)
    n_pk = int(cfg.get("n_peaks", 60))
    p_int = float(cfg.get("prec_intens", 1.1))
    xs, ms, ads, mids = [], [], [], []
    for r in q.itertuples(index=False):
        is_pos = str(r.ionization_mode).lower().startswith("pos")
        shift = -ELECTRON_MASS if (args.shift == "electron" and is_pos) else 0.0
        arr = encode_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, n_pk, p_int, shift)
        if arr is None:
            continue
        ce = parse_ce(getattr(r, "collision_energy_ev", 0.0))
        tims = "tims" in str(getattr(r, "instrument_type", "")).lower()
        xs.append(arr)
        ms.append([arr[0, 0] / 1000.0, float(np.clip(ce, 0, 500)) / 100.0, 1.0 if is_pos else -1.0, 1.0 if tims else 0.0])
        ads.append(ADID_V2.get(str(r.adduct), len(ADDUCTS_V2) - 1))
        mids.append(str(r.molecule_id))
    zq = np.zeros((len(xs), dim), dtype=np.float32)
    pq = np.zeros((len(xs), int(cfg["fp_bits"])), dtype=np.float32)
    with torch.inference_mode():
        for st in range(0, len(xs), 128):
            xt = torch.as_tensor(np.stack(xs[st:st + 128]), device=device, dtype=torch.float32)
            mt = torch.as_tensor(np.asarray(ms[st:st + 128], dtype=np.float32), device=device)
            at = torch.as_tensor(np.asarray(ads[st:st + 128], dtype=np.int64), device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                a, b = net.encode_spectra(xt, mt, at)
            zq[st:st + len(xt)] = a.float().cpu().numpy()
            pq[st:st + len(xt)] = b.float().cpu().numpy()
    print("encoded queries", flush=True)

    temp = float(cfg.get("temperature", 0.06))
    fpw = float(cfg.get("fp_score_weight", 0.6))
    nbits = float(cfg["fp_bits"])
    ix = {s: i for i, s in enumerate(uniq)}
    qix = {}
    for i, m in enumerate(mids):
        qix.setdefault(m, []).append(i)
    rows = []
    for r in cand.itertuples(index=False):
        qi = qix.get(str(r.molecule))
        ci = ix.get(str(r.smiles))
        if not qi or ci is None or not valid[ci]:
            continue
        cos = float(np.max(zq[qi] @ zm[ci]))
        fpa = float(np.max(pq[qi] @ (fp[ci] > 0).astype(np.float32)) / nbits)
        rows.append(dict(scenario=r.scenario, molecule=r.molecule, rank=int(r.rank),
                         candidate_key=r.candidate_key, is_truth=bool(r.is_truth),
                         ranker_score=float(r.ranker_score), formula=r.formula,
                         dreams_cos=cos, dreams_fp_aux=fpa,
                         dreams_comb=cos / temp + fpw * fpa, smiles=r.smiles))
    df = pd.DataFrame(rows)
    df.to_parquet(args.out, index=False)
    print(f"wrote {args.out} rows={len(df)}", flush=True)


if __name__ == "__main__":
    main()
