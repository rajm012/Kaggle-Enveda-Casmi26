"""Fingerprint LOTUS candidates that fall in the held-out panel mass windows."""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('CASMI_ROOT', 'casmi26'))
sys.path.insert(0, str(ROOT / 'code_v3'))
from casmi import chem  # noqa: E402

PPM = float(os.environ.get('PPM', '50'))
BITS = np.load(ROOT / 'fp_bits.npy')
NB = math.ceil(len(BITS) / 8)
ITEMS = np.load(ROOT / 'obscure_items.npz')
LOTUS = pd.read_parquet(ROOT / 'candidates_lotus.parquet')
CAND: pd.DataFrame | None = None


def fingerprint_chunk(chunk: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray]:
    assert CAND is not None
    start, end = chunk
    out = np.zeros((end - start, NB), np.uint8)
    ok = np.zeros(end - start, bool)
    for local, (_, row) in enumerate(CAND.iloc[start:end].iterrows()):
        fp = chem.raw_fingerprint(str(row.smiles))
        if fp is not None:
            out[local] = np.packbits(fp[BITS])
            ok[local] = True
    return start, end, out, ok


def main() -> None:
    global CAND
    t0 = time.time()
    mass = LOTUS.monoisotopic_mass.to_numpy()
    order = np.argsort(mass, kind='stable')
    lotus = LOTUS.iloc[order].reset_index(drop=True)
    mass = mass[order]
    if os.environ.get('ALL', '0') == '1':
        idx = np.arange(len(lotus), dtype=np.int64)
        CAND = lotus.iloc[idx].reset_index(drop=True)
        CAND['lotus_row'] = idx
        print(f'[fp] all candidates {len(CAND):,}', flush=True)
    else:
        idx = None

    if idx is None:
        mi = ITEMS['mol_idx'].astype(np.int64)
        prec = ITEMS['prec'].astype(np.float64)
        ad = np.asarray(chem.ADDUCT_LIST, dtype=object)[ITEMS['adix'].astype(np.int64)]
        neutral = chem.neutral_mass(prec, ad)
        rows: set[int] = set()
        for mol in np.unique(mi):
            masses = neutral[mi == mol]
            masses = masses[np.isfinite(masses)]
            for m in masses:
                lo = int(np.searchsorted(mass, m * (1 - PPM * 1e-6), 'left'))
                hi = int(np.searchsorted(mass, m * (1 + PPM * 1e-6), 'right'))
                rows.update(range(lo, hi))
        idx = np.asarray(sorted(rows), dtype=np.int64)
        CAND = lotus.iloc[idx].reset_index(drop=True)
        CAND['lotus_row'] = idx
    print(f'[fp] window candidates {len(CAND):,} from {len(lotus):,} at {PPM:g} ppm', flush=True)

    chunks = [(i, min(i + 500, len(CAND))) for i in range(0, len(CAND), 500)]
    fp = np.lib.format.open_memmap(ROOT / 'lotus_fp_packed.npy', mode='w+', dtype=np.uint8,
                                   shape=(len(CAND), NB))
    fpok = np.zeros(len(CAND), bool)
    from multiprocessing import get_context
    with get_context('fork').Pool(int(os.environ.get('FP_WORKERS', '16'))) as pool:
        for k, (start, end, arr, ok) in enumerate(pool.imap(fingerprint_chunk, chunks, chunksize=1)):
            fp[start:end] = arr
            fpok[start:end] = ok
            if (k + 1) % 8 == 0 or k + 1 == len(chunks):
                fp.flush()
                print(f'[fp] {end:,}/{len(CAND):,} ok={fpok[:end].sum():,} {time.time()-t0:.0f}s', flush=True)
    fp.flush()
    np.save(ROOT / 'lotus_fp_ok.npy', fpok)
    CAND.to_parquet(ROOT / 'lotus_cand.parquet', index=False)
    print(f'[fp] DONE {fpok.sum():,}/{len(CAND):,} in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
