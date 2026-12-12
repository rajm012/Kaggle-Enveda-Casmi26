"""Sandboxed: a leak-free Enveda-instrument panel from enveda-180 spectra (no structure in train or in the v2 pool).

Why: the rare-NP panel draws its answers from the competition train set, so any model trained on all of train (D2,
GLACIER fine-tunes, ...) has seen them. D2 looked +0.03 / +0.10 there and lost 0.017 / 0.123 on the board.
Here the answers are aryanawasthiteykik/casmi26-e180-not-in-train structures: Enveda timsTOF spectra (Zenodo
enveda-180) whose InChIKey-14 is in no train row and not in casmi26-v2-pool, so no public competition model trained on
them. They are library compounds, not natural products, so use this panel for spectrum models, not NP priors.

Per structure: up to 8 [M+H]+ spectra merged -> logits of each FPNet: fold-safe folds 0-4, and the full-train
A, B (casmi26-v3-models, used by the 0.531 PubChem/analog channels), full1 and v4b; window = PubChem tier rows
within +-5 ppm of the true neutral mass, one row per InChIKey-14; candidate score per fold = fp . z.
Runs inside scripts/sandbox/run_public_nb.sh (kaggle/eval/e180_panel mounts) because the casmi code and checkpoints are downloads.
Output: /kaggle/working/e180_eval/{candidates.parquet,molecules.parquet,log.txt}
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

I = Path('/kaggle/input')
FS = I / 'casmi26-fold-safe-fpnet'
POP = I / 'casmi26-pubchem-popularity-prior'
CODE = I / 'casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code'
E180 = I / 'casmi26-e180-not-in-train/e180_not_in_train.parquet'
OUT = Path('/kaggle/working/e180_eval')
OUT.mkdir(parents=True, exist_ok=True)
PPM = 5.0
MAX_WINDOW = 25000
N_MOL = int(os.environ.get('N_MOL', '1000'))
sys.path.insert(0, str(CODE))
LOG = open(OUT / 'log.txt', 'a', buffering=1)


def log(*a):
    print(*a, flush=True)
    LOG.write(' '.join(map(str, a)) + '\n')


BITS = np.load(FS / 'fp_bits.npy')


def fp_of(smiles):
    from casmi import chem
    f = chem.raw_fingerprint(smiles)
    return None if f is None else f[BITS]


def main():
    import torch
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    t0 = time.time()
    e = pd.read_parquet(E180)
    e = e[(e['mode'] == 'positive') & (e.adduct == '[M+H]+')]
    keys = list(dict.fromkeys(e.ik14))
    rng = np.random.default_rng(0)
    keys = [keys[i] for i in rng.permutation(len(keys))][:N_MOL]
    log(f'{len(keys)} e180 structures with positive [M+H]+ spectra')
    AS = I / 'casmi26-attributed-v4g-reproduction-assets'
    paths = {str(f): FS / f'fpnet_fold{f}.pt' for f in range(5)}
    paths.update(A=AS / 'casmi26-v3-models/fpnet_0.pt', B=AS / 'casmi26-v3-models/fpnet_1.pt',
                 full1=AS / 'casmi26-fpnet-full1/fpnet_full1.pt', v4b=AS / 'casmi26-v4b-models/fpnet_0.pt')
    models = {f: fpnet.load_model(str(pth), 'cuda') for f, pth in paths.items()}
    log('models', list(models))
    dtype = fpnet.autocast_dtype('cuda')
    tier = POP / 'casmi26-pubchem-tier'
    mass = np.load(tier / 'pc_mass.npy', mmap_mode='r')
    off = np.load(tier / 'pc_off.npy', mmap_mode='r')
    smi_buf = np.load(tier / 'pc_smiles.npy', mmap_mode='r')
    arr = {k: np.load(POP / f'pc_{k}.npy', mmap_mode='r') for k in ('ik14', 'lsid', 'lpmid', 'np')}
    pool = Pool(int(os.environ.get('FP_WORKERS', '4')))
    rows, mrows, skip = [], [], {'smiles': 0, 'window': 0, 'truth_absent': 0}
    for n, k in enumerate(keys):
        s = e[e.ik14 == k].head(8)
        mol = Chem.MolFromSmiles(s.smiles.iloc[0])
        if mol is None:
            skip['smiles'] += 1
            continue
        M = ExactMolWt(mol)
        lo = int(np.searchsorted(mass, M * (1 - PPM * 1e-6), 'left'))
        hi = int(np.searchsorted(mass, M * (1 + PPM * 1e-6), 'right'))
        if hi - lo < 2 or hi - lo > MAX_WINDOW:
            skip['window'] += 1
            continue
        ik = np.asarray(arr['ik14'][lo:hi]).astype('U14')
        _, first = np.unique(ik, return_index=True)
        rws = lo + np.sort(first)
        cik = np.asarray(arr['ik14'][rws]).astype('U14')
        if k not in set(cik):
            skip['truth_absent'] += 1
            continue
        specs = [(np.asarray(a, np.float64), np.asarray(b, np.float64)) for a, b in zip(s.mzs, s.intensities)]
        mz, it = merge_spectra(specs) if len(specs) > 1 else specs[0]
        prec = float(s.precursor_mz.iloc[0])
        pm, pi = fpnet.prep_peaks(mz, it, prec)
        item = dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index('[M+H]+'), ce=0.0, ce_known=0.0,
                    n_merged=len(s), mode=1.0)
        Z = {}
        with torch.no_grad(), torch.autocast('cuda', dtype=dtype):
            for f, mdl in models.items():
                Z[f] = mdl(*fpnet.collate([item], 'cuda'))[0].float().cpu().numpy()[0]
        smiles = [bytes(smi_buf[off[r]:off[r + 1]]).decode() for r in rws]
        fps = pool.map(fp_of, smiles, chunksize=64)
        ok = np.array([f is not None for f in fps])
        F = np.stack([f for f in fps if f is not None]).astype(np.float32)
        sel = rws[ok]
        d = pd.DataFrame(dict(molecule=k, ik14=cik[ok], truth=cik[ok] == k,
                              lsid=np.asarray(arr['lsid'][sel], np.float32), lpmid=np.asarray(arr['lpmid'][sel], np.float32),
                              np=np.asarray(arr['np'][sel])))
        for f, z in Z.items():
            d[f's{f}'] = (F @ z).astype(np.float32)
        if not d.truth.any():
            skip['truth_absent'] += 1
            continue
        rows.append(d)
        r = int((d.s0 > d.s0[d.truth].max()).sum()) + 1
        mrows.append(dict(molecule=k, n_spectra=len(s), window=len(d), fp0_rank=r))
        if len(mrows) % 25 == 0:
            log(f'{len(mrows)} done of {n + 1} tried | skip {skip} | last window {len(d)} fold0-rank {r} | {time.time()-t0:.0f}s')
            pd.concat(rows).to_parquet(OUT / 'candidates.parquet', index=False)
            pd.DataFrame(mrows).to_parquet(OUT / 'molecules.parquet', index=False)
    pool.close()
    pd.concat(rows).to_parquet(OUT / 'candidates.parquet', index=False)
    pd.DataFrame(mrows).to_parquet(OUT / 'molecules.parquet', index=False)
    log(f'done: {len(mrows)} molecules, skip {skip}, {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
