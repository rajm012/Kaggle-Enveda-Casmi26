"""Sandboxed: score held-out natural products against their full PubChem window with the fold-safe FPNet.

Answers the question the NP panel cannot: how should documentation be weighted when the answer is a *real*
rarely-studied natural product? The panel's answers are famous (median 690 PubMed articles); here the answers are
natural products from the identity-held-out fold of dmitriigluzdov/casmi26-fold-safe-fpnet (fpnet_fold0.pt never
trained on them), sampled in four PubMed strata (0, 1-9, 10-99, >=100 articles).

For each molecule: merge up to 8 spectra of one polarity -> FPNet logits z; window = PubChem tier rows within
+-5 ppm of the true neutral mass, one row per InChIKey-14 block; candidate score = fp . z. Writes one parquet row
per candidate with the documentation arrays, NP flag and plant flag, so priors can be evaluated outside the sandbox.

Runs inside scripts/sandbox/run_public_nb.sh (SCRIPT=scripts/eval/obscure_np_eval.py) because the casmi code and checkpoint are
untrusted downloads. Output: /kaggle/working/obscure_eval/{candidates.parquet,molecules.parquet,log.txt}
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

I = Path('/kaggle/input')
FS = I / 'casmi26-fold-safe-fpnet'
POP = I / 'casmi26-pubchem-popularity-prior'
KT = I / 'casmi26-natural-product-knowledge-table'
CODE = I / 'casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code'
TRAIN = I / 'enveda-CASMI26-molecule-id-mass-spectra/train.parquet'
OUT = Path('/kaggle/working/obscure_eval')
OUT.mkdir(parents=True, exist_ok=True)
PER_STRATUM = int(os.environ.get('PER_STRATUM', '60'))
PPM = 5.0
MAX_WINDOW = 25000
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


def pick_molecules():
    split = pd.read_parquet(FS / 'split.parquet')
    hold = set(split.loc[split.fold == 'hold', 'inchikey14'])
    nps = pd.read_parquet(KT / 'natural_products.parquet', columns=['ik14', 'smiles', 'pubmed_articles', 'in_lotus',
                                                                   'in_npatlas'])
    nps = nps[nps.ik14.isin(hold)].drop_duplicates('ik14')
    pm = nps.pubmed_articles.fillna(0)
    nps['stratum'] = np.select([pm == 0, pm < 10, pm < 100], ['0', '1-9', '10-99'], '100+')
    log('held-out NP structures by PubMed stratum:', nps.stratum.value_counts().to_dict())
    rng = np.random.default_rng(0)
    pick = [g.iloc[rng.permutation(len(g))[:PER_STRATUM * 3]] for _, g in nps.groupby('stratum')]
    return pd.concat(pick)          # oversample: some have no usable spectra / window


def load_spectra(keys):
    f = pq.ParquetFile(TRAIN)
    cols = ['inchikey14', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode',
            'collision_energy_ev']
    parts = []
    for i in range(f.num_row_groups):
        ik = f.read_row_group(i, columns=['inchikey14']).column(0).to_numpy(zero_copy_only=False)
        m = np.isin(ik, list(keys))
        if m.any():
            t = f.read_row_group(i, columns=cols).to_pandas()
            parts.append(t[m])
    return pd.concat(parts, ignore_index=True)


def main():
    import torch
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    t0 = time.time()
    mols = pick_molecules()
    sp = load_spectra(set(mols.ik14))
    log(f'spectra for {sp.inchikey14.nunique()} of {len(mols)} candidates molecules, {len(sp)} rows, {time.time()-t0:.0f}s')
    model = fpnet.load_model(str(FS / 'fpnet_fold0.pt'), 'cuda')
    dtype = fpnet.autocast_dtype('cuda')

    mass = np.load(POP / 'casmi26-pubchem-tier/pc_mass.npy', mmap_mode='r')
    off = np.load(POP / 'casmi26-pubchem-tier/pc_off.npy', mmap_mode='r')
    smi_buf = np.load(POP / 'casmi26-pubchem-tier/pc_smiles.npy', mmap_mode='r')
    arr = {k: np.load(POP / f'pc_{k}.npy', mmap_mode='r') for k in ('ik14', 'lsid', 'lpmid', 'np', 'lotus_refs', 'lsynonyms')}
    g = pd.read_parquet(KT / 'lotus_structure_genus.parquet', columns=['ik14', 'kingdom'])
    plant = set(g.loc[g.kingdom.astype(str).str.contains('Archaeplastida', na=False), 'ik14'])

    done = {}
    rows, mrows = [], []
    pool = Pool(int(os.environ.get('FP_WORKERS', '4')))
    for _, m in mols.iterrows():
        if done.get(m.stratum, 0) >= PER_STRATUM:
            continue
        s = sp[sp.inchikey14 == m.ik14]
        if s.empty:
            continue
        mode = s.ionization_mode.value_counts().idxmax()
        s = s[s.ionization_mode == mode].head(8)
        mol = Chem.MolFromSmiles(m.smiles)
        if mol is None:
            continue
        M = ExactMolWt(mol)
        lo = int(np.searchsorted(mass, M * (1 - PPM * 1e-6), 'left'))
        hi = int(np.searchsorted(mass, M * (1 + PPM * 1e-6), 'right'))
        if hi - lo < 2 or hi - lo > MAX_WINDOW:
            continue
        ik = np.asarray(arr['ik14'][lo:hi]).astype('U14')
        _, first = np.unique(ik, return_index=True)
        rws = lo + np.sort(first)
        cik = np.asarray(arr['ik14'][rws]).astype('U14')
        if m.ik14 not in set(cik):
            continue
        # spectrum -> logits
        specs = [(np.asarray(a, np.float64), np.asarray(b, np.float64)) for a, b in zip(s.ms2_mzs, s.ms2_normalized_intensities)]
        mz, it = merge_spectra(specs) if len(specs) > 1 else specs[0]
        prec = float(s.precursor_mz.iloc[0])
        pm, pi = fpnet.prep_peaks(mz, it, prec)
        ces = pd.Series([float(x) for v in s.collision_energy_ev for x in np.atleast_1d(v) if x is not None]).dropna()
        item = dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(str(s.adduct.iloc[0])),
                    ce=float(ces.mean()) if len(ces) else 0.0, ce_known=1.0 if len(ces) else 0.0,
                    n_merged=min(len(s), 8), mode=1.0 if mode == 'positive' else -1.0)
        with torch.no_grad(), torch.autocast('cuda', dtype=dtype):
            z = model(*fpnet.collate([item], 'cuda'))[0].float().cpu().numpy()[0]
        smiles = [bytes(smi_buf[off[r]:off[r + 1]]).decode() for r in rws]
        fps = pool.map(fp_of, smiles, chunksize=64)
        ok = np.array([f is not None for f in fps])
        F = np.stack([f for f in fps if f is not None]).astype(np.float32)
        score = F @ z
        sel = rws[ok]
        d = pd.DataFrame(dict(molecule=m.ik14, ik14=cik[ok], score=score, truth=cik[ok] == m.ik14,
                              lsid=np.asarray(arr['lsid'][sel], np.float32), lpmid=np.asarray(arr['lpmid'][sel], np.float32),
                              np=np.asarray(arr['np'][sel]), lotus_refs=np.asarray(arr['lotus_refs'][sel]),
                              lsyn=np.asarray(arr['lsynonyms'][sel], np.float32)))
        d['plant'] = d.ik14.isin(plant)
        if not d.truth.any():
            continue
        rows.append(d)
        r = int((d.score > d.score[d.truth].max()).sum()) + 1
        mrows.append(dict(molecule=m.ik14, stratum=m.stratum, pubmed=m.pubmed_articles, mode=mode, n_spectra=len(s),
                          window=len(d), fp_rank=r))
        done[m.stratum] = done.get(m.stratum, 0) + 1
        if sum(done.values()) % 10 == 0:
            log(f'{sum(done.values())} molecules {done} | last window {len(d)} fp-rank {r} | {time.time()-t0:.0f}s')
            pd.concat(rows).to_parquet(OUT / 'candidates.parquet', index=False)
            pd.DataFrame(mrows).to_parquet(OUT / 'molecules.parquet', index=False)
    pool.close()
    pd.concat(rows).to_parquet(OUT / 'candidates.parquet', index=False)
    pd.DataFrame(mrows).to_parquet(OUT / 'molecules.parquet', index=False)
    log(f'done: {done} in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
