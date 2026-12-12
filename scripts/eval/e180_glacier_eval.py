"""Sandboxed: GLACIER (stock vs fine-tuned) as a same-formula isomer re-scorer on the leak-free e180 panel.

Base lists = top 25 of each e180 molecule's +-5 ppm PubChem window by the 3-model FPNet bank (A+B+fold0 raw mean,
from data/eval_e180/e180_eval/candidates.parquet). GLACIER scores every list member exactly as the 0.531 pipeline does
(gl_runner subprocess: entropy similarity of predicted vs query spectra, mean over the molecule's [M+H]+ spectra;
instrument token QTOF; enveda-180 has no collision energies, so the summed-CE path 20/40/60 eV is used).
Analysis (same-formula fusion with rank 1 kept, as FUSE_KEEP1) runs outside: src/analysis/e180_glacier.py.

Runs inside scripts/sandbox/run_public_nb.sh with kaggle/eval/e180_glacier mounts and work dir data/eval_e180.
Needs the ICEBERG wheel site at /kaggle/working/ice_site (copied from a replay work dir: einops, lightning, rdkit 2025.03).
Checkpoints: stock <pkg>/ckpt/glacier.pt, plus every /kaggle/working/gl_ckpt/*.pt (drop the fine-tuned file there).
Output: /kaggle/working/e180_gl/{lists.parquet, in.json, gl_<name>.json, log.txt}
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

I = Path('/kaggle/input')
W = Path('/kaggle/working')
PKG = I / 'casmi26-glacier'
POP = I / 'casmi26-pubchem-popularity-prior'
E180 = I / 'casmi26-e180-not-in-train/e180_not_in_train.parquet'
OUT = W / 'e180_gl'
OUT.mkdir(exist_ok=True)
PPM = 5.0
LOG = open(OUT / 'log.txt', 'a', buffering=1)


def log(*a):
    print(*a, flush=True)
    LOG.write(' '.join(map(str, a)) + '\n')


def build_lists():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    c = pd.read_parquet(W / 'e180_eval/candidates.parquet', columns=['molecule', 'ik14', 'truth', 'sA', 'sB', 's0'])
    c['base'] = c[['sA', 'sB', 's0']].mean(1)
    c = c.sort_values(['molecule', 'base'], ascending=[True, False])
    top = c.groupby('molecule', sort=False).head(25).copy()
    top['rank'] = top.groupby('molecule').cumcount() + 1
    e = pd.read_parquet(E180)
    e = e[(e['mode'] == 'positive') & (e.adduct == '[M+H]+')]
    tier = POP / 'casmi26-pubchem-tier'
    mass = np.load(tier / 'pc_mass.npy', mmap_mode='r')
    off = np.load(tier / 'pc_off.npy', mmap_mode='r')
    buf = np.load(tier / 'pc_smiles.npy', mmap_mode='r')
    ik = np.load(POP / 'pc_ik14.npy', mmap_mode='r')
    smi, items = {}, []
    for m, g in top.groupby('molecule', sort=False):
        s = e[e.ik14 == m].head(8)
        M = ExactMolWt(Chem.MolFromSmiles(s.smiles.iloc[0]))
        lo = int(np.searchsorted(mass, M * (1 - PPM * 1e-6), 'left'))
        hi = int(np.searchsorted(mass, M * (1 + PPM * 1e-6), 'right'))
        wik = np.asarray(ik[lo:hi]).astype('U14')
        want = set(g.ik14)
        for j, k in enumerate(wik):
            if k in want and (m, k) not in smi:
                r = lo + j
                smi[(m, k)] = bytes(buf[off[r]:off[r + 1]]).decode()
        cands = [smi[(m, k)] for k in g.ik14 if (m, k) in smi]
        spectra = [dict(mode='positive', adduct='[M+H]+', instr='QTOF', mz=list(map(float, a)), it=list(map(float, b)),
                        prec=float(p)) for a, b, p in zip(s.mzs, s.intensities, s.precursor_mz)]
        items.append(dict(mid=m, cands=cands, spectra=spectra))
    top['smiles'] = [smi.get((m, k)) for m, k in zip(top.molecule, top.ik14)]

    def formula(x):
        mol = Chem.MolFromSmiles(x) if x else None
        return CalcMolFormula(mol) if mol is not None else None
    top['formula'] = top.smiles.map(formula)
    top.drop(columns=['sA', 'sB', 's0']).to_parquet(OUT / 'lists.parquet', index=False)
    json.dump(items, open(OUT / 'in.json', 'w'))
    log(f'lists: {top.molecule.nunique()} molecules, {len(top)} rows, smiles found {top.smiles.notna().mean():.3f}')


def main():
    t0 = time.time()
    if not (OUT / 'in.json').exists():
        build_lists()
    ckpts = {'stock': PKG / 'ckpt/glacier.pt'}
    for p in sorted((W / 'gl_ckpt').glob('*.pt')) if (W / 'gl_ckpt').exists() else []:
        ckpts[p.stem] = p
    for name, ck in ckpts.items():
        out = OUT / f'gl_{name}.json'
        if out.exists():
            log('exists, skipped:', out.name)
            continue
        cmd = [sys.executable, str(PKG / 'gl_runner.py'), str(PKG), str(OUT / 'in.json'), str(out), '--device', 'cuda',
               '--site', str(W / 'ice_site'), '--ckpt', str(ck), '--bs', '16']
        log('run', name, ck)
        r = subprocess.run(cmd, capture_output=True, text=True)
        log((r.stdout + r.stderr)[-3000:])
        log(f'{name}: exit {r.returncode}, {time.time() - t0:.0f}s')
    ice = I / 'casmi26-attributed-v4g-reproduction-assets/casmi26-iceberg'
    out = OUT / 'ice.json'
    if ice.exists() and not out.exists():       # ICEBERG (the 0.531's other re-scorer), same runner input
        cmd = [sys.executable, str(ice / 'ice_runner.py'), str(ice), str(OUT / 'in.json'), str(out), '--device', 'cuda',
               '--site', str(W / 'ice_site'), '--bs', '48']
        log('run ICEBERG')
        r = subprocess.run(cmd, capture_output=True, text=True)
        log((r.stdout + r.stderr)[-3000:])
        log(f'ice: exit {r.returncode}, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
