"""Sandboxed: run the 0.531's e160 fusion cell (packed cell 37, decoded) on the e180 top-25 lists to get its member
scores (V10 x2 seeds, V9, CrossPhys, V11 x2 seeds, ICEBERG, GLACIER) on leak-free data.

Setup inside /kaggle/working/e160_<variant>/: submission.csv = the e180 top-25 lists (lists.parquet from
scripts/eval/e180_glacier_eval.py, molecule_id = e180 key), test.parquet = the e180 [M+H]+ spectra in the competition
schema (instrument timsTOF; enveda-180 has no collision energies -> [20, 40, 60] stepped, a guess).
The cell is exec'd with ROOT/COMP set, IS_RERUN=True (all molecules, not the 12-molecule commit smoke) and
LIB_MAX = {} (no library guard). Variant 'stock' hides the fine-tuned GLACIER from the cell; 'ft' points its
glacier_timstof.pt lookup at /kaggle/working/gl_ckpt/ft.pt (two text substitutions on our copy of the cell).
Writes e160_<variant>/scores.json (the cell's _C2_E160_STATE score dicts) and its final submission.csv.

Cell source: /kaggle/working/e160_cell.py (decoded from the 0.531 notebook; third-party code, sandbox only).
Mounts: kaggle/eval/e180_e160/kernel-metadata.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

W = Path('/kaggle/working')
E180 = Path('/kaggle/input/casmi26-e180-not-in-train/e180_not_in_train.parquet')
VARIANTS = sys.argv[1:] or ['stock', 'ft']


def setup(root):
    root.mkdir(exist_ok=True)
    L = pd.read_parquet(W / 'e180_gl/lists.parquet').sort_values(['molecule', 'rank'])
    sub = L.groupby('molecule', sort=False).smiles.apply(lambda s: ';'.join(x for x in s if x)).reset_index()
    sub.columns = ['molecule_id', 'smiles']
    sub.to_csv(root / 'submission.csv', index=False)
    e = pd.read_parquet(E180)
    e = e[(e['mode'] == 'positive') & (e.adduct == '[M+H]+') & e.ik14.isin(set(sub.molecule_id))]
    e = e.groupby('ik14', sort=False).head(8).reset_index(drop=True)
    t = pd.DataFrame(dict(
        molecule_id=e.ik14.astype(str), spectrum_id=[f'e180_{i}' for i in range(len(e))],
        ms2_mzs=[list(map(float, x)) for x in e.mzs], ms2_normalized_intensities=[list(map(float, x)) for x in e.intensities],
        base_peak_intensity=1.0, adduct='[M+H]+', ionization_mode='positive', instrument_type='timsTOF',
        precursor_mz=e.precursor_mz.astype(float), collision_energy_orig='20/40/60', collision_energy_ev=[[20.0, 40.0, 60.0]] * len(e),
        collision_energy_orig_units='eV'))
    comp = root / 'comp'
    comp.mkdir(exist_ok=True)
    t.to_parquet(comp / 'test.parquet', index=False)
    return comp


def main():
    src = (W / 'e160_cell.py').read_text()
    look = "_ft_P('/kaggle/input').rglob('glacier_timstof.pt')"
    assert look in src, 'cell changed: ft lookup not found'
    for v in VARIANTS:
        root = W / f'e160_{v}'
        if (root / 'scores.json').exists():
            print('exists, skipped', v, flush=True)
            continue
        comp = setup(root)
        code = src.replace(look, "_ft_P('/kaggle/working/gl_ckpt').rglob('ft.pt')" if v == 'ft' else "iter(())")
        g = dict(__name__='e160_cell', ROOT=str(root), COMP=str(comp), IS_RERUN=True, NB_T0=time.time(), LIB_MAX={})
        t0 = time.time()
        exec(compile(code, 'e160_cell.py', 'exec'), g)
        st = g.get('_C2_E160_STATE', {})
        keep = {k: st.get(k) for k in ('_audit', '_v10_out', '_v9_out', '_cp_out', '_v11_out', '_ice_out', '_gl_out',
                                       '_ice_cands_by_mid', '_top25_by_mid')}
        json.dump(keep, open(root / 'scores.json', 'w'), default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o))
        print(v, 'done', round(time.time() - t0), 's', json.dumps(st.get('_audit', {}))[:1500], flush=True)


if __name__ == '__main__':
    main()
