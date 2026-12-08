"""How well does ISDB (CFM-ID 4) cosine pick the true structure among same-formula ISDB isomers?

.venv/bin/python -m src.analysis.isdb_isomer_probe [instrument]
Queries: train.parquet spectra of structures present in ISDB, merged per molecule and mode.
Reports MRR / top-1 of the truth among its ISDB isomers versus the random expectation.
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src.analysis.isdb_replay_eval import cosine, merge, prep

INSTR = sys.argv[1] if len(sys.argv) > 1 else 'timsTOF'
rng = np.random.default_rng(0)
res = []
for mode, ad, f in (('pos', '[M+H]+', 'data/interim/isdb_pos.parquet'), ('neg', '[M-H]-', 'data/interim/isdb_neg.parquet')):
    d = pd.read_parquet(f)
    spec = {k: prep(m, i, p) for k, m, i, p in zip(d.inchikey14, d.mz, d.it, d.precursor_mz)}
    groups = d.groupby('formula').inchikey14.apply(list)
    groups = groups[groups.map(len) >= 2]
    keys = sorted({k for g in groups for k in g})
    form_of = {k: f for f, g in groups.items() for k in g}
    t = ds.dataset('data/raw/train.parquet').to_table(
        columns=['inchikey14', 'adduct', 'instrument_type', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'],
        filter=(ds.field('instrument_type') == INSTR) & (ds.field('adduct') == ad) & ds.field('inchikey14').isin(keys)).to_pandas()
    mols = t.inchikey14.unique()
    if len(mols) > 1500:
        mols = rng.choice(mols, 1500, replace=False)
    for k in mols:
        g = t[t.inchikey14 == k].head(12)
        q = merge([s for s in (prep(m, i, p) for m, i, p in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)) if s is not None])
        iso = groups[form_of[k]][:200]
        sc = np.asarray([cosine(q, spec[x]) for x in iso])
        r = 1 + int((sc > sc[iso.index(k)]).sum())
        res.append((mode, len(iso), r, np.mean([1.0 / (j + 1) for j in range(len(iso))])))
    print(mode, 'molecules', len(mols), flush=True)
r = pd.DataFrame(res, columns=['mode', 'n_iso', 'rank', 'rand_mrr'])
r['rr'] = 1.0 / r['rank']
r['top1'] = r['rank'] == 1
print(r.groupby('mode')[['n_iso', 'rr', 'rand_mrr', 'top1']].mean())
r['bucket'] = pd.cut(r.n_iso, [1, 2, 3, 5, 10, 1000])
print(r.groupby(['mode', 'bucket'], observed=True)[['rr', 'rand_mrr', 'top1']].agg(['mean', 'size']).round(3))
