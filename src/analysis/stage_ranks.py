"""Per-molecule answer rank in each stage snapshot of a local replay (tautomer-canonical InChIKey-14, cached).

python -m src.analysis.stage_ranks data/replay/work_0517/stages/before_cell34.csv ... -> data/val/stage_ranks.parquet
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool

import pandas as pd

from src import metric
from src.metric import canonicalize_smiles_to_ik14

metric.install_dependencies()

CACHE = 'data/val/ik14_cache.json'


def _k(s):
    metric.install_dependencies()
    try:
        return s, canonicalize_smiles_to_ik14(s)
    except Exception:
        return s, None


def main(files):
    ans = pd.read_csv('data/replay/answers.csv', dtype=str)
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    subs = {f: pd.read_csv(f, dtype=str, keep_default_na=False) for f in files}
    todo = {s for d in subs.values() for x in d.iloc[:, 1] for s in x.split(';') if s and s not in cache}
    todo |= {s for s in ans.normalized_smiles if s not in cache}
    with Pool(8) as p:
        cache.update(dict(p.imap_unordered(_k, sorted(todo), chunksize=64)))
    json.dump(cache, open(CACHE, 'w'))
    truth = {m: cache[s] for m, s in zip(ans.molecule_id, ans.normalized_smiles)}
    rows = []
    for f, d in subs.items():
        for m, x in zip(d.molecule_id, d.iloc[:, 1]):
            ks = [cache.get(s) for s in x.split(';') if s][:25]
            r = ks.index(truth[m]) + 1 if truth.get(m) in ks else 0
            rows.append(dict(stage=os.path.basename(f), molecule_id=m, rank=r, n=len(ks)))
    t = pd.DataFrame(rows)
    t.to_parquet('data/val/stage_ranks.parquet', index=False)
    t['rr'] = t['rank'].map(lambda r: 1 / r if r else 0.0)
    print(t.groupby('stage').rr.mean().round(4).to_string())


if __name__ == '__main__':
    main(sys.argv[1:])
