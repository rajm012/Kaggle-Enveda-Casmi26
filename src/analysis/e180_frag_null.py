"""Null control for e180_frag: same candidates, random peaks (same count and intensities, m/z uniform in
[50, precursor - 1], 3 draws per spectrum, fixed seed per molecule). If fusing this score also gains, the frag gain is a
structural prior (fragment density), not spectral evidence. Output data/eval_e180/e180_gl/frag_null_c3.json.

.venv/bin/python -m src.analysis.e180_frag_null
"""
import json
import zlib
from multiprocessing import Pool

import numpy as np

from src.analysis import e180_frag as F


def randomize(x):
    rng = np.random.default_rng(zlib.crc32(x['mid'].encode()))
    sp = []
    for s in x['spectra']:
        for _ in range(3):
            n = len(s['mz'])
            sp.append(dict(s, mz=list(rng.uniform(50, s['prec'] - 1, n)), it=list(s['it'])))
    return dict(x, spectra=sp)


def work(x):
    return F.work(randomize(x))


def main():
    data = json.load(open(F.D / 'in.json'))
    var = {}
    with Pool(12) as p:
        for mid, o in p.imap_unordered(work, data, chunksize=2):
            for s, d in o.items():
                for k, v in d.items():
                    var.setdefault(k, {}).setdefault(mid, {})[s] = v
    json.dump(var, open(F.D / 'frag_null_c3.json', 'w'))
    print('done')


if __name__ == '__main__':
    main()
