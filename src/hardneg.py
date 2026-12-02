"""Hard negatives for contrastive spectrum<->molecule training.

For every train structure, sample K PubChem-tier structures within +-PPM of its exact mass (different
IK14): exactly the isobaric decoys the scorer must beat at test time. Fingerprints (src.fp, packed) are
computed once for the unique negatives.

python -m src.hardneg -> data/interim/hardneg.npz
   ik14      (n_struct,)        train structure keys (same order as struct_fp.npz)
   neg       (n_struct, K) int32 index into fp (-1 = none)
   fp        (n_neg, 533) uint8  packed fingerprints of the unique negatives
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.build_candidates import Tier
from src.fp import fps_packed

K = 16
PPM = 10.0


def main(seed=0):
    t = time.time()
    rng = np.random.default_rng(seed)
    fpz = np.load('data/interim/struct_fp.npz')
    keys = fpz['ik14']
    st = pd.read_parquet('data/interim/structures.parquet', columns=['inchikey14', 'mass']).set_index('inchikey14')
    mass = st.mass.reindex(keys).to_numpy()
    tier = Tier()
    lo = np.searchsorted(tier.mass, mass * (1 - PPM * 1e-6))
    hi = np.searchsorted(tier.mass, mass * (1 + PPM * 1e-6))
    picks = np.full((len(keys), K), -1, np.int64)
    for i in range(len(keys)):
        n = hi[i] - lo[i]
        if n <= 0 or not np.isfinite(mass[i]):
            continue
        cand = lo[i] + rng.choice(n, min(n, K + 4), replace=False)
        ik = tier.ik14[cand]
        ik = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in ik])
        cand = cand[ik != keys[i]][:K]
        picks[i, :len(cand)] = cand
        if i % 50000 == 0:
            print(f'  sampled {i:,}/{len(keys):,} {time.time() - t:.0f}s', flush=True)
    uniq, inv = np.unique(picks[picks >= 0], return_inverse=True)
    neg = np.full(picks.shape, -1, np.int32)
    neg[picks >= 0] = inv
    print(f'  {len(uniq):,} unique negatives; reading SMILES {time.time() - t:.0f}s', flush=True)
    smiles = []
    for a in uniq:   # tier rows are mass-sorted; uniq is sorted so reads are sequential
        o0, o1 = int(tier.off[a]), int(tier.off[a + 1]) if a + 1 < len(tier.off) else len(tier.smi)
        smiles.append(bytes(tier.smi[o0:o1]).decode())
    print(f'  fingerprints for {len(smiles):,} {time.time() - t:.0f}s', flush=True)
    fp = fps_packed(smiles, procs=10)
    np.savez('data/interim/hardneg.npz', ik14=keys, neg=neg, fp=fp)
    print(f'done: neg {neg.shape}, fp {fp.shape}, coverage {(neg >= 0).any(1).mean():.3f} {time.time() - t:.0f}s')


if __name__ == '__main__':
    main()
