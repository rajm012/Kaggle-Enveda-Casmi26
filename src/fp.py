"""Structure fingerprints used as the spectrum->structure model target: Morgan r2 (4096 bits) + MACCS (167).

python -m src.fp   -> data/interim/struct_fp.npz (ik14, packed bits) for all train structures
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

NBITS_MORGAN = 4096
NBITS = NBITS_MORGAN + 167

_gen = None


def _init():
    global _gen
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    _gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS_MORGAN)


def fp_bits(smiles: str) -> np.ndarray:
    """Unpacked uint8 vector of length NBITS (all zeros if unparsable)."""
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    if _gen is None:
        _init()
    out = np.zeros(NBITS, np.uint8)
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return out
    out[:NBITS_MORGAN] = _gen.GetFingerprintAsNumPy(m).astype(np.uint8)
    mk = MACCSkeys.GenMACCSKeys(m)
    out[NBITS_MORGAN + np.array(list(mk.GetOnBits()), dtype=int)] = 1
    return out


def _packed(smiles):
    return np.packbits(fp_bits(smiles))


def _packed_chunk(smiles):
    return np.stack([_packed(s) for s in smiles]) if smiles else np.zeros((0, (NBITS + 7) // 8), np.uint8)


def fps_packed(smiles_list, procs=12, chunksize=20000):
    """Packed fingerprints (n, 533) uint8, filled chunk by chunk into one preallocated array (memory-flat)."""
    out = np.zeros((len(smiles_list), (NBITS + 7) // 8), np.uint8)
    chunks = [(i, smiles_list[i:i + chunksize]) for i in range(0, len(smiles_list), chunksize)]
    with Pool(procs, initializer=_init) as p:
        for (i, c), arr in zip(chunks, p.imap(_packed_chunk, [c for _, c in chunks])):
            out[i:i + len(c)] = arr
    return out


if __name__ == '__main__':
    import time

    import pandas as pd
    st = pd.read_parquet('data/interim/structures.parquet')
    t = time.time()
    P = fps_packed(st.smiles.tolist())
    np.savez('data/interim/struct_fp.npz', ik14=st.inchikey14.to_numpy().astype('U14'), fp=P)
    print('fps', P.shape, f'{time.time()-t:.0f}s', 'mean bits on', np.unpackbits(P[:2000], axis=1).sum(1).mean())
