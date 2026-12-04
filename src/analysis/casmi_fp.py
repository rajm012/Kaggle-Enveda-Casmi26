"""Re-implementation of the public FPNet candidate fingerprint (casmi chem.raw_fingerprint + fp_bits selection), so
FPNet logits can score arbitrary structures without executing the downloaded casmi code."""
import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator as G

BITS = np.load('data/external/dmitriigluzdov__casmi26-fold-safe-fpnet/fp_bits.npy', allow_pickle=False)
_GENS = [G.GetMorganGenerator(radius=2, fpSize=4096), G.GetMorganGenerator(radius=3, fpSize=4096),
         G.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=G.GetMorganFeatureAtomInvGen()),
         G.GetRDKitFPGenerator(fpSize=2048, maxPath=6), G.GetAtomPairGenerator(fpSize=2048),
         G.GetTopologicalTorsionGenerator(fpSize=2048)]


def fp(mol_or_smiles):
    m = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if m is None:
        return None
    parts = [g.GetFingerprintAsNumPy(m).astype(np.uint8) for g in _GENS]
    parts.append(np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.uint8))
    return np.concatenate(parts)[BITS].astype(np.float32)
