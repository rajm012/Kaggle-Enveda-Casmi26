"""Chemistry helpers: adduct mass shifts, neutral-mass inference, canonical InChIKey14."""
from __future__ import annotations

from functools import lru_cache

PROTON = 1.007276
# precursor_mz = M + shift  (all test adducts are singly charged, single M)
ADDUCT_SHIFT = {
    '[M+H]+': PROTON,
    '[M+NH4]+': 18.033823,
    '[M-H2O+H]+': PROTON - 18.010565,
    '[M-2H2O+H]+': PROTON - 2 * 18.010565,
    '[M+Na]+': 22.989221,
    '[M+K]+': 38.963158,
    '[M-H]-': -PROTON,
    '[M-H2O-H]-': -PROTON - 18.010565,
    '[M+CH2O2-H]-': 46.005480 - PROTON,
    '[M+Cl]-': 34.969402,
}
TEST_ADDUCTS = list(ADDUCT_SHIFT)


def neutral_mass(precursor_mz: float, adduct: str) -> float | None:
    s = ADDUCT_SHIFT.get(adduct)
    return None if s is None else precursor_mz - s


_rd = None


def _rdkit():
    global _rd
    if _rd is None:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*')
        _rd = (Chem, Descriptors, rdMolStandardize.TautomerEnumerator())
    return _rd


def exact_mass(smiles: str) -> float | None:
    Chem, Descriptors, _ = _rdkit()
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else Descriptors.ExactMolWt(m)


@lru_cache(maxsize=1_000_000)
def canon_ik14(smiles: str) -> str | None:
    """Same canonicalisation as the official metric (stereo stripped, tautomer canonical, IK14)."""
    Chem, _, taut = _rdkit()
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None
