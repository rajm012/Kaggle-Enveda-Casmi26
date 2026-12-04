"""Ceiling of a site-exhaustive one-step (and two-step) structure editor on the molecules the pipeline misses.

For each Enveda example missed in the structure_removed_from_pool scenario (data/val/missing_anatomy.parquet), take
its nearest other pool structure (an oracle neighbour: the upper bound of a neighbour-based generator) and enumerate
every placement of simple edits:  +O (OH on any C-H / N-H), -O (drop any OH / =O / ether O kept out),
+CH2 (methyl on any X-H), -CH2 (drop any methyl), +-H2 (saturate / desaturate any non-aromatic C-C bond),
and two-step combinations. Reports whether the answer's InChIKey-14 appears and how many distinct products compete.

python -m src.analysis.edit_recover
"""
from __future__ import annotations

import itertools

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def _fix(rw):
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def add_atom(mol, sym):
    out = []
    for a in mol.GetAtoms():
        if a.GetTotalNumHs() > 0 and a.GetSymbol() in ('C', 'N', 'O') and not (sym == 'O' and a.GetSymbol() == 'O'):
            rw = Chem.RWMol(mol)
            i = rw.AddAtom(Chem.Atom(sym))
            rw.AddBond(a.GetIdx(), i, Chem.BondType.SINGLE)
            rw.GetAtomWithIdx(a.GetIdx()).SetNoImplicit(False); rw.GetAtomWithIdx(a.GetIdx()).SetNumExplicitHs(0)
            m = _fix(rw)
            if m is not None:
                out.append(m)
    return out


def drop_terminal(mol, sym):
    """Remove a terminal heavy atom of element sym (OH, =O, CH3)."""
    out = []
    for a in mol.GetAtoms():
        if a.GetSymbol() == sym and a.GetDegree() == 1 and not a.GetIsAromatic():
            if sym == 'C' and a.GetTotalNumHs() != 3:
                continue
            rw = Chem.RWMol(mol)
            nb = a.GetNeighbors()[0].GetIdx()
            rw.RemoveAtom(a.GetIdx())
            rw.GetAtomWithIdx(nb if nb < a.GetIdx() else nb - 1).SetNumExplicitHs(0)
            m = _fix(rw)
            if m is not None:
                out.append(m)
    return out


def bond_order(mol, up):
    out = []
    for b in mol.GetBonds():
        if b.GetIsAromatic() or b.GetBeginAtom().GetSymbol() != 'C' or b.GetEndAtom().GetSymbol() != 'C':
            continue
        if up and b.GetBondType() == Chem.BondType.SINGLE and b.GetBeginAtom().GetTotalNumHs() and b.GetEndAtom().GetTotalNumHs():
            new = Chem.BondType.DOUBLE
        elif not up and b.GetBondType() == Chem.BondType.DOUBLE:
            new = Chem.BondType.SINGLE
        else:
            continue
        rw = Chem.RWMol(mol)
        rw.GetBondWithIdx(b.GetIdx()).SetBondType(new)
        for at in (b.GetBeginAtomIdx(), b.GetEndAtomIdx()):
            rw.GetAtomWithIdx(at).SetNumExplicitHs(0); rw.GetAtomWithIdx(at).SetNoImplicit(False)
        m = _fix(rw)
        if m is not None:
            out.append(m)
    return out


EDITS = {
    '+O': lambda m: add_atom(m, 'O'), '-O': lambda m: drop_terminal(m, 'O'),
    '+CH2': lambda m: add_atom(m, 'C'), '-CH2': lambda m: drop_terminal(m, 'C'),
    '-H2': lambda m: bond_order(m, True), '+H2': lambda m: bond_order(m, False),
}
INVERSE = {'+O': '-O', '-O': '+O', '+CH2': '-CH2', '-CH2': '+CH2', '-H2': '+H2', '+H2': '-H2'}


def key(m):
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def products(smiles, max_steps=2):
    mol = Chem.MolFromSmiles(smiles)
    level = {key(mol): mol}
    seen = {}
    for step in range(1, max_steps + 1):
        nxt = {}
        for m in level.values():
            for name, f in EDITS.items():
                for p in f(m):
                    k = key(p)
                    if k and k not in seen and k not in nxt:
                        nxt[k] = p
        for k in nxt:
            seen.setdefault(k, step)
        level = nxt
        if len(level) > 4000:               # cap the two-step blow-up on very large molecules
            level = dict(itertools.islice(level.items(), 4000))
    return seen


def main():
    d = pd.read_parquet('data/val/missing_anatomy.parquet')
    miss = d[~d.recovered].copy()
    res = []
    for r in miss.itertuples():
        p = products(r.nn_smiles)
        step = p.get(r.molecule)
        res.append(dict(molecule=r.molecule, nn_sim=r.nn_sim, delta=r.nn_delta, step=step,
                        n1=sum(v == 1 for v in p.values()), n2=len(p)))
    t = pd.DataFrame(res)
    t.to_parquet('data/val/edit_recover.parquet', index=False)
    t['bin'] = pd.cut(t.nn_sim, [-1, 0.55, 0.7, 0.85, 1.0])
    print(f'{len(t)} missed molecules; recoverable from the nearest pool neighbour by an exhaustive editor:')
    print(f'  1 step: {(t.step == 1).sum()}   within 2 steps: {t.step.notna().sum()}')
    print(t.groupby('bin', observed=True).agg(n=('molecule', 'size'), one=('step', lambda s: (s == 1).sum()),
                                              two=('step', lambda s: s.notna().sum()),
                                              med_products_1=('n1', 'median'), med_products_2=('n2', 'median')).to_string())
    print('\nby formula delta (top):')
    t['ok'] = t.step.notna()
    print(t.groupby('delta').agg(n=('ok', 'size'), recovered=('ok', 'sum')).sort_values('n', ascending=False).head(15).to_string())


if __name__ == '__main__':
    main()
