"""Formula annotation + fragment-explanation filter for candidate sets.

For every candidate we compute its molecular formula (RDKit), then score each distinct formula in a
molecule's window by how much of the molecule's MS/MS intensity can be explained by sub-formulas of
the precursor ion (formula + adduct atoms), with an RDBE sanity bound on each fragment. Wrong-formula
isomers (e.g. a CHNO candidate for a spectrum full of Cl-containing fragments, or a formula whose
fragments would need impossible H counts) score low and can be dropped before ranking.

python -m src.formula v2np v2f0          # writes data/val/{name}_formula.parquet
Adds per candidate (constant within a molecule's formula):
  formula   RDKit CalcMolFormula
  f_frag    fragment score: Gaussian(2 mDa)-weighted explained intensity minus decoy explanation rate,
            averaged over the molecule's spectra
  f_ok      formula is compatible with every observed adduct (e.g. [M-H2O+H]+ needs an O)
  f_score   f_frag - 0.03 * |precursor ppm error|   (-1 if not f_ok)
  f_rank    rank of the formula in its molecule by f_score (ties -> worst rank)
  f_gap     best f_score in the molecule - own
Written row-aligned to data/val/{name}_formula.parquet; load(name) joins it. keep_mask(c, ...) filters.
"""
from __future__ import annotations

import itertools
import os
import re
import sys
import time
import zlib
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ME = 0.000548579909
MASS = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'P': 30.97376163,
        'S': 31.97207100, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
        'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668,
        'As': 74.9215965}
# ion composition = neutral formula + delta
ADDUCT_DELTA = {
    '[M+H]+': {'H': 1}, '[M+NH4]+': {'N': 1, 'H': 4}, '[M-H2O+H]+': {'O': -1, 'H': -1},
    '[M-2H2O+H]+': {'O': -2, 'H': -3}, '[M+Na]+': {'Na': 1}, '[M+K]+': {'K': 1}, '[M-H]-': {'H': -1},
    '[M-H2O-H]-': {'O': -1, 'H': -3}, '[M+CH2O2-H]-': {'C': 1, 'H': 1, 'O': 2}, '[M+Cl]-': {'Cl': 1},
}
SIGMA = 0.002          # Da, fragment mass error scale
PPM_W = 0.03           # f_score penalty per ppm of precursor error
N_DECOY = 6
MAX_COMBOS = 400_000
_tok = re.compile(r'([A-Z][a-z]?)(\d*)')


# ----------------------------------------------------------------------------- formulas
def _formula_one(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smi)
    if m is None:
        m = Chem.MolFromSmiles(smi, sanitize=False)
        if m is None:
            return ''
        m.UpdatePropertyCache(strict=False)
    return CalcMolFormula(m)


def _formula_chunk(smiles):
    return [_formula_one(s) for s in smiles]


def formulas(smiles: list[str], procs=12) -> list[str]:
    chunks = [smiles[i:i + 20000] for i in range(0, len(smiles), 20000)]
    with Pool(procs) as p:
        return [f for part in p.imap(_formula_chunk, chunks) for f in part]


@lru_cache(maxsize=None)
def parse(formula: str) -> tuple:
    f = re.sub(r'[+-]\d*$', '', formula)
    c = {}
    for el, n in _tok.findall(f):
        c[el] = c.get(el, 0) + (int(n) if n else 1)
    return tuple(sorted(c.items()))


# ----------------------------------------------------------------------------- fragment explanation
@lru_cache(maxsize=200_000)
def _heavy_table(ion: tuple):
    """All heavy-atom sub-compositions of an ion: (masses, max H allowed by RDBE >= -1)."""
    c = dict(ion)
    els = [e for e in c if e != 'H' and c[e] > 0]
    if any(e not in MASS for e in els):
        return None
    ranges = [range(c[e] + 1) for e in els]
    if np.prod([len(r) for r in ranges], dtype=float) > MAX_COMBOS:
        return None
    grid = np.array(list(itertools.product(*ranges)), dtype=np.float64).reshape(-1, len(els))
    m = grid @ np.array([MASS[e] for e in els]) if els else np.zeros(1)
    col = {e: grid[:, i] if els else np.zeros(1) for i, e in enumerate(els)}
    z = np.zeros(len(m))
    tetra = col.get('C', z) + col.get('Si', z)
    tri = col.get('N', z) + col.get('P', z) + col.get('B', z) + col.get('As', z)
    hal = sum(col.get(e, z) for e in ('F', 'Cl', 'Br', 'I', 'Na', 'K'))
    hmax = np.minimum(2 * tetra + tri + 4 - hal, c.get('H', 0) + 1)
    return m, hmax


def best_errors(ion: dict, mz: np.ndarray, pos: bool):
    """Per peak: smallest |mass error| (Da) of any sub-formula of the ion within the H/RDBE bounds."""
    tab = _heavy_table(tuple(sorted((e, n) for e, n in ion.items() if n > 0)))
    if tab is None:
        return None
    hm, hmax = tab
    t = mz + (ME if pos else -ME)
    h = np.rint((t[:, None] - hm[None, :]) / MASS['H'])
    e = np.abs(t[:, None] - hm[None, :] - h * MASS['H'])
    return np.where((h >= 0) & (h <= hmax[None, :]), e, 9.0).min(1)


def ion_of(formula_counts: tuple, adduct: str):
    c = dict(formula_counts)
    for e, d in ADDUCT_DELTA.get(adduct, {}).items():
        c[e] = c.get(e, 0) + d
        if c[e] < 0:
            return None
    return c


def frag_score(formula_counts, spec):
    """spec = (adduct, prec, pos, mz, w, decoy_mz). Gaussian-weighted explained intensity minus the
    mean explanation rate of decoy peaks (real peaks from other spectra), which corrects for formulas
    that can explain almost anything. None if the adduct is impossible for this formula."""
    a, prec, pos, mz, w, dmz = spec
    ion = ion_of(formula_counts, a)
    if ion is None:
        return None
    if len(mz) == 0:
        return np.nan
    e = best_errors(ion, mz, pos)
    if e is None:
        return np.nan
    obs = (w * np.exp(-0.5 * (e / SIGMA) ** 2)).sum() / w.sum()
    de = best_errors(ion, dmz, pos) if len(dmz) else None
    dec = np.exp(-0.5 * (de / SIGMA) ** 2).mean() if de is not None else 0.0
    return obs - dec


# ----------------------------------------------------------------------------- per molecule
# Memory: the parent streams the candidate file one row group at a time and sends each worker only one
# molecule's unique SMILES and peak arrays (workers never load the spectrum store), so peak RSS stays at
# a few GB even for the 11.75M-row v2f0 set. Output is a row-aligned side file {name}_formula.parquet.
OUT_SCHEMA = pa.schema([('formula', pa.string()), ('f_frag', pa.float32()), ('f_ok', pa.bool_()),
                        ('f_score', pa.float32()), ('f_rank', pa.int32()), ('f_gap', pa.float32())])


def _score_molecule(args):
    """One molecule: unique SMILES (+ their dppm) and its spectra -> per-SMILES formula columns."""
    smiles, dppm, S = args
    forms = _formula_chunk(smiles)
    fdp = {}
    for f, dp in zip(forms, dppm):
        if f and f not in fdp:
            fdp[f] = dp
    sc = {}
    for f, dp in fdp.items():
        vals = [frag_score(parse(f), s) for s in S]
        ok = all(v is not None for v in vals)
        vals = [v for v in vals if v is not None and v == v]
        frag = float(np.mean(vals)) if (ok and vals) else (0.0 if ok else -1.0)
        sc[f] = (frag, ok, frag - PPM_W * abs(dp) if ok else -1.0)
    best = max((v[2] for v in sc.values()), default=0.0)
    order = sorted(v[2] for v in sc.values())
    rank = {f: len(order) - int(np.searchsorted(order, v[2], 'left')) for f, v in sc.items()}  # ties -> worst
    return [(f, *sc[f], rank[f], best - sc[f][2]) if f in sc else ('', -1.0, False, -1.0, 9999, 9.0)
            for f in forms]


def _molecule_specs(g, mz_all, it_all, off, decoy_rows, mid):
    rng = np.random.default_rng(zlib.crc32(mid.encode()))
    S = []
    for r, a, p, pos in zip(g.row, g.adduct, g.precursor_mz, g.ionization_mode.eq('positive')):
        def peaks(x):
            m = mz_all[off[x]:off[x + 1]]
            k = m < p - 1.5
            return m[k], it_all[off[x]:off[x + 1]][k].astype(np.float64) ** 2  # stored sqrt -> raw
        mz, w = peaks(r)
        dr = rng.choice(decoy_rows[decoy_rows != r], N_DECOY, replace=False)
        dmz = np.concatenate([peaks(x)[0] for x in dr])[:120]
        S.append((a, p, pos, mz, w, dmz))
    return S


def annotate(name, spec_path='data/interim/train_spec.npz', procs=12):
    t = time.time()
    q = pd.read_parquet(f'data/val/{name}_queries.parquet')
    qg = dict(tuple(q.groupby('molecule_id')))
    d = np.load(spec_path)
    mz_all, it_all, off = d['mz'], d['inten'], d['offsets']
    decoy_rows = q.row.to_numpy()
    pf = pq.ParquetFile(f'data/val/{name}_cands.parquet')
    out_path = f'data/val/{name}_formula.parquet'
    writer = pq.ParquetWriter(out_path + '.tmp', OUT_SCHEMA)
    carry, seen, n = None, set(), 0
    with Pool(procs) as pool:
        def flush(df):
            mids = df.molecule_id.to_numpy()
            cut = np.flatnonzero(mids[1:] != mids[:-1]) + 1
            bounds = list(zip(np.r_[0, cut], np.r_[cut, len(df)]))
            jobs, metas = [], []
            for a, b in bounds:
                mid = mids[a]
                assert mid not in seen, f'molecule {mid} is not contiguous in the candidate file'
                seen.add(mid)
                sub = df.iloc[a:b]
                u = sub.drop_duplicates('smiles')
                jobs.append((u.smiles.tolist(), u.dppm.tolist(),
                             _molecule_specs(qg[mid], mz_all, it_all, off, decoy_rows, mid)))
                metas.append((sub.smiles.to_numpy(), u.smiles.to_numpy()))
            for (rows_smi, u_smi), res in zip(metas, pool.imap(_score_molecule, jobs)):
                cols = list(zip(*res))
                pos = pd.Index(u_smi).get_indexer(rows_smi)
                writer.write_table(pa.table({k: pa.array(np.asarray(v)[pos].tolist() if k == 'formula'
                                                         else np.asarray(v)[pos], type=OUT_SCHEMA.field(k).type)
                                             for k, v in zip(OUT_SCHEMA.names, cols)}, schema=OUT_SCHEMA))
        for gi in range(pf.num_row_groups):
            df = pf.read_row_group(gi, columns=['molecule_id', 'smiles', 'dppm']).to_pandas()
            if carry is not None:
                df = pd.concat([carry, df], ignore_index=True)
            last = df.molecule_id.iloc[-1]
            tail = df.molecule_id.eq(last).to_numpy()
            carry = df[tail].reset_index(drop=True) if gi < pf.num_row_groups - 1 else None
            done = df[~tail] if carry is not None else df
            if len(done):
                flush(done.reset_index(drop=True))
            n += len(done)
            print(f'  {name}: row group {gi + 1}/{pf.num_row_groups}, {n:,} rows, {len(seen)} molecules, '
                  f'{time.time()-t:.0f}s', flush=True)
    writer.close()
    assert pq.ParquetFile(out_path + '.tmp').metadata.num_rows == pf.metadata.num_rows
    os.replace(out_path + '.tmp', out_path)
    print(f'  {name}: wrote {out_path} {time.time()-t:.0f}s', flush=True)


def load(name, columns=None):
    """Candidates joined (row-aligned) with their formula columns, if computed."""
    c = pd.read_parquet(f'data/val/{name}_cands.parquet', columns=columns)
    fp = f'data/val/{name}_formula.parquet'
    if os.path.exists(fp):
        f = pd.read_parquet(fp)
        assert len(f) == len(c)
        c = pd.concat([c, f], axis=1)
    return c


REPORT_COLS = ['molecule_id', 'is_answer', 'pc_lsid', 'pc_lpmid', 'pc_np', 'pc_lsynonyms',
               'pc_lotus_refs', 'src_coconut', 'src_lotus']


def keep_mask(c, top=None, gap=None):
    m = c.f_ok.to_numpy().copy()
    if top is not None:
        m &= c.f_rank.to_numpy() <= top
    if gap is not None:
        m &= c.f_gap.to_numpy() <= gap
    return m


def report(c, name):
    from src.eval_v2 import add_priors, mrr_from_scores
    c = add_priors(c)
    nf = c.groupby('molecule_id').formula.nunique()
    a = c[c.is_answer].drop_duplicates('molecule_id')
    nm = c.molecule_id.nunique()
    print(f'== {name}: {nm} molecules, formulas/molecule median {nf.median():.0f} p90 {nf.quantile(.9):.0f}; '
          f'answer formula f_ok {a.f_ok.mean():.3f}')
    print('   answer formula rank: ' + '  '.join(f'<={k}: {(a.f_rank <= k).sum() / nm:.3f}' for k in (1, 3, 5, 10, 20)))
    base = mrr_from_scores(c, 'pop_np')[0]
    print(f'   pop_np unfiltered MRR {base:.4f}')
    for label, kw in [('f_ok', {}), *[(f'top{k}', {'top': k}) for k in (3, 5, 10, 20)],
                      *[(f'gap<={g}', {'gap': g}) for g in (0.1, 0.2, 0.3)]]:
        m = keep_mask(c, **kw)
        cov = c[m & c.is_answer].molecule_id.nunique() / nm
        c['_s'] = np.where(m, c.pop_np, -1e9)
        print(f'   keep {label:8s} cands {m.mean():.3f}  answer coverage {cov:.3f}  pop_np MRR {mrr_from_scores(c, "_s")[0]:.4f}')
    for beta in (1, 2, 4, 8):
        c['_s'] = c.pop_np + beta * c.f_score
        print(f'   soft: pop_np + {beta}*f_score  MRR {mrr_from_scores(c, "_s")[0]:.4f}')


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['v2np']:
        annotate(nm)
        report(load(nm, columns=REPORT_COLS), nm)
