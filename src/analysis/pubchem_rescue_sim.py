"""Marginal value of a documentation-free PubChem-window rescue on top of the public pipeline's PubChem merge.

Panel: dmitriigluzdov NP panel benchmark (250 Enveda NP examples, 3 scenarios, 1.94M PubChem window candidates).
Scores: fold-safe FPNet (`fold0_full`, never trained on these molecules), used for BOTH baseline and rescue, so the
difference is a fair marginal estimate even though absolute numbers differ from the deployed (A+B) pipeline.

baseline  = main list top 25 + the pipeline's PubChem merge, approximated: PubChem list ranked by z(fpnet) + 0.25*pop
            (pop = log substances + log PubMed), inserted at slots 4/8/12/16/20, and its top proposal promoted to rank 1
            when S > 6 and pop >= 5; no insertion when the library match is >= 0.9 (merge_eval.py's rule).
rescue    = after that, insert the best PubChem candidate not already listed, ranked WITHOUT documentation
            (z(fpnet) + w_np * NP membership), at position P, if its score >= T and leads the next one by >= G.
variants  = 'famous' (as is) and 'obscured' (the truth's documentation set to its window median: hidden Enveda answers
            are far less documented than these examples, docs/log.md 2026-12-03).

python -m src.analysis.pubchem_rescue_sim   -> prints grid, writes data/val/pubchem_rescue_sim.csv
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

B = 'data/external/dmitriigluzdov__casmi26-natural-product-panel-benchmark/'
SCEN = {'reference_in_other_libraries': 'lib', 'structure_in_pool_no_reference': 'nospec',
        'structure_removed_from_pool': 'dbdrop'}
GENTLE = (4, 8, 12, 16, 20)
LIB_TAU = 0.9


def load():
    c = pd.read_parquet(B + 'pubchem_candidates.parquet',
                        columns=['molecule', 'connectivity', 'scorer_key', 'is_truth', 'in_pool', 'log_substances',
                                 'log_pubmed'])
    f = pd.read_parquet(B + 'panel_fpnet_scores.parquet', columns=['fold0_full'])
    s = pd.read_parquet(B + 'pubchem_signals.parquet', columns=['np_member', 'np', 'tier_row'])
    c['f'] = f.fold0_full.to_numpy(np.float64)
    c['np'] = s.np_member.to_numpy().astype(np.float64)
    c['lotus'] = (s.np.to_numpy().astype(np.int64) & 2) > 0
    tmass = np.load('data/external/dmitriigluzdov__casmi26-pubchem-popularity-prior/casmi26-pubchem-tier/pc_mass.npy',
                    mmap_mode='r')
    pnl = pd.read_parquet(B + 'panel.parquet', columns=['molecule', 'measured_neutral_mass'])
    meas = dict(zip(pnl.molecule.astype(str), pnl.measured_neutral_mass.astype(float)))
    c['dppm'] = (np.asarray(tmass[s.tier_row.to_numpy()], np.float64)
                 / c.molecule.astype(str).map(meas).to_numpy() - 1) * 1e6
    c['pop'] = (c.log_substances.astype(np.float64) + c.log_pubmed.astype(np.float64)).to_numpy()
    c['molecule'] = c.molecule.astype(str)
    c['ident'] = np.where(c.scorer_key.astype(str) != '', c.scorer_key.astype(str), c.connectivity.astype(str))
    c = c[np.isfinite(c.f)].drop(columns=['connectivity', 'scorer_key', 'log_substances', 'log_pubmed'])
    m = pd.read_parquet(B + 'main_candidates.parquet', columns=['scenario', 'molecule', 'rank', 'candidate_key', 'lib_max'])
    m['scenario'] = m.scenario.astype(str).map(SCEN)
    m['molecule'] = m.molecule.astype(str)
    base, libmax = {}, {}
    for (sc, mol), g in m.sort_values('rank').groupby(['scenario', 'molecule'], sort=False):
        base[sc, mol] = list(dict.fromkeys(g.candidate_key.astype(str)))[:25]
        libmax[sc, mol] = float(g.lib_max.iloc[0])
    return c, base, libmax


def windows(c, obscured, ppm=10.0):
    out = {}
    for mol, g in c[c.dppm.abs() <= ppm].groupby('molecule', sort=False):
        z = (g.f.to_numpy() - g.f.mean()) / (g.f.std() + 1e-9)
        pop = g['pop'].to_numpy().copy()
        truth = g.is_truth.to_numpy()
        if obscured:
            pop[truth] = np.median(pop)
        ident = np.where(truth, mol, g.ident.to_numpy())    # the truth is keyed by the molecule id, as in main lists
        out[mol] = dict(z=z, f=g.f.to_numpy(), pop=pop, np=g.np.to_numpy(), lotus=g.lotus.to_numpy(), ident=ident,
                        in_pool=g.in_pool.to_numpy(), truth=truth)
    return out


def ranked(w, score, excl, k=None):
    """Distinct identities by descending score, skipping excluded rows -> (keys, scores)."""
    order = np.argsort(-score, kind='stable')
    keys, scs, seen = [], [], set()
    for i in order:
        kk = w['ident'][i]
        if kk in seen:
            continue
        seen.add(kk)
        if excl[i]:
            continue
        keys.append(kk); scs.append(score[i])
        if k and len(keys) >= k:
            break
    return keys, scs


def merge(base, pc, slots, n=25):
    bk = set(base); pcs = [x for x in pc if x not in bk]; out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def rr(lst, key):
    return next((1.0 / (j + 1) for j, x in enumerate(lst[:25]) if x == key), 0.0)


def lotus_rescue(fin, w, excl, margin=2.0, gap=10.0, max_pos=8):
    """Emulated deployed LOTUS cell on a 3 ppm window: raw score must beat the list's 25th item by `margin`, lead the
    next unlisted LOTUS candidate by `gap`, and land within the first `max_pos` positions."""
    raw = dict(zip(w['ident'], w['f']))
    listed = set(fin)
    cand = w['lotus'] & ~excl & ~np.isin(w['ident'], list(listed))
    keys, scs = ranked(w, np.where(cand, w['f'], -np.inf), ~cand, 2)
    if not keys:
        return fin, False
    cur = np.array([raw.get(x, -np.inf) for x in fin])
    if len(fin) >= 25 and scs[0] <= cur[24] + margin:
        return fin, False
    if len(scs) > 1 and scs[0] - scs[1] < gap:
        return fin, False
    pos = int((cur > scs[0]).sum())
    if pos >= max_pos:
        return fin, False
    return (fin[:pos] + [keys[0]] + fin[pos:])[:25], True


def simulate(c, base, libmax, grid, ppms=(3.0, 5.0), with_lotus=True, boot=None):
    rows, per = [], {}
    for variant in ('famous', 'obscured'):
        W10 = windows(c, variant == 'obscured', 10.0)
        W3 = windows(c, variant == 'obscured', 3.0)
        Wp = {p: windows(c, variant == 'obscured', p) for p in ppms}
        for sc in ('lib', 'nospec', 'dbdrop'):
            mols = [m for (s_, m) in base if s_ == sc]
            prep = []
            for mol in mols:
                b = base[sc, mol]
                w = W10.get(mol)
                if w is None or libmax[sc, mol] >= LIB_TAU:
                    prep.append((mol, b)); continue
                excl = w['in_pool'] & ~w['truth'] if sc == 'dbdrop' else w['in_pool']
                pc, pcs = ranked(w, w['z'] + 0.25 * w['pop'], excl, 25)
                top_pop = float(w['pop'][np.flatnonzero(w['ident'] == pc[0])[0]]) if pc else 0.0
                fin = merge(b, pc, GENTLE)
                if pc and pcs[0] > 6 and top_pop >= 5:
                    fin = ([pc[0]] + [x for x in fin if x != pc[0]])[:25]
                if with_lotus and mol in W3:
                    w3 = W3[mol]
                    ex3 = w3['in_pool'] & ~w3['truth'] if sc == 'dbdrop' else w3['in_pool']
                    fin, _ = lotus_rescue(fin, w3, ex3)
                prep.append((mol, fin))
            base_rr = np.array([rr(fin, mol) for mol, fin in prep])
            for w_np, T, G, P, ppm in grid:
                vals, fired, good = [], 0, 0
                for mol, fin in prep:
                    w = Wp[ppm].get(mol)
                    if w is None or libmax[sc, mol] >= LIB_TAU:
                        vals.append(rr(fin, mol)); continue
                    excl = w['in_pool'] & ~w['truth'] if sc == 'dbdrop' else w['in_pool']
                    ex2 = excl | np.isin(w['ident'], fin)
                    keys, scs = ranked(w, w['z'] + w_np * w['np'], ex2, 2)
                    if keys and scs[0] >= T and (len(scs) < 2 or scs[0] - scs[1] >= G):
                        fired += 1; good += keys[0] == mol
                        fin = (fin[:P - 1] + [keys[0]] + fin[P - 1:])[:25]
                    vals.append(rr(fin, mol))
                v = np.array(vals)
                per[variant, sc, (w_np, T, G, P, ppm)] = v - base_rr
                rows.append(dict(variant=variant, scen=sc, w_np=w_np, T=T, G=G, P=P, ppm=ppm, base=base_rr.mean(),
                                 mrr=v.mean(), delta=v.mean() - base_rr.mean(), fired=fired, correct=good))
    return pd.DataFrame(rows), per


def ci(d, n=4000, seed=0):
    r = np.random.default_rng(seed)
    bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return np.quantile(bs, [0.025, 0.975])


if __name__ == '__main__':
    c, base, libmax = load()
    grid = list(itertools.product((0.5, 1.0, 1.5), (2.0, 2.5, 3.0, 3.5, 4.0), (0.25, 0.5, 0.75, 1.0), (2, 3), (3.0, 5.0)))
    d, per = simulate(c, base, libmax, grid)
    d.to_csv('data/val/pubchem_rescue_sim.csv', index=False)
    pd.set_option('display.width', 250)
    print('baseline = main list + pipeline PubChem merge + emulated LOTUS rescue (fold-safe FPNet):')
    print(d.drop_duplicates(['variant', 'scen'])[['variant', 'scen', 'base']].to_string(index=False))
    key = ['w_np', 'T', 'G', 'P', 'ppm']
    p = d.pivot_table(index=key, columns=['variant', 'scen'], values='delta')
    p.columns = [f'{v[:3]}_{s_}' for v, s_ in p.columns]
    p['worst_inpool'] = p[['fam_lib', 'fam_nospec', 'obs_lib', 'obs_nospec']].min(axis=1)
    f = d[(d.variant == 'obscured') & (d.scen == 'dbdrop')].set_index(key)[['fired', 'correct']]
    p = p.join(f.set_axis(['fired_obs_dbdrop', 'correct_obs_dbdrop'], axis=1))
    ok = p[p.worst_inpool >= -0.001].sort_values('obs_dbdrop', ascending=False)
    print('\nbest settings with in-pool loss <= 0.001 (deltas vs baseline):')
    print(ok.head(15).round(4).to_string())
    best = ok.index[0]
    print('\nchosen', dict(zip(key, best)))
    for v in ('famous', 'obscured'):
        for s_ in ('lib', 'nospec', 'dbdrop'):
            dd = per[v, s_, best]
            lo, hi = ci(dd)
            print(f'  {v:8s} {s_:7s} delta {dd.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  up {int((dd > 0).sum())} down {int((dd < 0).sum())}')
