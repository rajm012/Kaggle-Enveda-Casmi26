"""Does a polarity-aware precursor-mass prior re-order the public main lists usefully? (NP panel, all scenarios)

ppm = (candidate exact mass - measured neutral mass) / measured * 1e6. timsTOF reads high by ~+2.1 ppm in positive
and ~+0.6 ppm in negative mode, so the truth sits near -2.1 / -0.6. Score = -ln(rank) - w * pen(|ppm - centre|),
pen = 0 inside FREE ppm, linear to 1 at FULL ppm (the pipeline's form: centre -1.5, free 3, full 8, w 0.15).
python -m src.analysis.mass_prior
"""
import re

import numpy as np
import pandas as pd

M = 'data/external/dmitriigluzdov__casmi26-natural-product-panel-benchmark/main_candidates.parquet'
P = 'data/external/dmitriigluzdov__casmi26-fold-safe-fpnet/panel.parquet'
MASS = dict(C=12.0, H=1.00782503223, N=14.00307400443, O=15.99491461957, S=31.9720711744, P=30.97376199842,
            F=18.99840316273, Cl=34.968852682, Br=78.9183376, I=126.9044719, Si=27.976926535, Na=22.98976928, K=38.9637064)


def fmass(f):
    parts = re.findall(r'([A-Z][a-z]?)(\d*)', f or '')
    try:
        return sum(MASS[e] * int(n or 1) for e, n in parts) if parts else np.nan
    except KeyError:
        return np.nan


def pen(dev, free, full):
    return np.clip((np.abs(dev) - free) / (full - free), 0, 1)


def mrr(d, s):
    d = d.assign(s=s).sort_values(['scenario', 'molecule', 's'], ascending=[True, True, False])
    d['r'] = d.groupby(['scenario', 'molecule']).cumcount() + 1
    t = d[d.is_truth].groupby(['scenario', 'molecule']).r.min()
    n = d.groupby('scenario').molecule.nunique()
    return ((1 / t[t <= 25]).groupby(level=0).sum() / n).round(4)


def main():
    m = pd.read_parquet(M, columns=['scenario', 'molecule', 'rank', 'formula', 'is_truth'])
    m['scenario'] = m.scenario.astype(str); m['molecule'] = m.molecule.astype(str)
    p = pd.read_parquet(P, columns=['molecule', 'measured_neutral_mass', 'modes'])
    m = m.merge(p, on='molecule')
    m = m[m['rank'] <= 25].copy()
    m['ppm'] = (m.formula.map(fmass) - m.measured_neutral_mass) / m.measured_neutral_mass * 1e6
    m['pos'] = m.modes.str.contains('positive') & ~m.modes.str.contains('negative')
    m['neg'] = m.modes.str.contains('negative') & ~m.modes.str.contains('positive')
    t = m[m.is_truth]
    print('truth ppm (exact - measured): median pos-only %.2f, neg-only %.2f, mixed %.2f' % (
        t[t.pos].ppm.median(), t[t.neg].ppm.median(), t[~t.pos & ~t.neg].ppm.median()))
    diff = m.groupby(['scenario', 'molecule']).formula.transform(lambda s: s.nunique())
    print('lists with >1 formula in top 25: %.2f; candidates off by > 5 ppm: %.3f' % ((diff > 1).mean(), (m.ppm.abs() > 5).mean()))
    base = -np.log(m['rank'])
    rows = {'base (list order)': mrr(m, base)}
    centre_pol = np.where(m.pos, -2.1, np.where(m.neg, -0.6, -1.5))
    for w in (0.15, 0.5, 1.0):
        rows[f'global -1.5, free3 full8, w{w}'] = mrr(m, base - w * pen(m.ppm + 1.5, 3, 8))
        rows[f'per-polarity, free3 full8, w{w}'] = mrr(m, base - w * pen(m.ppm - centre_pol, 3, 8))
        rows[f'per-polarity, free2 full5, w{w}'] = mrr(m, base - w * pen(m.ppm - centre_pol, 2, 5))
    print(pd.DataFrame(rows).T.to_string())


if __name__ == '__main__':
    main()
