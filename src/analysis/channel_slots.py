"""Which PubChem-channel proposals reach the final list, for answers outside the candidate pool?

The frozen pipeline inserts the top PubChem-only proposals (ordered by S = z + 0.15*prior) at ranks 2/4/6/8/10 and
promotes the leader to rank 1 when S > 6 and pop >= 5. Tuned on famous panel answers (truth popularity percentile
0.997). Here: held-out natural products (fold-safe FPNet never trained on them) in their full PubChem window, with
the answer's own NP/LOTUS flags zeroed, as a stand-in for hidden answers that are in PubChem but not in any NP
catalogue (catalogued NPs are 99.4% in the pool, so the channel never proposes them).
Compares the current ordering with hybrids that give some slots to the spectrum-only (z) order.

python -m src.analysis.channel_slots
"""
import numpy as np
import pandas as pd

D = 'data/eval_obscure/obscure_eval'
SLOTS = (2, 4, 6, 8, 10)


def main():
    c = pd.read_parquet(f'{D}/candidates.parquet')
    m = pd.read_parquet(f'{D}/molecules.parquet').set_index('molecule')
    g = c.groupby('molecule').score
    c['z'] = (c.score - g.transform('mean')) / (g.transform('std') + 1e-6)
    c['pop'] = c.lsid.astype(float) + c.lpmid.astype(float)
    for scen in ('answer flags kept', 'answer NP/LOTUS flags zeroed'):
        d = c.copy()
        if scen.endswith('zeroed'):
            d.loc[d.truth, ['np', 'lotus_refs']] = 0
        prior = d['pop'] + 1.0 * (d.np > 0) + 0.5 * np.log1p(d.lotus_refs.astype(float)) + 0.5 * d.lsyn.astype(float)
        d['S'] = d.z + 0.15 * prior
        res = []
        for mol, w in d.groupby('molecule'):
            s_order = w.sort_values('S', ascending=False)
            z_order = w.sort_values('z', ascending=False)
            lead = s_order.iloc[0]
            promote = lead.S > 6 and lead['pop'] >= 5
            out = dict(stratum=m.stratum[mol], promoted_truth=bool(promote and lead.truth))
            for name, mix in (('S x5 (current)', 'SSSSS'), ('S,z,S,z,S', 'SzSzS'), ('S,S,S,z,z', 'SSSzz'),
                              ('z,S,z,S,z', 'zSzSz'), ('z x5', 'zzzzz')):
                si, zi, got = iter(s_order.itertuples()), iter(z_order.itertuples()), []
                seen = set()
                for k in mix:
                    it = si if k == 'S' else zi
                    for r in it:
                        if r.ik14 not in seen:
                            seen.add(r.ik14); got.append(r.truth); break
                rr = 0.0
                if promote and lead.truth:
                    rr = 1.0
                elif True in got:
                    rr = 1 / SLOTS[got.index(True)]
                out[name] = rr
            res.append(out)
        t = pd.DataFrame(res)
        cols = [k for k in t.columns if k not in ('stratum', 'promoted_truth')]
        print(f'\n{scen}: mean slot RR of the answer (promotion -> 1, slot k -> 1/k)')
        print(t.groupby('stratum')[cols].mean().round(3).to_string())
        print('all', t[cols].mean().round(3).to_dict(), '| promoted truth', round(t.promoted_truth.mean(), 3))


if __name__ == '__main__':
    main()
