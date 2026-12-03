"""Robust documentation-prior forms on the NP panel PubChem windows (see panel_priors.py).

Scores each form on documented answers, on the same answers with the truth's documentation set to its window
median ("obscured"), and on their 50/50 mixture; the hidden set is some unknown mix of the two.
python -m src.analysis.panel_robust
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.panel_priors import load, mrr


def main():
    c = load()
    med = c.groupby('molecule')['pop'].transform('median')
    obs = c.assign(pop=np.where(c['truth'], med, c['pop']))
    forms = {
        'pipeline-like  z+0.15pop+1.0np': lambda d: d['z'] + 0.15 * d['pop'] + 1.0 * d['np'],
        'doc-free       z+0.5plant+0.5np': lambda d: d['z'] + 0.5 * d['plant'] + 0.5 * d['np'],
        'doc-free strong z+1plant+1np': lambda d: d['z'] + 1.0 * d['plant'] + 1.0 * d['np'],
    }
    for cap in (1.0, 2.0, 3.0):
        for lam in (0.15, 0.3):
            forms[f'capped pop<= {cap} lam {lam} +plant+np'] = (
                lambda d, cap=cap, lam=lam: d['z'] + lam * np.minimum(d['pop'], cap) + 0.5 * d['plant'] + 0.5 * d['np'])
    for lam in (0.05, 0.1):
        forms[f'tiny doc lam {lam} +plant+np'] = lambda d, lam=lam: d['z'] + lam * d['pop'] + 0.5 * d['plant'] + 0.5 * d['np']
    # doc prior only among NP-flagged candidates (documentation as tie-break inside the natural-product subset)
    for lam in (0.1, 0.2):
        forms[f'doc only inside NP set lam {lam}'] = (
            lambda d, lam=lam: d['z'] + 0.5 * d['plant'] + 0.5 * d['np'] + lam * d['pop'] * d['np'])
    rows = []
    for name, f in forms.items():
        a, a1 = mrr(c, f(c))
        b, b1 = mrr(obs, f(obs))
        rows.append(dict(form=name, documented=round(a, 3), obscured=round(b, 3), mix50=round((a + b) / 2, 3),
                         top1_doc=round(a1, 3), top1_obs=round(b1, 3)))
    print(pd.DataFrame(rows).sort_values('mix50', ascending=False).to_string(index=False))


if __name__ == '__main__':
    main()
