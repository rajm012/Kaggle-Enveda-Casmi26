"""Score submission CSVs from a local replay run with the official metric.

python -m src.score_replay data/replay/work_0517/submission.csv [more.csv ...] [--answers data/replay/answers.csv]
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.metric import score


def mrr(sub_path, answers):
    sol = pd.DataFrame({'molecule_id': answers.molecule_id, 'smiles': answers.normalized_smiles, 'Usage': 'Public'})
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    sub = sol[['molecule_id']].merge(sub, on='molecule_id', how='left').fillna({'smiles': 'C'})
    return score(sol, sub, 'molecule_id')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('subs', nargs='+')
    ap.add_argument('--answers', default='data/replay/answers.csv')
    a = ap.parse_args()
    ans = pd.read_csv(a.answers, dtype=str)
    for s in a.subs:
        print(f'{mrr(s, ans):.4f}  {s}')
