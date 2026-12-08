"""Evaluate DreaMS-GINE candidate scores and fusion on the replay lists."""
from __future__ import annotations

import json
import math
import random
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
W = "data/replay/work_0517"


def z(vals):
    xs = [v for v in vals if v is not None and math.isfinite(v)]
    if len(xs) < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
    if not sd > 0:
        return [0.0] * len(vals)
    return [((v - mu) / sd) if v is not None and math.isfinite(v) else 0.0 for v in vals]


def rerank(L, fms, signals, lams, keep1=True, top_n=25):
    start = 1 if keep1 and len(L) > 2 else 0
    idx_all = list(range(start, min(top_n, len(L))))
    base = {i: 1.0 / (i + 1) for i in idx_all}
    order = list(range(len(L)))
    groups = {}
    for i in idx_all:
        groups.setdefault(fms[i], []).append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        cols = [[signals.get(i) for i in idx] for signals in signals]
        if not any(sum(v is not None for v in c) >= 2 for c in cols):
            continue
        fused = z([base[i] for i in idx])
        for c, lam in zip(cols, lams):
            if sum(v is not None for v in c) >= 2:
                fused = [a + lam * b for a, b in zip(fused, z(c))]
        fused = [round(x / 1e-9) for x in fused]
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return [L[i] for i in order]


def main():
    ans = pd.read_csv("data/replay/answers.csv", dtype=str)
    ik_cache = json.load(open("data/val/ik14_cache.json"))
    truth = {m: ik_cache[s] for m, s in zip(ans.molecule_id, ans.normalized_smiles)}

    sub = pd.read_csv(f"{W}/submission_pre_icegl2.csv", dtype=str, keep_default_na=False)
    base = {m: [t for t in x.split(";") if t][:25] for m, x in zip(sub.molecule_id, sub.iloc[:, 1])}
    eng = json.load(open(f"{W}/eng_lists.json"))
    cands = {}
    for m in ans.molecule_id:
        xs = base.get(m, []) + list(eng.get(m, {}).get("smiles", []))
        cands[m] = list(dict.fromkeys(t for t in xs if t))

    feat = pd.read_parquet(f"{W}/dreams_gine_features.parquet")
    by_mid = {m: g for m, g in feat.groupby("molecule_id")}
    fc = {}

    def fm(s):
        if s not in fc:
            mol = Chem.MolFromSmiles(s)
            fc[s] = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
        return fc[s]

    # Per-molecule candidate records in the pipeline's original order.
    recs = {}
    for m in ans.molecule_id:
        g = by_mid.get(m)
        if g is None:
            continue
        vals = g.set_index("smiles").to_dict("index")
        L = [s for s in cands[m] if s in vals]
        recs[m] = dict(L=L, fms=[fm(s) for s in L],
                       cos=np.array([vals[s]["dreams_cos"] for s in L], dtype=float),
                       comb=np.array([vals[s]["dreams_comb"] for s in L], dtype=float))

    def rank_of(m, L):
        for i, s in enumerate(L):
            if ik_cache.get(s) == truth[m]:
                return i + 1
        return None

    def mrr(Ls):
        return float(np.mean([1.0 / r if r and r <= 25 else 0.0 for r in Ls]))

    # Standalone rankers.
    rows = []
    for score_name in ("cos", "comb"):
        rr = []
        for m, d in recs.items():
            order = np.argsort(-d[score_name], kind="stable")
            rr.append(rank_of(m, [d["L"][i] for i in order[:25]]))
        rows.append(dict(method=f"dreams_{score_name}", mrr=mrr(rr), r1=sum(r == 1 for r in rr), coverage=sum(r is not None for r in rr)))
    rr = [rank_of(m, base[m]) for m in ans.molecule_id]
    rows.append(dict(method="base", mrr=mrr(rr), r1=sum(r == 1 for r in rr), coverage=sum(r is not None for r in rr)))

    # Fusion on the same candidate order, retaining only top 25.
    for score_name in ("cos", "comb"):
        for lam in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
            for keep1 in (True, False):
                rr2 = []
                moved = 0
                for m, d in recs.items():
                    L = d["L"][:25]
                    sig = {i: float(d[score_name][i]) for i in range(len(L))}
                    out = rerank(L, d["fms"][:25], [sig], [lam], keep1=keep1)
                    rr2.append(rank_of(m, out))
                    moved += out[0] != L[0]
                rows.append(dict(method=f"fuse_{score_name}", lam=lam, keep1=keep1,
                                 mrr=mrr(rr2), r1=sum(r == 1 for r in rr2), moved_r1=moved,
                                 coverage=sum(r is not None for r in rr2)))
    df = pd.DataFrame(rows)
    df.to_csv("data/val/dreams_gine_eval.csv", index=False)
    print(df.to_string(index=False))

    # DreaMS-only recovery of candidates outside the base top 25.
    extra = []
    for m, d in recs.items():
        b = set(base[m])
        outside = [(float(d["comb"][i]), s, d["L"][i]) for i, s in enumerate(d["L"]) if s not in b]
        inside_rank = rank_of(m, base[m])
        if inside_rank is None and outside:
            outside.sort(reverse=True)
            extra.append((m, outside[0][0], outside[0][1], truth[m]))
    print(f"\nbase misses={sum(rank_of(m, base[m]) is None for m in ans.molecule_id)} "
          f"base_misses_with_dreams_candidate={len(extra)}")
    for e in extra[:30]:
        ok = ik_cache.get(e[2]) == e[3]
        print("extra", e[0], f"score={e[1]:.4f}", "CORRECT" if ok else "wrong")


if __name__ == "__main__":
    main()
