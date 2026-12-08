"""De novo v3 probe on the 99 NP-panel answers that are absent from the public pool.

Remote-only, inference-only diagnostic. It does not write a competition submission. For each
missing-answer panel molecule it samples SMILES from heliosli/casmi26-denovo-v3 conditioned on
the cached fold-safe FPNet logits and the known panel formula, filters to the answer's heavy-atom
composition, canonicalizes with the competition's tautomer/InChIKey14 rule, and reports whether
the answer is recovered and where the decoder likelihood would place it.
"""
from __future__ import annotations

import glob
import importlib
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
WORK = Path('/kaggle/working')
WORK.mkdir(parents=True, exist_ok=True)
INPUT = Path('/kaggle/input')
N_SAMPLES = int(os.environ.get('N_SAMPLES', '128'))
TEMP = float(os.environ.get('TEMP', '0.9'))
BUDGET_S = float(os.environ.get('BUDGET_S', str(7.0 * 3600)))
LIMIT = int(os.environ.get('LIMIT', '0'))


def find(pattern: str) -> str | None:
    hits = sorted(glob.glob(str(INPUT / '**' / pattern), recursive=True), key=len)
    return hits[0] if hits else None


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# RDKit is pinned to the metric version; install from the attached offline wheel if needed.
wheel_dir = None
for p in INPUT.rglob('rdkit-2026.3.3*.whl'):
    wheel_dir = str(p.parent)
    break
try:
    import rdkit
    log(f'rdkit already present: {rdkit.__version__}')
    if rdkit.__version__ != '2026.03.3' and wheel_dir:
        log('reinstalling pinned rdkit from attached wheel')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                        f'--find-links={wheel_dir}', 'rdkit==2026.3.3'], check=True)
        importlib.invalidate_caches()
except ImportError:
    if not wheel_dir:
        raise RuntimeError('RDKit missing and no rdkit-2026.3.3 wheel attached')
    log(f'installing pinned rdkit from {wheel_dir}')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                    f'--find-links={wheel_dir}', 'rdkit==2026.3.3'], check=True)
    importlib.invalidate_caches()

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TAUT = rdMolStandardize.TautomerEnumerator()

import torch

panel_logits_path = find('panel_logits.npz')
panel_formula_path = find('panel_truth_formula.parquet')
main_candidates_path = find('main_candidates.parquet')
model_code_path = find('denovo_model.py')
model_path = find('denovo_v3.pt')
zstats_path = find('denovo_zstats.npz')
required = dict(panel_logits=panel_logits_path, panel_formula=panel_formula_path,
                main_candidates=main_candidates_path, model_code=model_code_path,
                model=model_path, zstats=zstats_path)
log('inputs: ' + json.dumps(required, indent=1))
if not all(required.values()):
    raise RuntimeError('missing required input: ' + repr(required))

sys.path.insert(0, str(Path(model_code_path).parent))
import denovo_model as dm  # noqa: E402

z = np.load(panel_logits_path, allow_pickle=True)
keys = np.asarray(z['keys']).astype(str)
logits = np.asarray(z['fold0'], dtype=np.float32)  # fold-safe A+B? matched decoder training
mu = np.load(zstats_path)['mu'].astype(np.float32)
sd = np.load(zstats_path)['sd'].astype(np.float32)
formulas = dict(pd.read_parquet(panel_formula_path).itertuples(index=False, name=None))

main = pd.read_parquet(main_candidates_path)
missing_df = main[(main.scenario == 'structure_removed_from_pool') & main.is_truth]
missing = list(dict.fromkeys(missing_df.molecule.astype(str)))
missing = [m for m in missing if m in set(keys.tolist()) and m in formulas]
if LIMIT:
    missing = missing[:LIMIT]
log(f'panel keys={len(keys)} missing-answer targets={len(missing)} samples/target={N_SAMPLES} temp={TEMP}')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
model, itos = dm.load(model_path, device)
stoi = {t: i for i, t in enumerate(itos)}
log(f'decoder loaded on {device}; vocab={len(itos)}; gpu={torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}')


def heavy_counts_from_formula(formula: str) -> tuple:
    out = {}
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', formula):
        if el == 'H':
            continue
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return tuple(sorted(out.items()))


@lru_cache(maxsize=200000)
def heavy_counts_smiles(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    out = {}
    for atom in mol.GetAtoms():
        el = atom.GetSymbol()
        if el == 'H':
            continue
        out[el] = out.get(el, 0) + 1
    return tuple(sorted(out.items()))


@lru_cache(maxsize=200000)
def canon_ik14(smiles: str):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        mol = TAUT.Canonicalize(mol)
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return None


def encode(smiles: str):
    toks = dm.TOK.findall(smiles)
    if not toks or ''.join(toks) != smiles:
        return None
    try:
        ids = [dm.BOS] + [stoi[t] for t in toks] + [dm.EOS]
    except KeyError:
        return None
    return ids if len(ids) <= dm.MAXLEN + 2 else None


def score_sequences(mem, seqs):
    ids = [encode(s) for s in seqs]
    keep = [i for i, x in enumerate(ids) if x is not None]
    if not keep:
        return np.full(len(seqs), -np.inf, np.float32)
    lens = [len(ids[i]) for i in keep]
    width = max(lens) - 1
    inp = torch.full((len(keep), width), dm.PAD, dtype=torch.long, device=mem.device)
    tgt = torch.full((len(keep), width), dm.PAD, dtype=torch.long, device=mem.device)
    for row, i in enumerate(keep):
        x = ids[i]
        inp[row, :len(x) - 1] = torch.tensor(x[:-1], dtype=torch.long, device=mem.device)
        tgt[row, :len(x) - 1] = torch.tensor(x[1:], dtype=torch.long, device=mem.device)
    with torch.inference_mode():
        with torch.autocast('cuda', dtype=dm.amp_dtype(device), enabled=device == 'cuda'):
            out = model(mem.repeat(len(keep), 1, 1), inp)
        lp = torch.log_softmax(out.float(), -1)
        got = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        mask = (tgt != dm.PAD).float()
        sums = (got * mask).sum(1)
        means = sums / mask.sum(1).clamp_min(1)
    ans = np.full(len(seqs), -np.inf, np.float32)
    ans[keep] = means.detach().cpu().numpy()
    return ans


rows = []
jsonl = WORK / 'denovo_panel_results.jsonl'
with jsonl.open('w') as fh:
    for i, key in enumerate(missing, 1):
        elapsed = time.time() - T0
        if elapsed > BUDGET_S:
            log(f'budget reached after {i-1}/{len(missing)}; stopping cleanly')
            break
        idx = int(np.flatnonzero(keys == key)[0])
        formula = str(formulas[key])
        x = dm.std_input(logits[idx], mu, sd)
        n = N_SAMPLES
        t_one = time.time()
        while True:
            try:
                with torch.inference_mode():
                    mem = model.memory(torch.from_numpy(x[None]).to(device),
                                       torch.from_numpy(dm.fvec(formula)[None]).to(device),
                                       torch.ones(1, dtype=torch.long, device=device))
                outs = dm.sample(model, itos, x, formula, n, device, temp=TEMP)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                n = max(16, n // 2)
                log(f'{key}: OOM, retrying with n={n}')
        truth_hc = heavy_counts_from_formula(formula)
        kept, seen = [], set()
        for smi in outs:
            if not smi or heavy_counts_smiles(smi) != truth_hc:
                continue
            k14 = canon_ik14(smi)
            if not k14 or k14 in seen:
                continue
            seen.add(k14)
            kept.append((smi, k14))
        if kept:
            scores = score_sequences(mem, [s for s, _ in kept])
            # keep one best-scoring SMILES per metric identity
            best = {}
            for (smi, k14), sc in zip(kept, scores):
                if k14 not in best or float(sc) > best[k14][0]:
                    best[k14] = (float(sc), smi)
            ranked = sorted(((sc, k14, smi) for k14, (sc, smi) in best.items()), reverse=True)
        else:
            ranked = []
        rank = next((j + 1 for j, (_, k14, _) in enumerate(ranked) if k14 == key), None)
        row = dict(
            molecule=key, formula=formula, n_sampled=n, n_decoded=len(outs),
            n_formula_valid=len(kept), n_unique_ik14=len(ranked),
            truth_rank=rank, hit=(rank is not None),
            hit_at_1=bool(rank == 1), hit_at_5=bool(rank is not None and rank <= 5),
            hit_at_10=bool(rank is not None and rank <= 10), hit_at_25=bool(rank is not None and rank <= 25),
            rr25=(1.0 / rank if rank is not None and rank <= 25 else 0.0),
            top1_smiles=(ranked[0][2] if ranked else ''),
            truth_smiles_next=(next((s for _, k, s in ranked if k == key), '')),
            seconds=round(time.time() - t_one, 2),
        )
        rows.append(row)
        fh.write(json.dumps(row) + '\n')
        fh.flush()
        eta = (time.time() - T0) / i * (len(missing) - i) / 60
        log(f'{i}/{len(missing)} {key}: rank={rank} unique={len(ranked)}/{len(kept)} '
            f'unique/sample={len(ranked)}/{len(outs)} eta={eta:.0f}m')

out = pd.DataFrame(rows)
if len(out):
    out.to_csv(WORK / 'denovo_panel_per_molecule.csv', index=False)
    metrics = dict(
        targets=len(out), n_samples=N_SAMPLES, temp=TEMP,
        oracle_hit=int(out.hit.sum()), oracle_rate=float(out.hit.mean()),
        hit_at_1=int(out.hit_at_1.sum()), hit_at_5=int(out.hit_at_5.sum()),
        hit_at_10=int(out.hit_at_10.sum()), hit_at_25=int(out.hit_at_25.sum()),
        mrr25=float(out.rr25.mean()),
        mean_formula_valid=float(out.n_formula_valid.mean()),
        mean_unique=float(out.n_unique_ik14.mean()),
        median_seconds=float(out.seconds.median()),
        total_seconds=round(time.time() - T0, 1),
    )
else:
    metrics = dict(targets=0, n_samples=N_SAMPLES, temp=TEMP, total_seconds=round(time.time() - T0, 1))
(WORK / 'denovo_panel_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
log('METRICS ' + json.dumps(metrics))
