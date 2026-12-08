# GLACIER timsTOF fine-tune (training run, not a submission). Source of truth: src/train/gl_ft.py in our repo.
import glob, os, subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pytorch_lightning==2.4.0', 'einops', 'rdkit==2025.3.6'], check=False)
PKG = os.path.dirname(sorted(glob.glob('/kaggle/input/**/gl_runner.py', recursive=True), key=len)[0])
TRAIN = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)[0]
print('PKG', PKG, 'TRAIN', TRAIN, flush=True)
sys.argv = ['gl_ft.py', '--pkg', PKG, '--train', TRAIN, '--out', '/kaggle/working/gl_ft_out',
            '--steps', '20000', '--max-hours', '9.5', '--eval-every', '1500', '--val-mols', '250']
"""Fine-tune GLACIER (ms-pred JointModel, MassSpecGym checkpoint) on timsTOF train spectra, with an isomer-contrastive term.

Runs on the GPU box:
  python gl_ft.py --pkg glpkg --train train.parquet --out gl_ft_out [--steps 6000]
Writes <out>/glacier_timstof.pt in the {hyper_parameters, state_dict} format that gl_runner.load_model (--ckpt) reads,
plus <out>/log.jsonl. Validation = identity-disjoint held-out structures: MRR of the truth among same-formula decoys,
scored exactly as gl_runner scores candidates (prep_query + entropy_sim, mean over the molecule's spectra).
Data: train.parquet only (host: models trained on it are allowed).
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ap = argparse.ArgumentParser()
ap.add_argument('--pkg', required=True)
ap.add_argument('--train', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--steps', type=int, default=6000)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--k', type=int, default=3, help='decoys per target in the contrastive term')
ap.add_argument('--lr', type=float, default=2e-5)
ap.add_argument('--contr', type=float, default=0.5)
ap.add_argument('--tau', type=float, default=0.05)
ap.add_argument('--max-atoms', type=int, default=60)
ap.add_argument('--val-mols', type=int, default=300)
ap.add_argument('--eval-every', type=int, default=1000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--prep-only', action='store_true')
ap.add_argument('--max-hours', type=float, default=1e9, help='stop training after this many hours (final eval + save)')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed)
np.random.seed(a.seed)
LOG = open(os.path.join(a.out, 'log.jsonl'), 'a')


def log(**k):
    k['t'] = round(time.time(), 1)
    print(json.dumps(k), flush=True)
    LOG.write(json.dumps(k) + '\n')
    LOG.flush()


sys.path.insert(0, os.path.abspath(a.pkg))
import gl_runner as G  # noqa: E402


class _A:
    pkg, site, wheels, any_rdkit = a.pkg, 'none', None, True


G.setup_env(_A, lambda *x: print(*x, flush=True))
import torch  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

RDLogger.DisableLog('rdApp.*')

# ------------------------------------------------------------------ data
cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'ionization_mode', 'instrument_type',
        'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']
cache = os.path.join(a.out, 'tims.parquet')
if os.path.exists(cache):
    df = pd.read_parquet(cache)
else:
    # Stream by fragment/batch so the full timsTOF set (~600k spectra) never sits in RAM as float64 + arrow at once.
    # Peaks are trimmed to what any consumer can use: mz <= prec + 2 and the 512 most intense (prep_spectrum keeps
    # 512, target() 128, both after the same mz <= prec + 2 cut), kept in mz order, float32.
    def _trim(mz, it, prec):
        mz = np.asarray(mz, np.float64)
        it = np.asarray(it, np.float64)
        k = (mz <= prec + 2.0) & (mz > 0)
        mz, it = mz[k], it[k]
        if len(mz) > 512:
            o = np.sort(np.argsort(it, kind='stable')[len(it) - 512:])
            mz, it = mz[o], it[o]
        return mz.astype(np.float32), it.astype(np.float32)

    import pyarrow as pa
    import pyarrow.parquet as pq
    wr = None
    flt = (ds.field('instrument_type') == 'timsTOF') & ds.field('adduct').isin(list(G.COV))
    for rb in ds.dataset(a.train).to_batches(columns=cols, filter=flt, batch_size=20000):
        t = rb.to_pandas()
        if not len(t):
            continue
        t['ce'] = [float(np.mean(v)) if v is not None and len(v) else np.nan for v in t.collision_energy_ev]
        t['ceb'] = [G.ce_bucket(c) for c in t.ce]
        t = t[np.isfinite(t.ceb)].drop(columns=['collision_energy_ev'])
        tr_ = [_trim(m, i, p) for m, i, p in zip(t.ms2_mzs, t.ms2_normalized_intensities, t.precursor_mz)]
        t['ms2_mzs'] = [x[0] for x in tr_]
        t['ms2_normalized_intensities'] = [x[1] for x in tr_]
        tb = pa.Table.from_pandas(t.reset_index(drop=True), preserve_index=False)
        if wr is None:
            schema = tb.schema
            wr = pq.ParquetWriter(cache + '.tmp', schema)
        wr.write_table(tb.cast(schema))
        del t, tb, tr_
    wr.close()
    os.replace(cache + '.tmp', cache)
    df = pd.read_parquet(cache)
# all train structures (any instrument) as the decoy pool, by formula
pool_cache = os.path.join(a.out, 'pool.parquet')
if os.path.exists(pool_cache):
    pool = pd.read_parquet(pool_cache)
else:
    pool = ds.dataset(a.train).to_table(columns=['inchikey14', 'normalized_smiles', 'molecular_formula']).to_pandas()
    pool = pool.drop_duplicates('inchikey14').reset_index(drop=True)
    pool.to_parquet(pool_cache)
by_form = pool.groupby('molecular_formula').apply(lambda g: list(zip(g.inchikey14, g.normalized_smiles))).to_dict()

_CAN = {}


def canon(s):
    if s not in _CAN:
        c = G.canon(s)
        n = Chem.MolFromSmiles(c).GetNumAtoms() if c else 0
        _CAN[s] = (c, n)
    return _CAN[s]


def is_val(k):
    return int(hashlib.md5(k.encode()).hexdigest(), 16) % 10 == 0


df['val'] = df.inchikey14.map(is_val)
log(stage='data', spectra=len(df), structures=df.inchikey14.nunique(), val_structures=int(df[df.val].inchikey14.nunique()),
    adducts=df.adduct.value_counts().to_dict())
if a.prep_only:
    sys.exit(0)


def target(row):
    mz, it = G.clean_peaks(np.asarray(row.ms2_mzs, np.float64), np.asarray(row.ms2_normalized_intensities, np.float64),
                           float(row.precursor_mz), 0.001, 128, 2.0)
    if len(mz) < 3:
        return None
    return np.stack([mz, it / it.max()], 1).astype(np.float32)


def decoys(row, k):
    out = [(ik, s) for ik, s in by_form.get(row.molecular_formula, []) if ik != row.inchikey14]
    random.shuffle(out)
    good = []
    for ik, s in out:
        c, n = canon(s)
        if c and n <= a.max_atoms:
            good.append(c)
        if len(good) >= k:
            break
    return good


# ------------------------------------------------------------------ model
dev = 'cuda'
ck = torch.load(os.path.join(a.pkg, 'ckpt', 'glacier.pt'), map_location='cpu', weights_only=True)
hp = {k: v for k, v in dict(ck['hyper_parameters']).items() if not str(k).startswith('_')}
G._align_onehot_tables(ck['state_dict'])
from ms_pred.glacier import joint_model as gl_jm  # noqa: E402
from ms_pred.glacier import dataset as gl_ds  # noqa: E402

model = gl_jm.JointModel(**hp)
model.load_state_dict(ck['state_dict'], strict=True)
model = model.to(dev)
fz = G.Featurizer(model, cache=20000)
collate = gl_ds.IntenDataset.collate_fn


def fwd(items):
    b = G._batch_to_device(collate(items), dev)
    p = model.forward(graphormer_input=b.get('graphormer_input'), num_atoms=b['num_atoms'], adducts=b['adducts'],
                      collision_engs=b['collision_engs'], root_form_vecs=b['root_form_vecs'], masses=b['masses'],
                      adduct_mass_shifts=b['adduct_mass_shifts'], atom_form_vecs=b['atom_form_vecs'],
                      adj_matrices=b['adj_matrices'], atom_hs=b['atom_hs'], total_hs=b['total_hs'],
                      instruments=b['instruments'] if model.embed_instrument else None, include_magma=False,
                      frag_targs=None, num_frag_targs=None)
    return p['inten_pred_end_to_end']['output'], b


def mk_item(c, row, targ):
    it = fz.item(c, row.adduct, float(row.ceb), 'QTOF')
    it['inten_targs'] = targ
    it['precursor'] = float(row.precursor_mz)
    return it


# ------------------------------------------------------------------ validation (same scoring as gl_runner)
val_rows = df[df.val]
val_ik = sorted(val_rows.inchikey14.unique())
random.Random(1).shuffle(val_ik)
VAL = []
for ik in val_ik:
    g = val_rows[val_rows.inchikey14 == ik]
    c, n = canon(g.normalized_smiles.iloc[0])
    if not c or n > a.max_atoms:
        continue
    dec = decoys(g.iloc[0], 9)
    if len(dec) < 2:
        continue
    plan = []
    for r in g.head(6).itertuples():
        sp = {'mz': list(r.ms2_mzs), 'it': list(r.ms2_normalized_intensities), 'prec': float(r.precursor_mz)}
        qm, qp = G.prep_spectrum(sp)
        if len(qm) >= 3:
            plan.append((qm, qp, r.adduct, 'QTOF', float(r.ceb)))
    if plan:
        VAL.append((ik, [c] + dec, plan))
    if len(VAL) >= a.val_mols:
        break


@torch.no_grad()
def evaluate():
    model.eval()
    rr, top1 = [], []
    for ik, cands, plan in VAL:
        sims = np.zeros(len(cands))
        cnt = np.zeros(len(cands))
        for qm, qp, ad, ins, ceb in plan:
            items = [fz.item(c, ad, ceb, ins) for c in cands]
            for it in items:
                it['inten_targs'] = None
            b = G._batch_to_device(collate(items), dev)
            raw = model.predict_inten_frag_batch(b)['spec']
            for j, s in enumerate(raw):
                pm, pi = G.post(s.float().cpu().numpy())
                if len(pm):
                    pm, pp = G.prep_query(pm.astype(np.float64), pi.astype(np.float64), G.FLOOR, G.TOPK, G.POWER, G.ENTW)
                    sims[j] += G.entropy_sim(qm, qp, pm, pp, G.TOL, G.PPM)
                    cnt[j] += 1
        m = np.where(cnt > 0, sims / np.maximum(cnt, 1), -1)
        r = 1 + int((m[1:] > m[0]).sum())
        rr.append(1.0 / r)
        top1.append(r == 1)
    model.train()
    return float(np.mean(rr)), float(np.mean(top1)), float(np.mean([1.0 / (1 + i) for i in range(10)]))


# ------------------------------------------------------------------ training
tr = df[~df.val].reset_index(drop=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 300) * max(0.1, 1 - s / a.steps))
base_mrr, base_top1, rand = evaluate()
log(stage='eval', step=0, mrr=base_mrr, top1=base_top1, random_mrr=rand, n=len(VAL))
best = base_mrr
model.train()
for p in model.parameters():
    p.requires_grad_(True)
step, t0 = 0, time.time()
run = {'loss': [], 'spec': [], 'contr': []}
T_START = time.time()
while step < a.steps and (time.time() - T_START) < a.max_hours * 3600:
    idx = np.random.randint(0, len(tr), a.bs * 3)
    tg, dc, nd = [], [], []
    for i in idx:
        row = tr.iloc[i]
        c, n = canon(row.normalized_smiles)
        if not c or n > a.max_atoms:
            continue
        targ = target(row)
        if targ is None:
            continue
        ds_ = decoys(row, a.k) if a.contr > 0 else []
        try:
            ti = mk_item(c, row, targ)
            di = [mk_item(d, row, targ) for d in ds_]
        except Exception:
            continue
        tg.append(ti)
        dc.extend(di)
        nd.append(len(di))
        if len(tg) >= a.bs:
            break
    if not tg:
        continue
    try:
        pt, bt = fwd(tg)
        spec = model.inten_loss_fn(pt, bt['inten_targs'], parent_mass=bt['precursor_mzs'])['loss']
        loss = spec.mean()
        closs = torch.zeros((), device=dev)
        if dc and a.contr > 0:
            pd_, bd = fwd(dc)
            dl = model.entropy_loss_sparse(pd_, bd['inten_targs'])['loss']
            tl = model.entropy_loss_sparse(pt, bt['inten_targs'])['loss']
            off = 0
            terms = []
            for j, n in enumerate(nd):
                if n:
                    s = -torch.cat([tl[j:j + 1], dl[off:off + n]]) / a.tau
                    terms.append(-torch.log_softmax(s, 0)[0])
                off += n
            if terms:
                closs = torch.stack(terms).mean()
                loss = loss + a.contr * closs
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            torch.cuda.empty_cache()
            log(stage='oom', step=step)
            continue
        raise
    step += 1
    run['loss'].append(loss.item())
    run['spec'].append(spec.mean().item())
    run['contr'].append(closs.item())
    if step % 100 == 0:
        log(stage='train', step=step, **{k: round(float(np.mean(v[-100:])), 4) for k, v in run.items()},
            lr=sched.get_last_lr()[0], sec=round(time.time() - t0))
    if step % a.eval_every == 0 or step == a.steps:
        mrr, top1, _ = evaluate()
        log(stage='eval', step=step, mrr=mrr, top1=top1, base=base_mrr)
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({'hyper_parameters': hp, 'state_dict': sd}, os.path.join(a.out, f'glacier_step{step}.pt'))
        if mrr > best:
            best = mrr
            torch.save({'hyper_parameters': hp, 'state_dict': sd}, os.path.join(a.out, 'glacier_timstof.pt'))
            log(stage='best', step=step, mrr=mrr)
if step % a.eval_every != 0 and step != a.steps:
    mrr, top1, _ = evaluate()
    log(stage='eval', step=step, mrr=mrr, top1=top1, base=base_mrr)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({'hyper_parameters': hp, 'state_dict': sd}, os.path.join(a.out, f'glacier_step{step}.pt'))
    if mrr > best:
        best = mrr
        torch.save({'hyper_parameters': hp, 'state_dict': sd}, os.path.join(a.out, 'glacier_timstof.pt'))
        log(stage='best', step=step, mrr=mrr)
log(stage='done', best=best, base=base_mrr, steps=step)
