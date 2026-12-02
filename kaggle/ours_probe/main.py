# CASMI26 - our pipeline (candidates from PubChem tier + NP pools; formula, fingerprint and library-match
# signals; LightGBM LambdaRank). Code and models: dataset casmi26-ours-assets.
import os, sys, time, shutil, subprocess, hashlib, traceback
from pathlib import Path
import pandas as pd

T0 = time.time()
INPUT = Path(os.environ.get('KAGGLE_INPUT_DIR', '/kaggle/input'))      # env overrides: local dry runs only
WORK = Path(os.environ.get('KAGGLE_WORKING_DIR', '/kaggle/working'))
RERANKER = 'rerank_nodoc'        # folder under the assets' models/ holding lgb.txt
log = lambda *a: print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def first(pattern, pred=lambda p: True):
    """Shortest path under INPUT matching a filename glob (follows symlinked folders)."""
    import fnmatch
    hits = [Path(r) / f for r, _, fs in os.walk(INPUT, followlinks=True) for f in fs if fnmatch.fnmatch(f, pattern)]
    hits = sorted((p for p in hits if pred(p)), key=lambda p: len(str(p)))
    return hits[0] if hits else None


comp_test = first('test.parquet', lambda p: (p.parent / 'sample_submission.csv').exists()
                  and (p.parent / 'train.parquet').exists())
COMP = comp_test.parent
SAMPLE = pd.read_csv(COMP / 'sample_submission.csv', dtype=str)
ids = pd.read_parquet(COMP / 'test.parquet', columns=['spectrum_id']).spectrum_id.astype(str)
IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or \
    hashlib.md5(','.join(sorted(ids)).encode()).hexdigest() != '654e030e4173780e945252b4a5adf70b'
log('competition data', COMP, '| rerun' if IS_RERUN else '| commit run', '|', len(ids), 'spectra')


def fallback(reason):
    log('FALLBACK submission:', reason)
    SAMPLE.assign(smiles='C').to_csv(WORK / 'submission.csv', index=False)


try:
    # ---- RDKit 2026.03.3 (the metric's version; our fingerprints/formulas were built with it)
    try:
        import rdkit
        have = rdkit.__version__
    except ImportError:
        have = None
    if have != '2026.03.3':
        tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
        whl = first('rdkit*2026*3*3*.whl', lambda p: tag in p.name)
        log('installing', whl)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', str(whl)], check=True)
    # ---- project layout expected by our code
    ASSETS = first('casmi_assets_marker.txt').parent
    PC = first('pc_ik14.npy').parent
    TIER = first('pc_mass.npy').parent
    log('assets', ASSETS, '| pubchem', PC, '| tier', TIER)
    P = WORK / 'proj'
    if P.exists():
        shutil.rmtree(P)
    for d in ('data/raw', 'data/interim', 'data/val', 'runs/fp_v1', 'runs/rerank', 'submissions'):
        (P / d).mkdir(parents=True, exist_ok=True)
    shutil.copytree(ASSETS / 'src', P / 'src')
    (P / 'data/raw/test.parquet').symlink_to(COMP / 'test.parquet')
    for f in ('pool_small.parquet', 'structures.parquet', 'train_meta.parquet', 'train_spec.npz', 'struct_fp.npz'):
        (P / 'data/interim' / f).symlink_to(ASSETS / 'interim' / f)
    (P / 'runs/fp_v1/model.pt').symlink_to(ASSETS / 'models/fp_v1/model.pt')
    (P / 'runs/rerank/lgb.txt').symlink_to(ASSETS / 'models' / RERANKER / 'lgb.txt')
    env = dict(os.environ, CASMI_PC_DIR=str(PC), CASMI_PC_TIER_DIR=str(TIER), PYTHONPATH=str(P))
    log('cpus', os.cpu_count())

    def run(*args):
        log('$', ' '.join(args))
        r = subprocess.run([sys.executable, '-m', *args], cwd=P, env=env, capture_output=True, text=True)
        tail = '\n'.join(l for l in r.stdout.splitlines() if 'row group' not in l)[-3000:]
        print(tail, r.stderr[-3000:] if r.returncode else '', flush=True)
        if r.returncode:
            raise RuntimeError(f'{args[0]} failed ({r.returncode})')

    run('src.prep_spectra', '--src', 'data/raw/test.parquet', '--out', 'data/interim/test_spec.npz')
    run('src.predict', '--model', 'runs/rerank/lgb.txt', '--rtop', '1000', '--suffix', '_r1000',
        '--out', str(WORK / 'submission_ours.csv'))

    sub = pd.read_csv(WORK / 'submission_ours.csv', dtype=str)
    sub = SAMPLE[['molecule_id']].merge(sub, on='molecule_id', how='left')
    sub['smiles'] = sub.smiles.fillna('C')
    assert len(sub) == len(SAMPLE) and sub.smiles.str.len().gt(0).all()
    sub.to_csv(WORK / 'submission.csv', index=False)
    log('submission.csv', len(sub), 'rows; mean list length',
        round(sub.smiles.str.count(';').add(1).mean(), 1))
except Exception:
    traceback.print_exc()
    fallback('pipeline error')
shutil.rmtree(WORK / 'proj', ignore_errors=True)
log('done')
