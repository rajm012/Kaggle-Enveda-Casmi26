"""Sandboxed: run the 0.517 notebook's Engine 2 (pipeline cell 32 subprocess) on its own, before the notebook.

The notebook kernel already holds ~3 GB when cell 32 starts the engine, which pushes a 15 GB machine over. The
engine is deterministic given its inputs (fixed seeds, PYTHONHASHSEED=0) and reads only the competition files and
its datasets, so running it alone and handing its lists to the notebook (scripts/sandbox/sitecustomize_eng.py) reproduces
the same run. Needs the eng/ sources and .pip_target written by an earlier start of the notebook in this work dir.
"""
import os
import subprocess
import sys

W = '/kaggle/working'
COMP = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'
eng = f'{W}/eng'
env = {**os.environ, 'PYTHONHASHSEED': '0', 'NUMBA_CACHE_DIR': f'{W}/numba_cache'}
with open(f'{W}/engine.log', 'w') as log:
    rc = subprocess.run([sys.executable, '-u', f'{eng}/eng_runner.py', f'{COMP}/test.parquet', f'{COMP}/train.parquet',
                         f'{COMP}/sample_submission.csv', f'{W}/eng_lists.precomputed.json'],
                        stdout=log, stderr=subprocess.STDOUT, cwd=eng, env=env).returncode
print('engine exit', rc)
