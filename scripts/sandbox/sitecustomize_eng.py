"""Local replay only: copied to <work>/.pip_target/sitecustomize.py (on PYTHONPATH inside the sandbox).

Acts only in the 0.517 notebook's Engine 2 subprocess (eng_runner.py <test> <train> <sample> <out>):
- if scripts/sandbox/run_engine2.py already produced its lists, hand them over instead of recomputing (see run_engine2.py
  for why this is faithful);
- otherwise call gc.freeze() before every multiprocessing pool forks. The engine forks pools from a ~8 GB parent
  (2.5M library spectra as Python objects); without the freeze each child's garbage collector touches every
  inherited object and copy-on-write duplicates the pages. Results are unchanged (gc only).
Every other Python process is untouched.
"""
import os
import shutil
import sys

_PRE = '/kaggle/working/eng_lists.precomputed.json'
if len(sys.argv) >= 5 and sys.argv[0].endswith('eng_runner.py'):
    if os.path.isfile(_PRE):
        shutil.copyfile(_PRE, sys.argv[4])
        print('engine lists reused from', _PRE, flush=True)
        os._exit(0)
    import gc
    import multiprocessing.pool as _mpp

    _init = _mpp.Pool.__init__

    def _frozen_init(self, *a, **k):
        gc.collect()
        gc.freeze()
        _init(self, *a, **k)

    _mpp.Pool.__init__ = _frozen_init
