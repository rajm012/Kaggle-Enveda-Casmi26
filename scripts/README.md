# scripts/

Helper scripts, grouped by purpose. Run them from the repo root (for example `bash scripts/kaggle/push_and_wait.sh ...`). Python scripts use `python -m` imports from `src/`, so the repo root must be the working directory.

| Folder | What's in it |
|---|---|
| `build/` | Build Kaggle notebook variants: `make_variant.py`, `make_frag_variant.py`, `make_glw_variant.py`, `build_*`; `nbdiff.py` diffs two notebooks cell by cell |
| `eval/` | Evaluation drivers: `e180_*_eval.py` (leak-free e180 panel), `obscure_*` (natural-product panel), `lotus_*` (coverage-rescue tests), `tune_interventions.py` |
| `sandbox/` | `run_public_nb.sh` runs a third-party notebook inside a bubblewrap sandbox with Kaggle-style mounts; plus memory/GPU wait helpers |
| `kaggle/` | Push a kernel, wait for its commit run, check the log (`*_prerun.sh`), submit (`*_submit.sh`, `submit_when_done.sh`) and watch scores |
| `data/` | Download competition inputs and the public datasets the notebooks mount |

## Environment variables

| Variable | Used by | Default |
|---|---|---|
| `KAGGLE_BIN` | `data/*`, `kaggle/push_and_wait.sh`, `kaggle/watch_submission.sh` | `kaggle` |
| `BOX`, `BOX_PY`, `BOX_DIR` | `eval/remote_d2_rank_eval.sh` (remote GPU machine) | none / `python` / `casmi26` |
| `CASMI_ROOT` | `eval/lotus_*`, `eval/obscure_d2_*`, `eval/replay_rescue_audit.py` | `casmi26` |

Many `kaggle/` scripts were written for one specific run (for example `ab30k7frag_prerun.sh`). They are kept as a record and as templates for the push → prerun → gate → submit flow.
