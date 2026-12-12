# kaggle/

Kaggle kernels and dataset metadata. Each kernel folder holds the notebook (or script) and its `kernel-metadata.json`, so it can be pushed with `kaggle kernels push -p <folder>`. Run outputs and logs are not committed.

| Folder | What's in it |
|---|---|
| `repro/` | Unmodified copies of public notebooks, re-run on my account to get reference scores (0.515 → 0.531) |
| `submissions/` | My variants. `s531_*` are built on the public 0.531 notebook; `ours_v1` is my own pipeline; `var_*`, `d2_*`, `combo_*` are earlier experiments |
| `probes/` | Small kernels that measure something about the hidden test (timing, rank-1 behaviour) |
| `eval/` | Mount definitions for local sandbox evaluations (`e180_*`) and Kaggle-side evaluation scripts |
| `train/gl_ft/` | GLACIER fine-tuning kernel (`src/train/gl_ft.py` packaged for Kaggle GPUs) |
| `datasets/` | Metadata for private Kaggle datasets (checkpoints and assets; the files themselves are not committed) |
| `patches/frag_patch/` | Fragmentation-score code spliced into the 0.531 notebook by `scripts/build/make_frag_variant.py` |

## Final picks

| Kernel | Public LB | Notes |
|---|---|---|
| `submissions/s531_ab30_k7_frag` | 0.531 | 0.531 notebook + fine-tuned GLACIER + arm b rank-1 swap + fragmentation score |
| `repro/repro_0531` | 0.531 | Unmodified public 0.531 notebook (hedge) |

## How variants are built

The 0.531 notebook packs its fusion stage as a compressed cell. The build scripts in `scripts/build/` decode it, apply a patch, recompile and re-encode, then write a new kernel folder. Each variant is first run as a Kaggle commit run on the 12 visible molecules (`scripts/kaggle/*_prerun.sh`), and its log is checked before it is submitted.

## Credits

The `repro/` notebooks and the base of every `s531_*` variant are public Kaggle work:
- `dennis6886`: parent-spectrum reranking (0.515)
- `kozykappa`: formula-consensus overlay and ICE+GLACIER isomer fusion (0.520)
- `sanpier`: neural rank-1 swap (0.531), the base of the final submission

They use public datasets and models by `ahmedberatozer`, `bgunshui`, `dmitriigluzdov`, `ishankarnick`, `jnliang`, `popwenman`, `qwertykeypadapple`, `samartalwar`, `sanpier` and `taeyangg4`. See each `kernel-metadata.json` for the exact sources. GLACIER and ICE are third-party spectrum simulators distributed through those datasets.
