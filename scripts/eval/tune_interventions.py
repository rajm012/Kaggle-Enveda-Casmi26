"""Sandboxed: replay every label-free final intervention of the V66AG-lineage notebook on a finished run.

Runs inside scripts/sandbox/run_public_nb.sh (SCRIPT=scripts/eval/tune_interventions.py) against a completed work dir. It loads
the intervention cell from the notebook copy (source.ipynb), replaces the prediction it starts from with the
snapshot taken just before that cell ran (stages/before_cellNN.csv), and writes one CSV per (mode, threshold) to
/kaggle/working/tune/. Scoring happens outside the sandbox (src.score_replay), so answers never enter it.
"""
import json
from pathlib import Path

W = Path('/kaggle/working')
CELL_MARK = '"""Label-free interventions for a completed V66AG prediction run."""'
VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8],
           'cmp1': True}
GRID = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)

nb = json.load(open(W / 'source.ipynb'))
idx, src = next((i, ''.join(c['source'])) for i, c in enumerate(nb['cells']) if CELL_MARK in ''.join(c['source']))
src = src.split('_variant_receipt = apply_variant')[0]
scope = {'__name__': 'interventions'}
exec(compile(src, 'interventions', 'exec'), scope)

before = W / 'stages' / f'before_cell{idx:02d}.csv'
assert before.is_file(), before
out = W / 'tune'
out.mkdir(exist_ok=True)
replay = scope['Replay'](W, VT_RULE)
replay.predictions = scope['read_csv'](before)
(out / 'base.csv').write_text(before.read_text())
summary = []
for mode in scope['MODES']:
    for t in GRID:
        try:
            rows = []
            changed = 0
            for mid, cur in replay.predictions.items():
                rev = replay.change(mid, mode, t)
                changed += rev != cur
                rows.append((mid, ';'.join(rev)))
            p = out / f'{mode}__{t}.csv'
            with p.open('w') as f:
                f.write('molecule_id,smiles\n')
                f.writelines(f'{m},{s}\n' for m, s in rows)
            summary.append(dict(mode=mode, t=t, changed=changed))
        except Exception as e:                       # noqa: BLE001 - record and keep going
            summary.append(dict(mode=mode, t=t, error=f'{type(e).__name__}: {e}'[:200]))
json.dump(summary, open(out / 'summary.json', 'w'), indent=1)
print(f'intervention cell {idx}; wrote {sum("error" not in s for s in summary)} variants, '
      f'{sum("error" in s for s in summary)} errors')
