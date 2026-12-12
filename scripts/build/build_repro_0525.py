"""Build the 0525 kernel: 0523 plus a final LOTUS rescue cell."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'kaggle/repro/repro_0523'
DST = ROOT / 'kaggle/repro/repro_0525'
SRC_NB = SRC / 'casmi26-repro-0523.ipynb'
DST_NB = DST / 'casmi26-repro-0525.ipynb'


def main() -> None:
    DST.mkdir(exist_ok=True)
    shutil.copy2(SRC_NB, DST_NB)
    nb = json.loads(DST_NB.read_text())
    rescue = (DST / 'rescue_lotus.py').read_text()
    nb['cells'].extend([
        {'cell_type': 'markdown', 'metadata': {}, 'source': [
            '## Final coverage rescue: LOTUS 3 ppm window\n',
            'Mass-window candidates from 150k LOTUS structures, rescored by fold-safe FPNet. '
            'Inserts at most one candidate into the top 8 only when it beats the 25th slot by 2 score units '
            'and leads the next LOTUS candidate by 10. '
            'Fail-closed: any error leaves the 0.523 submission untouched.\n',
        ]},
        {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
         'source': rescue.splitlines(keepends=True)},
    ])
    DST_NB.write_text(json.dumps(nb))
    meta = json.loads((SRC / 'kernel-metadata.json').read_text())
    meta.update(id='oppenheimer6th/casmi26-repro-0525-lotus',
                title='casmi26-repro-0525-lotus',
                code_file='casmi26-repro-0525.ipynb')
    meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] +
                                  ['qwertykeypadapple/casmi26-lotus-candidates']))
    (DST / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
    print(DST_NB, DST / 'kernel-metadata.json')


if __name__ == '__main__':
    main()
