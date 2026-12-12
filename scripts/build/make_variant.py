"""Build a Kaggle kernel variant of a V66AG-lineage notebook by patching its pinned pipeline source.

The pinned pipeline (frozen_0465.ipynb) is stored base64 inside an lzma/b85-packed outer cell, guarded by
FROZEN_SHA256 (checked by the runner) and by the packed body's own sha256 assert. This applies exact byte
replacements to the pinned source (each must match exactly once), recomputes both hashes and re-packs the cell.

python scripts/build/make_variant.py --base kaggle/repro/repro_0520 --out kaggle/submissions/var_npboost --id oppenheimer6th/casmi26-var-npboost \
    --replace 'NP_BONUS = 1.0   #' 'NP_BONUS = 6.67  #' --note "PubChem-channel NP bonus 1.0 -> 6.67 (= +1.0 z-units)"
"""
import argparse
import base64
import copy
import glob
import hashlib
import json
import lzma
import os
import re


def main(a):
    meta = json.load(open(f'{a.base}/kernel-metadata.json'))
    nb = json.load(open(f'{a.base}/{meta["code_file"]}'))
    hit = None
    for i, c in enumerate(nb['cells']):
        s = ''.join(c['source'])
        m = re.search(r"b85decode\('([^']+)'\)", s)
        if m and b"FROZEN_B64 = '" in lzma.decompress(base64.b85decode(m.group(1))):
            hit = (i, s, m)
    assert hit, 'no packed cell with FROZEN_B64'
    i, s, m = hit
    body = lzma.decompress(base64.b85decode(m.group(1))).decode()
    old_b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", body).group(1)
    old_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", body).group(1)
    raw = base64.b64decode(old_b64)
    assert hashlib.sha256(raw).hexdigest() == old_sha
    for old, new in a.replace:
        n = raw.count(old.encode())
        assert n == 1, f'{old!r} matches {n} times'
        raw = raw.replace(old.encode(), new.encode())
    json.loads(raw)                                     # still a valid notebook
    new_sha = hashlib.sha256(raw).hexdigest()
    body2 = body.replace(old_b64, base64.b64encode(raw).decode()).replace(old_sha, new_sha)
    assert body2.count(new_sha) == 1
    packed = base64.b85encode(lzma.compress(body2.encode(), preset=9)).decode()
    old_body_sha = hashlib.sha256(body.encode()).hexdigest()
    s2 = s.replace(m.group(1), packed).replace(old_body_sha, hashlib.sha256(body2.encode()).hexdigest())
    assert s2.count(hashlib.sha256(body2.encode()).hexdigest()) == 1, 'outer body hash assert not found'
    out = copy.deepcopy(nb)
    out['cells'][i]['source'] = s2
    if a.note:
        first = next(c for c in out['cells'] if c['cell_type'] == 'markdown')
        first['source'] = f'## Variant: {a.note}\n\n' + ''.join(first['source'])
    os.makedirs(a.out, exist_ok=True)
    code_file = a.id.split('/')[1] + '.ipynb'
    json.dump(out, open(f'{a.out}/{code_file}', 'w'))
    json.dump(dict(meta, id=a.id, title=a.id.split('/')[1], code_file=code_file), open(f'{a.out}/kernel-metadata.json', 'w'),
              indent=1)
    print(f'{a.out}: cell {i} patched ({len(a.replace)} replacements), frozen sha {old_sha[:12]} -> {new_sha[:12]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--id', required=True)
    ap.add_argument('--replace', nargs=2, action='append', default=[], metavar=('OLD', 'NEW'))
    ap.add_argument('--note', default='')
    main(ap.parse_args())
