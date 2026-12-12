"""Cell-level diff of two Kaggle notebooks, unpacking lzma/b85-packed cells. python scripts/build/nbdiff.py A.ipynb B.ipynb [--full]"""
import base64, difflib, hashlib, json, lzma, re, sys


def cells(p):
    out = []
    for c in json.load(open(p))['cells']:
        s = ''.join(c['source'])
        m = re.search(r"b85decode\('([^']+)'\)", s)
        if m:
            try:
                s = '[PACKED]\n' + lzma.decompress(base64.b85decode(m.group(1))).decode()
            except Exception:
                pass
        out.append((c['cell_type'], s))
    return out


a, b = cells(sys.argv[1]), cells(sys.argv[2])
full = '--full' in sys.argv
ha = {hashlib.sha1(s.encode()).hexdigest() for _, s in a}
print(len(a), 'cells vs', len(b))
for j, (t, s) in enumerate(b):
    if hashlib.sha1(s.encode()).hexdigest() in ha:
        continue
    best = max(range(len(a)), key=lambda i: difflib.SequenceMatcher(None, a[i][1][:3000], s[:3000]).quick_ratio())
    print(f'--- cell {j} ({t}, {len(s)} chars), closest old cell {best}')
    if full or len(s) < 40000:
        d = [l for l in difflib.unified_diff(a[best][1].splitlines(), s.splitlines(), lineterm='', n=0)
             if not l.startswith(('---', '+++'))]
        print('\n'.join(x[:200] for x in d[:60]))
