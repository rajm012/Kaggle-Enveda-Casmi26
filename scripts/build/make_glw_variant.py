"""Build kaggle/<out> from kaggle/submissions/s531_ftgl_b with new 6-way e160 fusion weights (step 6 only; asserts and C2 untouched).
python3 -I scripts/build/make_glw_variant.py <out_dir_name> <kernel_slug> w_ice w_gl w_v10 w_v9 w_cp w_v11"""
import base64, json, sys, zlib
out, slug, *w = sys.argv[1:]
w = [float(x) for x in w]
assert len(w) == 6 and abs(sum(w) - 1) < 1e-6, w
nb = json.load(open('kaggle/submissions/s531_ftgl_b/casmi26-s531-ftgl-b.ipynb'))
c = nb['cells'][37]; s = ''.join(c['source'])
pre, rest = s.split("_E160_CELL35_Z = '", 1); blob, post = rest.split("'", 1)
code = zlib.decompress(base64.b64decode(blob)).decode()
old = "_sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]"
assert code.count(old) == 1
code = code.replace(old, "_sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], " + repr(w))
blob = base64.b64encode(zlib.compress(code.encode(), 9)).decode()
c['source'] = (pre + "_E160_CELL35_Z = '" + blob + "'" + post).splitlines(keepends=True)
import os; os.makedirs(f'kaggle/{out}', exist_ok=True)
json.dump(nb, open(f'kaggle/{out}/{slug}.ipynb', 'w'), indent=1)
m = json.load(open('kaggle/submissions/s531_ftgl_b/kernel-metadata.json'))
m.update(id=f'oppenheimer6th/{slug}', title=slug, code_file=f'{slug}.ipynb')
json.dump(m, open(f'kaggle/{out}/kernel-metadata.json', 'w'), indent=1)
print('built', out, w)
