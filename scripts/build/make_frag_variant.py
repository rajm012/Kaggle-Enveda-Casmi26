"""Add the training-free fragmentation score (kaggle/patches/frag_patch) to the e160 cell (37) of a kernel notebook.

python scripts/build/make_frag_variant.py SRC.ipynb DST.ipynb
Inserts: the top-level defs after the FT-GLACIER block, the scoring step before step 6, and the 7th member (lam 0.5)
after step 6's branch choice. Asserts each anchor occurs once; compiles the result.
"""
import base64, json, sys, zlib

src, dst = sys.argv[1], sys.argv[2]
nb = json.load(open(src))
c = nb['cells'][37]
s = ''.join(c['source'])
pre, rest = s.split("_E160_CELL35_Z = '", 1)
blob, post = rest.split("'", 1)
code = zlib.decompress(base64.b64decode(blob)).decode()
defs = open('kaggle/patches/frag_patch/frag_defs.py').read()
step = open('kaggle/patches/frag_patch/frag_step.py').read()
member = ("            _frd = _frag_out.get(_mid, {})   # ours: fragmentation score, 7th member\n"
          "            if _frd:\n"
          "                _sdicts, _lams = list(_sdicts) + [_frd], list(_lams) + [_FR_LAM]; _audit['n_frag_fused'] = _audit.get('n_frag_fused', 0) + 1\n\n")
A1 = "# ====================================================================\n_W_SPEC_FC = 0.35\n"
A2 = "        # 6. STRICT sum_lam = 1.00 5-Paradigm Same-Formula Fusion (reusing cached V10, V9, CP!)\n"
A3 = "            # True-Benchmark Verified: FUSE_KEEP1 = True"
for a in (A1, A2, A3):
    assert code.count(a) == 1, a[:60]
code = code.replace(A1, "# ====================================================================\n" + defs + "_W_SPEC_FC = 0.35\n")
code = code.replace(A2, step + A2)
code = code.replace(A3, member + A3)
compile(code, 'e160', 'exec')
blob = base64.b64encode(zlib.compress(code.encode(), 9)).decode()
c['source'] = (pre + "_E160_CELL35_Z = '" + blob + "'" + post).splitlines(keepends=True)
json.dump(nb, open(dst, 'w'), indent=1)
print('ok', len(code))
