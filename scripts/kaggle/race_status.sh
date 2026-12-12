#!/usr/bin/env bash
# Status of the 0.530 anchor and the two final-D2 variants.
K=${KAGGLE_BIN:-kaggle}
for r in casmi26-apex-530-v1 casmi26-d2-lock-v1 casmi26-d2-bold-v1; do
  echo "=== $r ==="
  out=$("$K" kernels status "oppenheimer6th/$r" 2>&1); echo "$out" | grep -m1 "has status" || echo "not created yet"
done
echo '=== submissions ==='
"$K" competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra 2>&1 | head -8
echo '=== watcher ==='
pgrep -af watch_d2_outputs.sh || echo 'watcher not running'
tail -25 kaggle/d2_watch.log 2>/dev/null || true
