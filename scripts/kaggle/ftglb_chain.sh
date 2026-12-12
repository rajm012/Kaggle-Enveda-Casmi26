#!/bin/bash
# Push kaggle/submissions/s531_ftgl_b (fine-tuned GLACIER + LOTUS rescue + C2 arm 'b'), wait for its run, and submit only if the log
# shows the fine-tuned checkpoint, GLACIER scores, a clean LOTUS cell and the C2 cell running arm 'b'.
# Log: kaggle/submit_watch.log
LOG=kaggle/submit_watch.log; C=enveda-CASMI26-molecule-id-mass-spectra; K=oppenheimer6th/casmi26-s531-ftgl-b; D=kaggle/submissions/s531_ftgl_b
say() { echo "$(date '+%F %T') [ftgl-b] $*" >> $LOG; }
for i in $(seq 1 200); do
  out=$(kaggle kernels push -p $D 2>&1 | tail -1); echo "$(date '+%F %T') $out" >> $D/push.log
  case "$out" in *successfully*) break;; esac; sleep 600
done
V=$(echo "$out" | grep -o 'version [0-9]*' | grep -o '[0-9]*'); [ -n "$V" ] || { say "push failed"; exit 1; }
say "pushed v$V"; sleep 120
for i in $(seq 1 200); do
  st=$(kaggle kernels status $K 2>&1 | tail -1)
  case "$st" in *COMPLETE*) break;; *ERROR*|*CANCEL*) say "v$V $st"; exit 1;; esac; sleep 600
done
T=$(mktemp -d); kaggle kernels output $K --file-pattern 'NOMATCHXYZ' -p "$T" >/dev/null 2>&1
L=$(ls "$T"/*.log 2>/dev/null | head -1); cp "$L" $D/last_run.log 2>/dev/null
ngl=$(grep -o 'n_gl_scored\\": [0-9]*' "$L" 2>/dev/null | grep -o '[0-9]*$' | sort -n | tail -1)
if grep -q "FT_GLACIER_CKPT: \[" "$L" && [ "${ngl:-0}" -gt 0 ] && grep -q 'LOTUS\] inputs' "$L" && ! grep -q 'FAIL-CLOSED' "$L" \
   && grep -q 'arm\\": \\"b\\"' "$L"; then
  out=$(kaggle competitions submit $C -k $K -v "$V" -f submission.csv -m "0.531 + fine-tuned GLACIER + LOTUS rescue + C2 arm b (GL-covered rank-1 swap)" 2>&1 | tail -2)
  say "v$V SUBMIT: $out"
else
  say "v$V NOT submitted: a part did not run (n_gl_scored=$ngl; log $D/last_run.log)"
fi
rm -rf "$T"
