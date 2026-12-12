#!/bin/bash
# After the ftgl and LOTUS v2 chains have both finished, push kaggle/submissions/s531_combo (fine-tuned GLACIER + LOTUS rescue) and
# submit it if both parts really ran. Skips when either part is missing, since the combo would then duplicate the other run.
# Usage: combo_chain.sh <ftgl_chain_pid> <lotus_chain_pid>. Log: kaggle/submit_watch.log
LOG=kaggle/submit_watch.log; C=enveda-CASMI26-molecule-id-mass-spectra; K=oppenheimer6th/casmi26-s531-combo; D=kaggle/submissions/s531_combo
say() { echo "$(date '+%F %T') [combo] $*" >> $LOG; }
while kill -0 "$1" 2>/dev/null || kill -0 "$2" 2>/dev/null; do sleep 600; done
grep -q '\[ftgl\] s531-ftgl v[0-9]* SUBMIT' $LOG || { say "ftgl was not submitted; combo skipped"; exit 0; }
grep -q 'casmi26-s531-lotus v[0-9]* SUBMIT' $LOG || { say "LOTUS v2 was not submitted; combo skipped"; exit 0; }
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
if grep -q "FT_GLACIER_CKPT: \[" "$L" && [ "${ngl:-0}" -gt 0 ] && grep -q 'LOTUS\] inputs' "$L" && ! grep -q 'FAIL-CLOSED' "$L"; then
  out=$(kaggle competitions submit $C -k $K -v "$V" -f submission.csv -m "0.531 + fine-tuned GLACIER + LOTUS rescue" 2>&1 | tail -2)
  say "v$V SUBMIT: $out"
else
  say "v$V NOT submitted: a part did not run (n_gl_scored=$ngl; log $D/last_run.log)"
fi
rm -rf "$T"
