#!/bin/bash
# Pre-run kaggle/submissions/s531_ab30_k7_frag (ab30 + k7last GLACIER + fragmentation score as 7th e160 member, lam 0.5). Never submits.
# Does NOT submit: logs READY with the version when the log shows the ft checkpoint, GLACIER scores, clean LOTUS and arm 'b' with with_a true.
# Log: kaggle/submit_watch.log
LOG=kaggle/submit_watch.log; C=enveda-CASMI26-molecule-id-mass-spectra; K=oppenheimer6th/casmi26-s531-ab30-k7-frag; D=kaggle/submissions/s531_ab30_k7_frag
say() { echo "$(date '+%F %T') [ab30-k7-frag] $*" >> $LOG; }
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
T=$(mktemp -d)
for j in $(seq 1 12); do kaggle kernels output $K --file-pattern 'NOMATCHXYZ' -p "$T" >/dev/null 2>&1; L=$(ls "$T"/*.log 2>/dev/null | head -1); [ -s "$L" ] && break; sleep 300; done; cp "$L" $D/last_run.log 2>/dev/null
ngl=$(grep -o 'n_gl_scored\\": [0-9]*' "$L" 2>/dev/null | grep -o '[0-9]*$' | sort -n | tail -1)
if grep -q "FT_GLACIER_CKPT: \[.*casmi26-glacier-k7last" "$L" && [ "${ngl:-0}" -gt 0 ] && grep -q 'LOTUS\] inputs' "$L" && ! grep -q 'FAIL-CLOSED' "$L" \
   && grep -q 'arm\\": \\"b\\"' "$L" && grep -q 'with_a\\": true' "$L" && grep -q 'FRAG.*frag_status.*ok' "$L"; then
  say "v$V READY (not submitted): $(grep -o 'would fire[^\\]*' "$L" | tail -1)"
else
  say "v$V NOT READY: a part did not run (n_gl_scored=$ngl; log $D/last_run.log)"
fi
rm -rf "$T"
