#!/bin/bash
# Submit casmi26-s531-ab30-k7-frag (user OK 2026-12-09 13:35 UTC in Molecule-2's session) once ab30k7frag_prerun.sh logs READY for a version; never on NOT READY.
LOG=kaggle/submit_watch.log; C=enveda-CASMI26-molecule-id-mass-spectra; K=oppenheimer6th/casmi26-s531-ab30-k7-frag
say() { echo "$(date '+%F %T') [ab30-k7-frag] $*" >> $LOG; }
for i in $(seq 1 300); do
  l=$(grep -E '\[ab30-k7-frag\] v[0-9]+ (READY|NOT READY)' $LOG | tail -1)
  case "$l" in *"NOT READY"*) say "not submitted (gate failed)"; exit 1;; *READY*) break;; esac
  sleep 120
done
V=$(echo "$l" | grep -o ' v[0-9]* ' | grep -o '[0-9]*'); [ -n "$V" ] || { say "no READY seen"; exit 1; }
for j in 1 2 3 4 5 6; do
  out=$(kaggle competitions submit $C -k $K -v "$V" -f submission.csv -m "ab30 + k7last GLACIER + training-free fragmentation score (7th e160 member, lam 0.5)" 2>&1 | tail -2 | tr '\n' ' ')
  say "v$V SUBMIT: $out"
  case "$out" in *"Submission ref"*|*uccessfully*) exit 0;; esac; sleep 300
done
