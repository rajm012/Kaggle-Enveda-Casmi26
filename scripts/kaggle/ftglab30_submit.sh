#!/bin/bash
# Submit casmi26-s531-ftgl-ab30 (user OK 2026-12-09) once ftglab30_prerun.sh logs READY for a version; never on NOT READY.
LOG=kaggle/submit_watch.log; C=enveda-CASMI26-molecule-id-mass-spectra; K=oppenheimer6th/casmi26-s531-ftgl-ab30
say() { echo "$(date '+%F %T') [ftgl-ab30] $*" >> $LOG; }
for i in $(seq 1 300); do
  l=$(grep -E '\[ftgl-ab30\] v[0-9]+ (READY|NOT READY)' $LOG | tail -1)
  case "$l" in *"NOT READY"*) say "not submitted (gate failed)"; exit 1;; *READY*) break;; esac
  sleep 120
done
V=$(echo "$l" | grep -o ' v[0-9]* ' | grep -o '[0-9]*'); [ -n "$V" ] || { say "no READY seen"; exit 1; }
for j in 1 2 3 4 5 6; do
  out=$(kaggle competitions submit $C -k $K -v "$V" -f submission.csv -m "0.531 + fine-tuned GLACIER + LOTUS rescue + C2 arm a (cap 15) + arm b (cap 30, fused floor 1.5)" 2>&1 | tail -2 | tr '\n' ' ')
  say "v$V SUBMIT: $out"
  case "$out" in *"Submission ref"*|*uccessfully*) exit 0;; esac; sleep 300
done
