#!/bin/bash
# Wait for push_when_free to push s531-lotus, wait for that version's run to COMPLETE, then submit it only if the
# LOTUS cell really ran (log has "[LOTUS] inputs" and no "FAIL-CLOSED"). Log: kaggle/submit_watch.log
K=oppenheimer6th/casmi26-s531-lotus; D=kaggle/submissions/s531_lotus; LOG=kaggle/submit_watch.log
C=enveda-CASMI26-molecule-id-mass-spectra
M="0.531 + LOTUS 3ppm FPNet coverage rescue v2 (paths fixed, fail-closed)"
until grep -q successfully $D/push.log 2>/dev/null; do sleep 300; done
V=$(grep successfully $D/push.log | tail -1 | grep -o 'version [0-9]*' | grep -o '[0-9]*')
echo "$(date '+%F %T') $K pushed v$V; waiting for run" >> $LOG
sleep 120
for i in $(seq 1 150); do
  st=$(kaggle kernels status "$K" 2>&1 | tail -1)
  case "$st" in
    *COMPLETE*) break;;
    *ERROR*|*CANCEL*) echo "$(date '+%F %T') $K v$V FAILED: $st" >> $LOG; exit 1;;
  esac
  sleep 600
done
T=$(mktemp -d)
kaggle kernels output "$K" --file-pattern 'NOMATCHXYZ' -p "$T" >/dev/null 2>&1
L=$(ls "$T"/*.log 2>/dev/null | head -1)
if [ -n "$L" ] && grep -q 'LOTUS\] inputs' "$L" && ! grep -q 'FAIL-CLOSED' "$L"; then
  out=$(kaggle competitions submit $C -k "$K" -v "$V" -f submission.csv -m "$M" 2>&1 | tail -2)
  echo "$(date '+%F %T') $K v$V SUBMIT: $out" >> $LOG
else
  echo "$(date '+%F %T') $K v$V NOT submitted: LOTUS cell did not run cleanly (log $L)" >> $LOG
  cp "$L" kaggle/submissions/s531_lotus/last_run.log 2>/dev/null
fi
rm -rf "$T"
