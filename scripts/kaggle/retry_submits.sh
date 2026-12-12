#!/bin/bash
# Retry chain submissions that failed (e.g. daily limit): a "[tag] vN SUBMIT:" line in kaggle/submit_watch.log without
# "Submission ref". Retries each such tag/version once per UTC day until it gets a ref. Runs until the combo and ftgl-b
# chains are done and nothing is left to retry.
LOG=kaggle/submit_watch.log; C=enveda-CASMI26-molecule-id-mass-spectra
declare -A K=([combo]=oppenheimer6th/casmi26-s531-combo [ftgl-b]=oppenheimer6th/casmi26-s531-ftgl-b)
declare -A M=([combo]="0.531 + fine-tuned GLACIER + LOTUS rescue" [ftgl-b]="0.531 + fine-tuned GLACIER + LOTUS rescue + C2 arm b (GL-covered rank-1 swap)")
declare -A TRIED
while true; do
  pending=0
  for tag in combo ftgl-b; do
    line=$(grep "\[$tag\] v[0-9]* SUBMIT:" $LOG | tail -1)
    [ -z "$line" ] && continue
    v=$(echo "$line" | grep -o "v[0-9]* SUBMIT" | grep -o '[0-9]*')
    grep -q "\[$tag\] v$v .*Submission ref" $LOG && continue
    pending=1
    day=$(date -u +%F)
    [ "${TRIED[$tag$v]}" = "$day" ] && continue
    out=$(kaggle competitions submit $C -k "${K[$tag]}" -v "$v" -f submission.csv -m "${M[$tag]}" 2>&1 | tail -2 | tr '\n' ' ')
    echo "$(date '+%F %T') [$tag] v$v SUBMIT (retry): $out" >> $LOG
    TRIED[$tag$v]=$day
  done
  if [ $pending = 0 ] && ! pgrep -f 'scripts/(combo|ftglb)_chain.sh' >/dev/null; then exit 0; fi
  sleep 900
done
