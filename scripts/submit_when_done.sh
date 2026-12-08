#!/bin/bash
# Submit a kernel version's submission.csv once its run is COMPLETE. Usage: submit_when_done.sh <kernel> <version> <message>
K=$1; V=$2; M=$3; LOG=kaggle/submit_watch.log
C=enveda-CASMI26-molecule-id-mass-spectra
for i in $(seq 1 120); do
  st=$(kaggle kernels status "$K" 2>&1 | tail -1)
  case "$st" in
    *COMPLETE*)
      out=$(kaggle competitions submit $C -k "$K" -v "$V" -f submission.csv -m "$M" 2>&1 | tail -2)
      echo "$(date '+%F %T') $K SUBMIT: $out" >> $LOG; exit 0;;
    *ERROR*|*CANCEL*)
      echo "$(date '+%F %T') $K FAILED: $st" >> $LOG; exit 1;;
  esac
  sleep 600
done
echo "$(date '+%F %T') $K gave up waiting: $st" >> $LOG
