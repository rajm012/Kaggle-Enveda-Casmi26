#!/bin/bash
set -u
cd /home/rajm012/Desktop/enveda-casmi26
LOG=/tmp/watch_final.log
COMP=enveda-CASMI26-molecule-id-mass-spectra
for i in $(seq 1 300); do
  date '+%F %T' >> "$LOG"
  for k in casmi26-repro-0523; do
    s=$(kaggle kernels status "oppenheimer6th/$k" 2>/dev/null | tail -1)
    echo "$k $s" >> "$LOG"
    case "$s" in
      *COMPLETE*) if [ ! -f "/tmp/submitted_$k" ]; then
          kaggle competitions submit -c "$COMP" -k "oppenheimer6th/$k/1" -f submission.csv -m "$k auto" >> "$LOG" 2>&1 && touch "/tmp/submitted_$k"
        fi ;;
    esac
  done
  touch /tmp/pushed_0525
  s=$(kaggle kernels status oppenheimer6th/casmi26-repro-0525-lotus 2>/dev/null | tail -1)
  echo "0525 $s" >> "$LOG"
  case "$s" in
    *COMPLETE*) if [ ! -f /tmp/submitted_0525 ]; then
        kaggle competitions submit -c "$COMP" -k oppenheimer6th/casmi26-repro-0525-lotus/1 -f submission.csv -m "0525 lotus rescue auto" >> "$LOG" 2>&1 && touch /tmp/submitted_0525
      fi ;;
  esac
  sleep 180
done
