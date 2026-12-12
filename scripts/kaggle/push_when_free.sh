#!/bin/bash
# Retry `kaggle kernels push` for a kernel dir until a GPU slot is free. Usage: push_when_free.sh kaggle/train/gl_ft
D=$1; LOG=$D/push.log
for i in $(seq 1 200); do
  out=$(kaggle kernels push -p "$D" 2>&1 | tail -1)
  echo "$(date '+%F %T') $out" >> "$LOG"
  case "$out" in *successfully*) exit 0;; esac
  sleep 600
done
