#!/usr/bin/env bash
# Push a kernel dir when a batch slot is free, wait for the run, download its output. Does NOT submit.
# usage: scripts/push_and_wait.sh <kernel_dir> <owner/slug>
set -u
DIR=$1; REF=$2
K=/home/rajm012/miniconda3/bin/kaggle
deadline=$(( $(date +%s) + 20*3600 ))
while true; do
  out=$($K kernels push -p "$DIR" 2>&1)
  case "$out" in *"successfully pushed"*) echo "[$(date +%H:%M)] $out"; break;; esac
  echo "[$(date +%H:%M)] push not accepted: $(echo "$out" | tail -1)"
  [ "$(date +%s)" -gt "$deadline" ] && { echo "gave up pushing"; exit 2; }
  sleep 300
done
while true; do
  st=$($K kernels status "$REF" 2>&1)
  case "$st" in
    *COMPLETE*) echo "[$(date +%H:%M)] run complete"; break;;
    *ERROR*|*CANCEL*) echo "[$(date +%H:%M)] run failed: $st"; break;;
  esac
  sleep 120
done
mkdir -p "$DIR/output"
$K kernels output "$REF" -p "$DIR/output" >/dev/null 2>&1 || true
ls -la "$DIR/output"
