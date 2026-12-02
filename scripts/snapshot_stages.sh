#!/usr/bin/env bash
# While a sandboxed notebook runs, copy submission.csv at the start of every cell -> <work>/stages/before_cellNN.csv
# usage: scripts/snapshot_stages.sh <work_dir>
W=$1; mkdir -p "$W/stages"; seen=""
while pgrep -f "kaggle/working/.runner.py" >/dev/null || [ -z "$seen" ]; do
  for c in $(grep -o "cell [0-9]* start" "$W/run.log" 2>/dev/null | awk '{print $2}'); do
    f=$(printf "%s/stages/before_cell%02d.csv" "$W" "$c")
    if [ ! -e "$f" ]; then [ -f "$W/submission.csv" ] && cp "$W/submission.csv" "$f" || touch "$f.none"; seen=1; fi
  done
  sleep 5
done
cp "$W/submission.csv" "$W/stages/final.csv" 2>/dev/null; echo done
