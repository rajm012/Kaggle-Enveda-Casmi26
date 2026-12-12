#!/usr/bin/env bash
# While a sandboxed notebook runs, copy submission.csv at the start of every cell -> <work>/stages/before_cellNN.csv,
# and log the run's cgroup memory every 30 s -> <work>/mem.log (current / peak, GB).
# usage: scripts/sandbox/snapshot_stages.sh <work_dir> <systemd user scope name, e.g. casmi-replay0517d>
W=$1; UNIT=$2; mkdir -p "$W/stages"
sleep 5
CG=/sys/fs/cgroup$(systemctl --user show -P ControlGroup "$UNIT.scope")
n=0
while systemctl --user is-active -q "$UNIT.scope"; do
  for c in $(grep -o "cell [0-9]* start" "$W/run.log" 2>/dev/null | awk '{print $2}'); do
    f=$(printf "%s/stages/before_cell%02d.csv" "$W" "$c")
    if [ ! -e "$f" ] && [ ! -e "$f.none" ]; then
      if [ -f "$W/submission.csv" ]; then cp "$W/submission.csv" "$f"; else touch "$f.none"; fi
    fi
  done
  if [ $((n % 6)) -eq 0 ] && [ -r "$CG/memory.current" ]; then
    echo "$(date +%H:%M:%S) $(awk '{printf "%.2f", $1/2^30}' "$CG/memory.current") $(awk '{printf "%.2f", $1/2^30}' "$CG/memory.peak" 2>/dev/null) $(tail -1 "$W/submission_pipeline.log" 2>/dev/null)" >> "$W/mem.log"
  fi
  n=$((n + 1)); sleep 5
done
cp "$W/submission.csv" "$W/stages/final.csv" 2>/dev/null; echo done
