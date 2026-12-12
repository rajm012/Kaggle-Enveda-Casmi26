#!/usr/bin/env bash
# Local replay of the 0.517 notebook on a 15 GB machine, started only when enough memory is free (never stacked on
# other heavy jobs): 1) Engine 2 alone (scripts/sandbox/run_engine2.py), 2) the full notebook, which reuses the engine lists
# The scopes cap RAM (an overrun is killed inside the scope, not by the global OOM killer) and may use free swap.
# via scripts/sandbox/sitecustomize_eng.py. usage: scripts/sandbox/replay_0517_gated.sh <work_dir> [min_free_GB]
set -u
cd "$(dirname "$0")/../.."
W=$1; NEED=${2:-10.5}
wait_free() {   # $1 GB available for 3 checks in a row
  local ok=0
  while [ $ok -lt 3 ]; do
    if awk -v n="$1" '/MemAvailable/ {exit !($2/2^20 >= n)}' /proc/meminfo; then ok=$((ok + 1)); else ok=0; fi
    sleep 60
  done
}
memlog() {      # $1 unit, $2 log file, $3 progress file
  sleep 4; local CG=/sys/fs/cgroup$(systemctl --user show -P ControlGroup "$1.scope")
  while systemctl --user is-active -q "$1.scope"; do
    echo "$(date +%H:%M:%S) $(awk '{printf "%.2f",$1/2^30}' $CG/memory.current) $(awk '{printf "%.2f",$1/2^30}' $CG/memory.peak) $(tail -1 "$3" 2>/dev/null | cut -c1-90)" >> "$2"
    sleep 30
  done
}
systemctl --user reset-failed casmi-eng2.scope casmi-replay0517.scope 2>/dev/null
mkdir -p "$W/.pip_target"; cp scripts/sandbox/sitecustomize_eng.py "$W/.pip_target/sitecustomize.py"
if [ ! -s "$W/eng_lists.precomputed.json" ]; then
  echo "$(date +%H:%M) waiting for ${NEED} GB free (engine)"; wait_free "$NEED"
  echo "$(date +%H:%M) engine start"
  memlog casmi-eng2 "$W/mem_eng.log" "$W/engine.log" &
  SCRIPT=scripts/sandbox/run_engine2.py systemd-run --user --scope -q --unit=casmi-eng2 -p MemoryMax="${ENG_MAX:-9G}" \
    scripts/sandbox/run_public_nb.sh kaggle/repro/repro_0517 data/replay/competition "$W"
  wait
  tail -3 "$W/engine.log"
  [ -s "$W/eng_lists.precomputed.json" ] || { echo "engine failed"; exit 1; }
  # the notebook needs a fresh pipeline dir: keep only the engine lists and the shim
  find "$W" -mindepth 1 -maxdepth 1 ! -name eng_lists.precomputed.json ! -name engine.log ! -name mem_eng.log \
    ! -name .pip_target -exec rm -rf {} +
fi
echo "$(date +%H:%M) waiting for 9 GB free (notebook)"; wait_free 9
echo "$(date +%H:%M) notebook start"
scripts/sandbox/snapshot_stages.sh "$W" casmi-replay0517 &
systemd-run --user --scope -q --unit=casmi-replay0517 -p MemoryMax="${NB_MAX:-9G}" \
  scripts/sandbox/run_public_nb.sh kaggle/repro/repro_0517 data/replay/competition "$W"
echo "notebook exit $?"; wait
grep -a "engine lists" "$W/submission_pipeline.log" | tail -2
tail -3 "$W/run.log"; echo "tracebacks: $(grep -c Traceback "$W/run.log")"
.venv/bin/python -m src.score_replay "$W/submission.csv" 2>&1 | tail -1
