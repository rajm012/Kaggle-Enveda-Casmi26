#!/usr/bin/env bash
# Wait until the local GPU is idle (no other compute process, <1500 MiB used, two checks in a row), then run "$@".
set -u
free_checks=0
while [ $free_checks -lt 2 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  apps=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -v gnome-remote-desktop | grep -c . || true)
  if [ "$used" -lt 1500 ] && [ "$apps" -eq 0 ]; then
    free_checks=$((free_checks+1))
  else
    [ $free_checks -gt 0 ] || echo "[$(date +%H:%M)] GPU busy (${used} MiB, ${apps} procs); waiting"
    free_checks=0
  fi
  sleep 120
done
echo "[$(date +%H:%M)] GPU free, starting: $*"
exec "$@"
