#!/usr/bin/env bash
# Block until MemAvailable >= $1 GB on two checks 60 s apart (keeps heavy jobs from stacking up in RAM).
need=$(( $1 * 1024 * 1024 )); ok=0
while [ $ok -lt 2 ]; do
  avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  if [ "$avail" -ge "$need" ]; then ok=$((ok+1)); else ok=0; fi
  sleep 60
done
