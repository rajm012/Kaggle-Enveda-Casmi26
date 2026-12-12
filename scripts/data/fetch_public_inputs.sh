#!/usr/bin/env bash
# Download the public datasets / kernel outputs the V66AG-lineage notebook mounts (skips ones already present).
# usage: scripts/data/fetch_public_inputs.sh kaggle/repro/repro_0517/kernel-metadata.json
set -u
K=${KAGGLE_BIN:-kaggle}
META=$1
for ds in $(python3 -c "import json,sys;print(' '.join(json.load(open('$META'))['dataset_sources']))"); do
  d=data/external/${ds/\//__}
  if [ -d "$d" ] && [ -n "$(ls -A "$d")" ]; then echo "have $ds"; continue; fi
  mkdir -p "$d"; echo "[$(date +%H:%M)] downloading $ds"
  $K datasets download "$ds" -p "$d" --unzip -q || echo "FAILED $ds"
done
for kr in $(python3 -c "import json;print(' '.join(json.load(open('$META')).get('kernel_sources',[])))"); do
  d=data/external/kernel__${kr/\//__}
  if [ -d "$d" ] && [ -n "$(ls -A "$d")" ]; then echo "have $kr"; continue; fi
  mkdir -p "$d"; echo "[$(date +%H:%M)] kernel output $kr"
  $K kernels output "$kr" -p "$d" -q || echo "FAILED $kr"
done
du -sh data/external/* | sort -h | tail -25
