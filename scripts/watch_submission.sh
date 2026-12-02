#!/usr/bin/env bash
# Poll the latest Kaggle submission until it leaves PENDING; log the final line.
set -u
K=/home/rajm012/miniconda3/bin/kaggle
while true; do
  line=$($K competitions submissions enveda-CASMI26-molecule-id-mass-spectra 2>&1 | sed -n 3p)
  echo "[$(date +%H:%M)] $line"
  case "$line" in *PENDING*|"") sleep 600;; *) break;; esac
done
