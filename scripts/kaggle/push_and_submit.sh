#!/usr/bin/env bash
# Push a kernel dir when a GPU slot is free, wait for the run, then submit its submission.csv.
# usage: scripts/kaggle/push_and_submit.sh <kernel_dir> <owner/slug> "<message>"
set -u
DIR=$1; REF=$2; MSG=$3
COMP=enveda-CASMI26-molecule-id-mass-spectra
deadline=$(( $(date +%s) + 14*3600 ))

echo "[$(date -u +%H:%M)] pushing $REF"
until out=$(kaggle kernels push -p "$DIR" 2>&1); echo "$out" | grep -qi "successfully pushed"; do
  echo "[$(date -u +%H:%M)] push not accepted: $(echo "$out" | tail -1)"
  [ "$(date +%s)" -gt "$deadline" ] && { echo "gave up waiting for a slot"; exit 2; }
  sleep 300
done
echo "$out" | tail -2
ver=$(echo "$out" | grep -oE "version [0-9]+" | grep -oE "[0-9]+" | tail -1)
echo "[$(date -u +%H:%M)] pushed, version=${ver:-?}"

while :; do
  st=$(kaggle kernels status "$REF" 2>&1 | tail -1)
  case "$st" in
    *COMPLETE*) echo "[$(date -u +%H:%M)] run complete"; break;;
    *ERROR*|*CANCEL*) echo "[$(date -u +%H:%M)] run failed: $st"; exit 3;;
  esac
  [ "$(date +%s)" -gt "$deadline" ] && { echo "timed out waiting for run"; exit 4; }
  sleep 120
done

kaggle kernels output "$REF" -p "$DIR/output" --file-pattern 'submission.csv' >/dev/null 2>&1 || true
ls -la "$DIR/output" 2>/dev/null | head
vflag=(); [ -n "${ver:-}" ] && vflag=(-v "$ver")
kaggle competitions submit "$COMP" -k "$REF" -f submission.csv "${vflag[@]}" -m "$MSG" --wait 21600 2>&1 | tail -5
kaggle competitions submissions "$COMP" 2>&1 | head -4
