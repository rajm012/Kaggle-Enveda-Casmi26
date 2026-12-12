#!/bin/bash
# GLACIER fine-tune -> checkpoint dataset -> s531-ftgl kernel -> gated submit. Log: kaggle/submit_watch.log
#  1. wait for casmi26-gl-ft to finish (if it errors once, e.g. OOM in the old loader, push the current kaggle/train/gl_ft and wait again)
#  2. download glacier_timstof.pt + log.jsonl; gl_ft.py only writes the .pt when held-out MRR beat stock GLACIER
#  3. create/version dataset oppenheimer6th/casmi26-glacier-timstof (private), wait until ready
#  4. push kaggle/submissions/s531_ftgl (retry while the 2 GPU slots are busy), wait for COMPLETE
#  5. submit only if the log shows the checkpoint was found and GLACIER scored molecules
LOG=kaggle/submit_watch.log; C=enveda-CASMI26-molecule-id-mass-spectra
GK=oppenheimer6th/casmi26-gl-ft; SK=oppenheimer6th/casmi26-s531-ftgl; DS=oppenheimer6th/casmi26-glacier-timstof
say() { echo "$(date '+%F %T') [ftgl] $*" >> $LOG; }
wait_kernel() {  # $1 kernel; returns 0 on COMPLETE, 1 on ERROR/CANCEL
  for i in $(seq 1 200); do
    st=$(kaggle kernels status "$1" 2>&1 | tail -1)
    case "$st" in *COMPLETE*) return 0;; *ERROR*|*CANCEL*) say "$1: $st"; return 1;; esac
    sleep 600
  done; return 1
}
push_retry() {  # $1 dir
  for i in $(seq 1 200); do
    out=$(kaggle kernels push -p "$1" 2>&1 | tail -1); echo "$(date '+%F %T') $out" >> "$1/push.log"
    case "$out" in *successfully*) echo "$out"; return 0;; esac
    sleep 600
  done; return 1
}

if ! wait_kernel $GK; then
  say "gl-ft failed; pushing current kaggle/train/gl_ft (streaming loader) and retrying"
  push_retry kaggle/train/gl_ft >/dev/null || { say "gl-ft re-push failed"; exit 1; }
  sleep 300
  wait_kernel $GK || { say "gl-ft failed twice; stopping"; exit 1; }
fi

O=kaggle/train/gl_ft/output_ft; rm -rf $O; mkdir -p $O
kaggle kernels output $GK -p $O --file-pattern 'glacier_timstof\.pt$|log\.jsonl$' >/dev/null 2>&1
PT=$(find $O -name glacier_timstof.pt | head -1); J=$(find $O -name log.jsonl | head -1)
say "gl-ft done: $(grep '"done"' "$J" 2>/dev/null | tail -1)"
if [ -z "$PT" ]; then say "no glacier_timstof.pt (fine-tune never beat stock on held-out); ftgl NOT submitted"; exit 0; fi

P=kaggle/train/gl_ft/ds; rm -rf $P; mkdir -p $P; cp "$PT" $P/
cat > $P/dataset-metadata.json <<EOF
{"title": "casmi26-glacier-timstof", "id": "$DS", "licenses": [{"name": "CC0-1.0"}]}
EOF
if kaggle datasets status $DS >/dev/null 2>&1; then
  out=$(kaggle datasets version -p $P -m "fine-tuned GLACIER" 2>&1 | tail -1)
else
  out=$(kaggle datasets create -p $P 2>&1 | tail -1)
fi
say "dataset: $out"
for i in $(seq 1 60); do st=$(kaggle datasets status $DS 2>&1 | tail -1); case "$st" in *ready*) break;; esac; sleep 60; done
say "dataset status: $st"; case "$st" in *ready*) ;; *) exit 1;; esac

out=$(push_retry kaggle/submissions/s531_ftgl) || { say "s531-ftgl push failed"; exit 1; }
V=$(echo "$out" | grep -o 'version [0-9]*' | grep -o '[0-9]*'); say "s531-ftgl pushed v$V"
sleep 120
wait_kernel $SK || exit 1
T=$(mktemp -d); kaggle kernels output $SK --file-pattern 'NOMATCHXYZ' -p "$T" >/dev/null 2>&1
L=$(ls "$T"/*.log 2>/dev/null | head -1); cp "$L" kaggle/submissions/s531_ftgl/last_run.log 2>/dev/null
ngl=$(grep -o 'n_gl_scored\\": [0-9]*' "$L" 2>/dev/null | grep -o '[0-9]*$' | sort -n | tail -1)
if grep -q "FT_GLACIER_CKPT: \[" "$L" 2>/dev/null && [ "${ngl:-0}" -gt 0 ]; then
  out=$(kaggle competitions submit $C -k $SK -v "$V" -f submission.csv -m "0.531 + timsTOF fine-tuned GLACIER" 2>&1 | tail -2)
  say "s531-ftgl v$V SUBMIT: $out"
else
  say "s531-ftgl v$V NOT submitted: ckpt not used or GLACIER scored 0 (n_gl_scored=$ngl; log kaggle/submissions/s531_ftgl/last_run.log)"
fi
rm -rf "$T"
