#!/bin/bash
# Re-push repro-0531 after its stuck queued v1 was cancelled, then submit the new version when it completes.
# Waits until the fine-tune (gl-ft) has been re-pushed (a version >= 2), so it gets the next free GPU slot first.
until grep -Eq 'version ([2-9]|[0-9]{2,}) successfully' kaggle/train/gl_ft/push.log; do sleep 300; done
sleep 600
scripts/kaggle/push_when_free.sh kaggle/repro/repro_0531 || exit 1
V=$(grep successfully kaggle/repro/repro_0531/push.log | tail -1 | grep -o 'version [0-9]*' | grep -o '[0-9]*')
sleep 120
exec scripts/kaggle/submit_when_done.sh oppenheimer6th/casmi26-repro-0531 "$V" "exact copy of sanpier public 0.531 (neural rank-1 swap)"
