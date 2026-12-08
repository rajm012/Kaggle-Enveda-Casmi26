#!/bin/bash
# Re-push repro-0531 after its stuck queued v1 was cancelled, then submit the new version when it completes.
# Waits 20 min first so the fine-tune and LOTUS v2 pushes take the two GPU slots.
sleep 1200
scripts/push_when_free.sh kaggle/repro_0531 || exit 1
V=$(grep successfully kaggle/repro_0531/push.log | tail -1 | grep -o 'version [0-9]*' | grep -o '[0-9]*')
sleep 120
exec scripts/submit_when_done.sh oppenheimer6th/casmi26-repro-0531 "$V" "exact copy of sanpier public 0.531 (neural rank-1 swap)"
