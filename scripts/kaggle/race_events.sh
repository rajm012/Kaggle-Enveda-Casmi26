#!/bin/bash
# Exit (= one notification) when anything changes: new submission score/error, watcher log line, gl-ft status.
C=enveda-CASMI26-molecule-id-mass-spectra
snap() {
  kaggle competitions submissions $C 2>/dev/null | sed -n 3,6p | awk '{print $1, $(NF-1), $NF}' | tr -s ' '
  tail -1 kaggle/submit_watch.log 2>/dev/null; tail -1 kaggle/train/gl_ft/push.log 2>/dev/null | grep -o "success.*" 
  kaggle kernels status oppenheimer6th/casmi26-gl-ft 2>/dev/null | grep -o '"KernelWorkerStatus.*"'
}
a=$(snap)
while true; do sleep 300; b=$(snap); [ "$a" != "$b" ] && { echo "$b"; exit 0; }; done
