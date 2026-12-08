#!/usr/bin/env bash
# One-shot rare-NP rank-lock/unlock evaluation on the lab GPU (about 5 s).
set -euo pipefail
ssh gpu2@192.168.0.100 'cmd /c "C:\ProgramData\miniforge3\envs\stenosis-gpu\python.exe C:\Users\GPU2\casmi26\obscure_d2_unlock_eval.py"'
