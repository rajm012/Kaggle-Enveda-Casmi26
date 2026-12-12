#!/usr/bin/env bash
# One-shot rare-NP rank-lock/unlock evaluation on the lab GPU (about 5 s).
set -euo pipefail
ssh "${BOX:?set BOX=user@host}" "${BOX_PY:-python} ${BOX_DIR:-casmi26}/obscure_d2_unlock_eval.py"
