#!/usr/bin/env bash
# Train fp_v1, then score v2f0 formulas (sequential so they never compete for RAM).
set -u
cd "$(dirname "$0")/../.."
.venv/bin/python -m src.train_fp --epochs 6 --out runs/fp_v1 > runs/fp_v1/train.log 2>&1
echo "train exit $?" >> runs/fp_v1/train.log
.venv/bin/python -m src.formula v2f0 > runs/formula_v2f0.log 2>&1
echo "formula exit $?" >> runs/formula_v2f0.log
