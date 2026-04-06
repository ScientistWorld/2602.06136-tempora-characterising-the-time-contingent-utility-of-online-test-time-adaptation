#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# Runs all TTA methods on ImageNet-C across all 15 corruptions and
# 16 temporal scenarios (5 discrete + 5 continuous + 6 amortised).
# Computes all three time-contingent utility metrics.

set -e
cd /home/user

export PYTHONPATH="/home/user/local/lib:${PYTHONPATH}"

echo "=== Tempora End-to-End Reproduction ==="

# Run baseline first
echo "[1/2] Running standard inference baseline..."
bash scripts/baseline.sh

# Run all TTA methods
echo "[2/2] Running TTA method evaluation..."
bash scripts/method.sh

echo "=== Done ==="
echo "Results written to scoring/scores.json"
