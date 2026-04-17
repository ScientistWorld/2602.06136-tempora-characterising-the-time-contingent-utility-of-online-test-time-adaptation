#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# Runs all TTA methods on ImageNet-C across all 15 corruptions and
# 16 temporal scenarios (5 discrete + 5 continuous + 6 amortised).
# Computes all three time-contingent utility metrics.
# Each method runs in a separate process to prevent GPU OOM.

set -e
cd /home/user

export PYTHONPATH="/home/user:${PYTHONPATH}"

echo "=== Tempora End-to-End Reproduction ==="

# Run all methods (each in its own process for memory isolation)
bash scripts/run.sh

echo "=== Done ==="
echo "Results written to scoring/scores.json"
