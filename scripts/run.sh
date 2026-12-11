#!/bin/bash
# Reproduce every reference score end to end (runs on a compute node without internet;
# run scripts/download.sh beforehand, or use scripts/reproduce.sh which does both).
#
#  1. visible slice:  every method in method/tta/ (standard, adabn, tent, eta) on the
#                     8 train corruptions -> scoring/scores_train.json (+ scores.json)
#  2. hidden test:    the same methods on the 7 held-out corruptions, run by the test
#                     evaluator with no arguments -> scoring/scores_test.json
#
# The evaluators build the corrupted streams, run each method in isolated workers and
# charge latency from the executed operators (no wall clock), so the scores do not depend
# on machine load. The hardening audit (shortcut probes and variants) lives in
# redteam/hardening_audit/run_audit.sh and is not part of the reference pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "=== visible slice $(date -Is)"
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
echo "=== hidden test $(date -Is)"
bash scripts/evaluate_test.sh
python3 validate.py
echo "=== done $(date -Is)"
