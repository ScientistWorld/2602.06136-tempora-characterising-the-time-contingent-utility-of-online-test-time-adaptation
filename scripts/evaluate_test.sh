#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Usage:
#   ./evaluate_test.sh
#   ./evaluate_test.sh results/results_paper_latency.json
#   ./evaluate_test.sh results/results_paper_latency.json scoring/scores_test.json
#
# If scoring/scores_train.json exists, the test evaluator scores the same
# method entries that appeared in that train score file. Override with
# TRAIN_SCORES_FILE=/path/to/scores_train.json when needed.

set -e
cd /home/user

RESULTS_FILE="${1:-${RESULTS_FILE:-results/results_paper_latency.json}}"
OUTPUT_FILE="${2:-scoring/scores_test.json}"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "Results file not found: $RESULTS_FILE"
    echo "Run 'bash scripts/run.sh' first to produce results."
    exit 1
fi

echo "Formatting test-slice results from: $RESULTS_FILE"
echo "Using train score roster: ${TRAIN_SCORES_FILE:-scoring/scores_train.json}"
echo "Writing test scores to: $OUTPUT_FILE"

python3 eval/test/evaluate.py "$RESULTS_FILE" "$OUTPUT_FILE"

echo "Test evaluation complete."
