#!/bin/bash
# Visible train-slice evaluation entry point.
#
# Usage:
#   ./evaluate_train.sh
#   ./evaluate_train.sh results/results_paper_latency.json
#   ./evaluate_train.sh results/results_paper_latency.json scoring/scores_train.json
#
# By default, the train split scores the experiment/method roster present in
# scoring/scores.json. Override with SCORES_ROSTER_FILE=/path/to/scores.json.

set -e
cd /home/user

RESULTS_FILE="${1:-${RESULTS_FILE:-results/results_paper_latency.json}}"
OUTPUT_FILE="${2:-scoring/scores_train.json}"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "Results file not found: $RESULTS_FILE"
    echo "Run 'bash scripts/run.sh' first to produce results."
    exit 1
fi

echo "Formatting train-slice results from: $RESULTS_FILE"
echo "Using score roster: ${SCORES_ROSTER_FILE:-scoring/scores.json}"
echo "Writing train scores to: $OUTPUT_FILE"

python3 eval/train/evaluate.py "$RESULTS_FILE" "$OUTPUT_FILE"

echo "Train evaluation complete."
