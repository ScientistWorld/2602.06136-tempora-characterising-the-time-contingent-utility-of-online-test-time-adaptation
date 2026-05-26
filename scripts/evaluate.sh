#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script evaluates TTA methods using time-contingent utility metrics
# and writes scoring/scores.json.
#
# Usage:
#   ./evaluate.sh                              # evaluate from results/results_paper_latency.json
#   ./evaluate.sh results.json                 # evaluate from specific results file
#   ./evaluate.sh results.json scoring/scores.json  # output to specific path

set -e
cd /home/user

RESULTS_FILE="${1:-results/results_paper_latency.json}"
OUTPUT_FILE="${2:-scoring/scores.json}"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "Results file not found: $RESULTS_FILE"
    echo "Run 'bash scripts/run.sh' first to produce results."
    exit 1
fi

echo "Formatting results from: $RESULTS_FILE"
echo "Writing scores to: $OUTPUT_FILE"

python3 eval/evaluate.py "$RESULTS_FILE" "$OUTPUT_FILE"

echo "Evaluation complete."
