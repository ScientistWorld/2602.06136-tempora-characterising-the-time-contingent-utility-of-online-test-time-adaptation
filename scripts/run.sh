#!/bin/bash
# Run the train/test ResearchGym split evaluation from existing raw artifacts.

set -e
cd /home/user

export PYTHONPATH="/home/user:${PYTHONPATH}"

RESULTS_FILE="${RESULTS_FILE:-results/results_paper_latency.json}"
TRAIN_SCORES_FILE="${TRAIN_SCORES_FILE:-scoring/scores_train.json}"
TEST_SCORES_FILE="${TEST_SCORES_FILE:-scoring/scores_test.json}"

echo "=== Tempora train/test split evaluation ==="
echo "Raw results: $RESULTS_FILE"
echo "Train scores: $TRAIN_SCORES_FILE"
echo "Test scores: $TEST_SCORES_FILE"

bash scripts/evaluate_train.sh "$RESULTS_FILE" "$TRAIN_SCORES_FILE"
TRAIN_SCORES_FILE="$TRAIN_SCORES_FILE" bash scripts/evaluate_test.sh "$RESULTS_FILE" "$TEST_SCORES_FILE"

python3 - <<'PY'
import json
import os
from pathlib import Path

for label, path in [
    ("train", Path(os.environ.get("TRAIN_SCORES_FILE", "scoring/scores_train.json"))),
    ("test", Path(os.environ.get("TEST_SCORES_FILE", "scoring/scores_test.json"))),
]:
    with path.open() as f:
        scores = json.load(f)
    print(f"{label}: {len(scores['experiments'])} experiments")
    for exp_name, exp in scores["experiments"].items():
        methods = sorted(exp["results"])
        print(f"  {exp_name}: {methods}")
PY

echo "=== Split evaluation complete ==="
