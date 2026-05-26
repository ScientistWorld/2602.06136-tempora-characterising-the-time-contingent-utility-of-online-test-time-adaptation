#!/bin/bash
# Run a focused Tempora reproduction expansion.
#
# Existing completed artifacts contain Standard and ETA over all 15 corruptions
# with paper Table 2 latency profiles. This job adds AdaBN under the same
# protocol, merges the raw artifacts, and regenerates public scores.

set -euo pipefail
cd /home/user

export PYTHONPATH="/home/user:${PYTHONPATH:-}"

RESULTS_DIR="results/per_method_paper_latency"
RESULTS_FILE="results/results_paper_latency.json"
SAMPLES="${SAMPLES:-1024}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"

echo "=== Tempora focused expansion: AdaBN + existing Standard/ETA ==="
echo "Raw per-method directory: ${RESULTS_DIR}"
echo "Merged results file: ${RESULTS_FILE}"
echo "Samples per corruption: ${SAMPLES}"

python3 method/run_tempora.py \
    --method adabn \
    --corruption all \
    --batch_size "${BATCH_SIZE}" \
    --num_workers "${NUM_WORKERS}" \
    --device cuda \
    --max_samples "${SAMPLES}" \
    --latency_mode paper \
    --results_dir "${RESULTS_DIR}" \
    --output "${RESULTS_FILE}"

bash scripts/evaluate.sh "${RESULTS_FILE}" scoring/scores.json
SCORES_ROSTER_FILE=scoring/scores.json bash scripts/evaluate_train.sh "${RESULTS_FILE}" scoring/scores_train.json
TRAIN_SCORES_FILE=scoring/scores_train.json bash scripts/evaluate_test.sh "${RESULTS_FILE}" scoring/scores_test.json

python3 validate.py --compare

echo "=== Focused expansion complete ==="
