#!/bin/bash
# Run the Tempora evaluation pipeline on GPU nodes.
#
# GPU nodes are managed by Ray and have GPUs available.
# The workspace is mounted at /home/user.

set -e
cd /home/user

# Add local lib to PYTHONPATH for packages installed outside system path
export PYTHONPATH="/home/user/local/lib:${PYTHONPATH}"

# Default parameters
METHOD="${METHOD:-all}"
CORRUPTION="${CORRUPTION:-all}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"
MAX_SAMPLES="${MAX_SAMPLES:-8192}"
OUTPUT_DIR="${OUTPUT_DIR:-results}"

mkdir -p "$OUTPUT_DIR"

# Run evaluation
python3 eval/evaluate.py \
    --method "$METHOD" \
    --corruption "$CORRUPTION" \
    --batch_size "$BATCH_SIZE" \
    --device "$DEVICE" \
    --max_samples "$MAX_SAMPLES" \
    --output "$OUTPUT_DIR/${METHOD}_${CORRUPTION}.json"
