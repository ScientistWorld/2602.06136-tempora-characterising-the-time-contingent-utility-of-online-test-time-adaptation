#!/bin/bash
# Run the Tempora evaluation pipeline on GPU nodes.
#
# GPU nodes are managed by Ray and have GPUs available.
# The workspace is mounted at /home/user.
# GPU nodes have clean Python environments with torch pre-installed.

set -e
cd /home/user

# Add local packages to path
export PYTHONPATH="/home/user/local:${PYTHONPATH}"

# Verify torch is importable
echo "Checking torch installation..."
python3 -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())" 2>&1 || {
    echo "Torch import failed."
    exit 1
}

# Parameters
METHOD="${METHOD:-all}"
CORRUPTION="${CORRUPTION:-all}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"
MAX_SAMPLES="${MAX_SAMPLES:-8192}"
NUM_WORKERS="${NUM_WORKERS:-4}"

# Create output directory
mkdir -p results scoring

echo "=== Tempora Evaluation ==="
echo "Method: $METHOD"
echo "Corruption: $CORRUPTION"
echo "Batch size: $BATCH_SIZE"
echo "Device: $DEVICE"
echo "Max samples: $MAX_SAMPLES"

# Run evaluation
# evaluate.py outputs to results/results.json and results/scores.json
python3 eval/evaluate.py \
    --method "$METHOD" \
    --corruption "$CORRUPTION" \
    --batch_size "$BATCH_SIZE" \
    --device "$DEVICE" \
    --num_workers "$NUM_WORKERS" \
    --max_samples "$MAX_SAMPLES" \
    --output results/results.json 2>&1

echo "=== Done ==="
ls -la results/

# Copy the scores to scoring/scores.json
if [ -f results/scores.json ]; then
    cp results/scores.json scoring/scores.json
    echo "Scores copied to scoring/scores.json"
fi

# Also copy the raw results
if [ -f results/results.json ]; then
    echo "Raw results available at results/results.json"
fi
