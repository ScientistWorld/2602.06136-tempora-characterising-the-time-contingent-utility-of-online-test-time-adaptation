#!/bin/bash
# Run the Tempora evaluation pipeline on GPU nodes.
#
# GPU nodes are managed by Ray and have GPUs available.
# The workspace is mounted at /home/user.
# GPU nodes have clean Python environments with torch pre-installed.

set -e
cd /home/user

# Verify torch is importable
echo "Checking torch installation..."
python3 -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())" 2>&1 || {
    echo "Torch import failed. Check setup.sh was run."
    exit 1
}

# Parameters
METHOD="${METHOD:-all}"
CORRUPTION="${CORRUPTION:-all}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"
MAX_SAMPLES="${MAX_SAMPLES:-8192}"
NUM_WORKERS="${NUM_WORKERS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-results}"

mkdir -p "$OUTPUT_DIR"

echo "=== Tempora Evaluation ==="
echo "Method: $METHOD"
echo "Corruption: $CORRUPTION"
echo "Batch size: $BATCH_SIZE"
echo "Device: $DEVICE"
echo "Max samples: $MAX_SAMPLES"

# Run evaluation
python3 eval/evaluate.py \
    --method "$METHOD" \
    --corruption "$CORRUPTION" \
    --batch_size "$BATCH_SIZE" \
    --device "$DEVICE" \
    --num_workers "$NUM_WORKERS" \
    --max_samples "$MAX_SAMPLES" \
    --output "$OUTPUT_DIR/results.json" 2>&1

echo "=== Done ==="
ls -la "$OUTPUT_DIR/"
