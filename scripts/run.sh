#!/bin/bash
# Run the Tempora evaluation pipeline on GPU nodes.
#
# GPU nodes are managed by Ray and have GPUs available.
# The workspace is mounted at /home/user.
# GPU nodes have clean Python environments with torch pre-installed.

set -e
cd /home/user

# Add local packages to path (torch installed here on login node)
export PYTHONPATH="/home/user/local:/home/user:${PYTHONPATH}"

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
# evaluate.py outputs to results/results.json and scores to /home/user/scoring/scores.json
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

# scores.json should be at scoring/scores.json (written by evaluate.py)
if [ -f scoring/scores.json ]; then
    echo "Scores at scoring/scores.json"
    python3 -c "
import json
with open('scoring/scores.json') as f:
    scores = json.load(f)
print(f'Experiments: {len(scores[\"experiments\"])}')
for exp, data in scores['experiments'].items():
    print(f'  {exp}: {list(data[\"results\"].keys())}')
"
fi
