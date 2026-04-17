#!/bin/bash
# Run the Tempora evaluation pipeline on GPU nodes.
#
# GPU nodes are managed by Ray and have GPUs available.
# The workspace is mounted at /home/user.
# GPU nodes have clean Python environments with torch pre-installed.

set -e
cd /home/user

# Torch is installed in the system Python (via container.def)
export PYTHONPATH="/home/user:${PYTHONPATH}"

# Verify torch is importable
echo "Checking torch installation..."
python3 -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())" 2>&1 || {
    echo "Torch import failed."
    exit 1
}

# Parameters
BATCH_SIZE="${BATCH_SIZE:-32}"
DEVICE="${DEVICE:-cuda}"
MAX_SAMPLES="${MAX_SAMPLES:-2048}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RESULTS_DIR="results/per_method"

# Create output directories
mkdir -p results/per_method scoring

echo "=== Tempora Evaluation (per-method process isolation) ==="
echo "Batch size: $BATCH_SIZE"
echo "Device: $DEVICE"
echo "Max samples: $MAX_SAMPLES"

# Run each method as a SEPARATE process to guarantee fresh GPU memory.
# This prevents OOM from gradient-based methods (ETA, SHOT-IM, SAR)
# that leak GPU memory via computation graphs and optimizer states.
METHODS="standard adabn lame neo tent eta shot_im sar"
FAILED=""
COMPLETED=""

for METHOD in $METHODS; do
    echo ""
    echo "=========================================="
    echo "Starting method: $METHOD"
    echo "=========================================="

    METHOD_OUT="results/per_method/${METHOD}.json"

    # Skip if already completed
    if [ -f "$METHOD_OUT" ]; then
        echo "Skipping $METHOD - results already exist at $METHOD_OUT"
        COMPLETED="$COMPLETED $METHOD"
        continue
    fi

    # Run as separate process - each gets completely fresh GPU memory
    if python3 eval/evaluate.py \
        --method "$METHOD" \
        --corruption all \
        --batch_size "$BATCH_SIZE" \
        --device "$DEVICE" \
        --num_workers "$NUM_WORKERS" \
        --max_samples "$MAX_SAMPLES" \
        --output "$METHOD_OUT" 2>&1; then
        echo "Method $METHOD completed successfully."
        COMPLETED="$COMPLETED $METHOD"
    else
        echo "Method $METHOD FAILED (exit code $?)"
        FAILED="$FAILED $METHOD"
    fi
done

echo ""
echo "=========================================="
echo "Merging results..."
echo "=========================================="
echo "Completed:$COMPLETED"
echo "Failed:$FAILED"

# Merge all per-method results into final scores.json
python3 eval/evaluate.py --merge_only results/per_method --output results/results.json

echo "=== Done ==="
ls -la results/per_method/

# Show scores summary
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
