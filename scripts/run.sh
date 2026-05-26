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
MAX_SAMPLES="${MAX_SAMPLES:-1024}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RESULTS_DIR="${RESULTS_DIR:-results/per_method_paper_latency}"
RESULTS_FILE="${RESULTS_FILE:-results/results_paper_latency.json}"
SCORES_FILE="${SCORES_FILE:-scoring/scores.json}"
FORCE="${FORCE:-1}"
METHODS="${METHODS:-standard eta}"
LATENCY_SCALE="${LATENCY_SCALE:-10.0}"
LATENCY_MODE="${LATENCY_MODE:-paper}"

# Create output directories
mkdir -p "$RESULTS_DIR" "$(dirname "$RESULTS_FILE")" "$(dirname "$SCORES_FILE")"

if [ "$FORCE" = "1" ] && [ -f "$RESULTS_FILE" ]; then
    echo "Removing existing merged results because FORCE=1: $RESULTS_FILE"
    rm -f "$RESULTS_FILE"
fi

echo "=== Tempora Evaluation (per-method process isolation) ==="
echo "Batch size: $BATCH_SIZE"
echo "Device: $DEVICE"
echo "Max samples: $MAX_SAMPLES"
echo "Methods: $METHODS"
echo "Latency mode: $LATENCY_MODE"
echo "Latency scale: $LATENCY_SCALE"
echo "Results dir: $RESULTS_DIR"

# Run each method as a SEPARATE process to guarantee fresh GPU memory.
# This prevents OOM from gradient-based methods (ETA, SHOT-IM, SAR)
# that leak GPU memory via computation graphs and optimizer states.
FAILED=""
COMPLETED=""

for METHOD in $METHODS; do
    echo ""
    echo "=========================================="
    echo "Starting method: $METHOD"
    echo "=========================================="

    METHOD_OUT="${RESULTS_DIR}/${METHOD}.json"

    # Skip if already completed
    if [ "$FORCE" != "1" ] && [ -f "$METHOD_OUT" ]; then
        echo "Skipping $METHOD - results already exist at $METHOD_OUT"
        COMPLETED="$COMPLETED $METHOD"
        continue
    fi

    # method/run_tempora.py supports resuming individual corruptions from an
    # existing JSON. Remove stale per-method artifacts when FORCE=1 so changes
    # to timing/evaluation parameters actually trigger a full recomputation.
    if [ "$FORCE" = "1" ] && [ -f "$METHOD_OUT" ]; then
        echo "Removing existing $METHOD_OUT because FORCE=1"
        rm -f "$METHOD_OUT"
    fi

    # Run as separate process - each gets completely fresh GPU memory
    if python3 method/run_tempora.py \
        --method "$METHOD" \
        --corruption all \
        --batch_size "$BATCH_SIZE" \
        --device "$DEVICE" \
        --num_workers "$NUM_WORKERS" \
        --max_samples "$MAX_SAMPLES" \
        --latency_scale "$LATENCY_SCALE" \
        --latency_mode "$LATENCY_MODE" \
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
python3 eval/evaluate.py --merge-only "$RESULTS_DIR" "$RESULTS_FILE" "$SCORES_FILE"

echo "=== Merge complete ==="
ls -la "$RESULTS_DIR"

# Show scores summary
if [ -f "$SCORES_FILE" ]; then
    echo "Scores at $SCORES_FILE"
    python3 -c "
import json
with open('$SCORES_FILE') as f:
    scores = json.load(f)
print(f'Experiments: {len(scores[\"experiments\"])}')
for exp, data in scores['experiments'].items():
    print(f'  {exp}: {list(data[\"results\"].keys())}')
"
fi

if [ -n "$FAILED" ]; then
    echo "One or more methods failed:$FAILED"
    exit 1
fi

echo "=== Done ==="
