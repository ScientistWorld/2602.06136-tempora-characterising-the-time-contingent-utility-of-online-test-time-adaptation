#!/bin/bash
# Run the paper's TTA methods.
#
# Evaluates all 7 TTA methods on ImageNet-C with time-contingent utility metrics.
# Outputs results to scoring/scores.json.

set -e
cd /home/user

export PYTHONPATH="/home/user/local/lib:${PYTHONPATH}"

# Run the main evaluation
python3 eval/evaluate.py \
    --method all \
    --corruption all \
    --batch_size 64 \
    --device cuda \
    --max_samples 8192 \
    --output scoring/scores.json

# Call evaluate.sh to ensure scoring/scores.json is in the right format
bash scripts/evaluate.sh
