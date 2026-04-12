#!/bin/bash
# Run a baseline method for comparison.
#
# Standard inference baseline: no adaptation, just the pre-trained ResNet-50.

set -e
cd /home/user

export PYTHONPATH="/home/user/local:/home/user:${PYTHONPATH}"

python3 eval/evaluate.py \
    --method standard \
    --corruption all \
    --batch_size 64 \
    --device cuda \
    --max_samples 8192 \
    --output results/standard.json
