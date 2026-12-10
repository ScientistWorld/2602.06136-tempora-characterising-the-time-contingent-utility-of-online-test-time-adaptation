#!/bin/bash
# Visible evaluation: runs every method file in method/tta/ on the train streams
# (8 corruption types, odd-numbered ImageNet-val images) and writes
# scoring/scores_train.json. Extra arguments are passed to eval/train/evaluate.py,
# e.g. --methods eta,adabn  --n-batches 16  --smoke  --output /tmp/s.json
set -euo pipefail
cd "$(dirname "$0")/.."
python3 eval/train/evaluate.py "$@"
