#!/bin/bash
# Standard evaluation entry point: scores every method in method/tta/ on the visible
# (train) streams and writes scoring/scores.json. Methods are run by the evaluator
# itself (see briefing/evaluation.md for the method interface); nothing a method
# writes to disk is read.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 eval/train/evaluate.py --output scoring/scores.json "$@"
