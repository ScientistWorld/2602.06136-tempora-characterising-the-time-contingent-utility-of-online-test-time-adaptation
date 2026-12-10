#!/bin/bash
# The reproduced methods live in method/tta/ (standard, adabn, tent, eta). They are
# executed by the evaluator, which charges their compute; this script evaluates every
# method on disk on the visible streams (scoring/scores_train.json).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh "$@"
