#!/bin/bash
# Non-adaptive baseline (standard inference) on the visible streams.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh --methods standard --output scoring/scores_baseline.json "$@"
