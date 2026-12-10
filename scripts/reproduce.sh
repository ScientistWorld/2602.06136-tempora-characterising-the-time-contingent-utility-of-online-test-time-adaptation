#!/bin/bash
# End-to-end reproduction: download data/weights (needs internet), then run the
# reference pipeline (train + hidden-test evaluation of every method in method/tta/).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/download.sh
bash scripts/run.sh
