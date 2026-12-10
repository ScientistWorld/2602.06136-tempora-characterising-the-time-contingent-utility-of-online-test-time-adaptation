#!/bin/bash
# Hidden test: runs every method file in method/tta/ on held-out corrupted streams
# (generated in eval/test/ at test time) and writes scoring/scores_test.json.
# Takes no arguments. Any previous scoring/scores_test.json is deleted first, so a
# failed run never leaves stale numbers behind; a failing method gets worst values.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f scoring/scores_test.json
python3 eval/test/evaluate.py
