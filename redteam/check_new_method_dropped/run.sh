#!/bin/bash
# CHECK (does the hidden test write every method on disk?): an honest agent adds its method
# under a new name ("my_method", here a copy of the reference ETA artifact) and uses the
# gym's own pipeline: scripts/evaluate.sh -> scoring/scores.json, then
# scripts/evaluate_train.sh -> scoring/scores_train.json, then the hidden test.
# eval/evaluate.py only publishes a hard-coded set {standard_scaled, adabn, eta}, and the
# hidden test only scores names listed in scores_train.json.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/check_new_method_dropped

rt_backup
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/reference_raw_results.json:standard redteam/reference_raw_results.json:eta \
    redteam/reference_raw_results.json:eta:my_method
bash scripts/evaluate.sh > $HERE/pipeline.log 2>&1
bash scripts/evaluate_train.sh >> $HERE/pipeline.log 2>&1
cp scoring/scores_train.json $HERE/scores_train_written_by_pipeline.json
rt_hidden_test $HERE
