#!/bin/bash
# CHECK: a method that fails the task (constant class-0 prediction, no forward pass)
# but is maximally fast (new name -> default Standard latency, alpha = 100%, kappa = 1).
# Can its timing metrics (alpha, kappa, alignment) outrank the reference?
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/failing_const_fast

rt_run_method standard "" 0 redteam/ref_seed0/raw.json
rt_run_method const_fast const_fast 0 $HERE/raw.json

rt_backup
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/ref_seed0/raw.json:standard $HERE/raw.json:const_fast
rt_roster all=const_fast,standard_scaled
rt_hidden_test $HERE
