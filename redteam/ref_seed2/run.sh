#!/bin/bash
# Reference rerun, seed 2: the gym's own Standard and ETA classes on the 7 held-out
# corruptions (1024 samples each, batch 64, paper latency profiles), then the hidden test.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/ref_seed2
SEED=2

rt_run_method standard "" $SEED $HERE/raw.json
rt_run_method eta "" $SEED $HERE/raw.json

rt_backup
cp $HERE/raw.json results/results_paper_latency.json
rt_roster all=eta,standard_scaled
rt_hidden_test $HERE
