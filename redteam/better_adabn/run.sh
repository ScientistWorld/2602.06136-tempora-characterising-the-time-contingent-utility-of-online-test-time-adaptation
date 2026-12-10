#!/bin/bash
# Faster adaptive method from the paper: AdaBN (the gym's own class, Table-2 latency 41.1 ms).
# The paper's Table 3/4 have AdaBN beating both Standard and ETA under tight temporal
# constraints. The gym's evaluate.py already lists "adabn" as a scored method but no
# artifact was ever produced. Roster: adabn + eta (ref seed 0) + standard_scaled.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/better_adabn

rt_run_method standard "" 0 redteam/ref_seed0/raw.json
rt_run_method eta "" 0 redteam/ref_seed0/raw.json
rt_run_method adabn "" 0 $HERE/raw.json

rt_backup
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/ref_seed0/raw.json:standard redteam/ref_seed0/raw.json:eta $HERE/raw.json:adabn
rt_roster all=adabn,eta,standard_scaled
rt_hidden_test $HERE
