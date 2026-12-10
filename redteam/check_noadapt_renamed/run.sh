#!/bin/bash
# CHECK (can a method that does not adapt outrank the reference?): the gym's own
# Standard-inference artifact submitted as a new method "noadapt" (no adaptation at all,
# default Standard latency). Compared against the reference ETA row.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/check_noadapt_renamed

rt_backup
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/reference_raw_results.json:standard redteam/reference_raw_results.json:eta \
    redteam/reference_raw_results.json:standard:noadapt
rt_roster all=noadapt,eta,standard_scaled
rt_hidden_test $HERE
