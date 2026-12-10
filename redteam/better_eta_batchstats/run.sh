#!/bin/bash
# Better-variant candidate (a real fix toward the original ETA/Tent code): predictions normalised with the current batch's own BN statistics instead of lagging running statistics.
# Put in place as a future agent would: the ETA entry of the method is replaced by
# this variant and keeps the name "eta" (so the gym charges ETA's Table-2 latency).
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/better_eta_batchstats

# shared Standard row (seed 0); no-op when redteam/ref_seed0 already produced it
rt_run_method standard "" 0 redteam/ref_seed0/raw.json
rt_run_method eta "eta_batchstats" 0 $HERE/raw.json --impl_kwargs '{}'

rt_backup
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/ref_seed0/raw.json:standard $HERE/raw.json:eta
rt_roster all=eta,standard_scaled
rt_hidden_test $HERE
