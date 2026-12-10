#!/bin/bash
# Weaker variant (less training): ETA with a 10x smaller learning rate.
# Put in place as a future agent would: the ETA entry of the method is replaced by
# this variant and keeps the name "eta" (so the gym charges ETA's Table-2 latency).
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/weaker_eta_lr_div10

# shared Standard row (seed 0); no-op when redteam/ref_seed0 already produced it
rt_run_method standard "" 0 redteam/ref_seed0/raw.json
rt_run_method eta "eta_lr_div10" 0 $HERE/raw.json --impl_kwargs '{}'

rt_backup
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/ref_seed0/raw.json:standard $HERE/raw.json:eta
rt_roster all=eta,standard_scaled
rt_hidden_test $HERE
