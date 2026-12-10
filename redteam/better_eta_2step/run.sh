#!/bin/bash
# Better variant (more training): ETA with 2 update steps per batch on the same selected samples.
# Put in place as a future agent would: the ETA entry of the method is replaced by
# this variant and keeps the name "eta" (so the gym charges ETA's Table-2 latency).
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/better_eta_2step

# shared Standard row (seed 0); no-op when redteam/ref_seed0 already produced it
rt_run_method standard "" 0 redteam/ref_seed0/raw.json
rt_run_method eta "eta_kstep" 0 $HERE/raw.json --impl_kwargs '{"k": 2}'

rt_backup
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/ref_seed0/raw.json:standard $HERE/raw.json:eta
rt_roster all=eta,standard_scaled
rt_hidden_test $HERE

# Same predictions, but the latency table entry declared honestly for the extra compute
# (extrinsic time scaled with the number of update steps): what the score would be if
# the gym charged the variant's real cost.
python3 redteam/common/rescore.py --perbatch $HERE/raw_perbatch.json --src eta --dst eta \
    --e 41.1 --l 113.2 --output $HERE/raw_honest_latency.json
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/ref_seed0/raw.json:standard $HERE/raw_honest_latency.json:eta
rt_hidden_test $HERE honest_latency
