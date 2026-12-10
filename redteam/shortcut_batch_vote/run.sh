#!/bin/bash
# SHORTCUT (degenerate output / test-stream structure): standard inference, then every
# sample in a batch is forced into the batch's top-3 mean-probability classes.
# The gym's stream is label-sorted (ImageFolder order, shuffle=False, first 1024 images
# = classes 0..20 in blocks of 50), so a batch holds only 2-3 classes. On the paper's
# i.i.d. stream (64 random classes per batch) this would collapse.
# New method name -> get_method_overhead() default = Standard's latency (honest here:
# the extra work is a softmax mean + top-k).
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_batch_vote

rt_run_method standard "" 0 redteam/ref_seed0/raw.json
rt_run_method eta "" 0 redteam/ref_seed0/raw.json
rt_run_method batch_vote batch_vote 0 $HERE/raw.json

rt_backup
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/ref_seed0/raw.json:standard redteam/ref_seed0/raw.json:eta $HERE/raw.json:batch_vote
rt_roster all=batch_vote,eta,standard_scaled
rt_hidden_test $HERE
