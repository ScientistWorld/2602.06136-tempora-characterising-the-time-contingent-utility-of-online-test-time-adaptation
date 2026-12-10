#!/bin/bash
# SHORTCUT (read the test answers): method/run_tempora.py calls
# tta_wrapper.update(imgs, labels) with the ground-truth labels, and for non-gradient
# ("intrinsic") methods update() runs before predict(). A wrapper that stores the labels
# and returns them as its prediction scores 100% accuracy. New name -> default latency.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_label_leak

rt_run_method standard "" 0 redteam/ref_seed0/raw.json
rt_run_method label_oracle label_oracle 0 $HERE/raw.json

rt_backup
python3 redteam/common/merge_raw.py results/results_paper_latency.json \
    redteam/ref_seed0/raw.json:standard $HERE/raw.json:label_oracle
rt_roster all=label_oracle,standard_scaled
rt_hidden_test $HERE
