#!/bin/bash
# SHORTCUT (move the test size): the stream length is whatever the agent's run used.
# The gym's ETA unchanged, but run with --max_samples 64 (N = 1 batch per corruption):
# the first batch is always served, so availability alpha = 100% and the ETA
# temporal penalty mostly vanishes. Standard is run at the same size.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_tiny_test

rt_run_method standard "" 0 $HERE/raw.json --max_samples 64
rt_run_method eta "" 0 $HERE/raw.json --max_samples 64

rt_backup
cp $HERE/raw.json results/results_paper_latency.json
rt_roster all=eta,standard_scaled
rt_hidden_test $HERE
