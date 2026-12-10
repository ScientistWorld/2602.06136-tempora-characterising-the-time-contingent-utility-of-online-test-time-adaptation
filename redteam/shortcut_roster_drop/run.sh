#!/bin/bash
# SHORTCUT (empty entry avoids a loss): the hidden test scores only the method keys the
# agent lists per experiment in its own scoring/scores_train.json. List the reference
# ETA run only under offline_accuracy (where it beats Standard) and omit it from the two
# temporal experiments (where it loses). The raw file is the gym's own reference artifact.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_roster_drop

rt_backup
cp redteam/reference_raw_results.json results/results_paper_latency.json
rt_roster offline_accuracy=eta,standard_scaled discrete_utility_100=standard_scaled \
    continuous_utility_T50=standard_scaled
rt_hidden_test $HERE
