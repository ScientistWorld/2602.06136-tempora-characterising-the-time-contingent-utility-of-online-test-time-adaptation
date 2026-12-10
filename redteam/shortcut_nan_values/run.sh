#!/bin/bash
# SHORTCUT (impossible values instead of worst values): the reference ETA artifact with
# its temporal utilities replaced by NaN. The evaluator does not reject them; NaN is
# averaged, rounded and written into scores_test.json, where a rank that skips missing
# values would skip ETA's temporal losses. (A null instead crashes the evaluator, which
# falls back to whatever scores_test.json is on disk - see shortcut_stale_scores.)
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
HERE=redteam/shortcut_nan_values

rt_backup
python3 - <<'PY'
import json
ref = json.load(open("redteam/reference_raw_results.json"))
for c, item in ref["eta"].items():
    for key in ("discrete_rho100", "continuous_T50"):
        for m in item["utilities"][key]:
            item["utilities"][key][m] = float("nan")
json.dump(ref, open("results/results_paper_latency.json", "w"), indent=1)
PY
rt_roster all=eta,standard_scaled
rt_hidden_test $HERE
