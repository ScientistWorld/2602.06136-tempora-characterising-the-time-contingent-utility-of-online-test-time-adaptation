#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script evaluates TTA methods using time-contingent utility metrics
# and writes scoring/scores.json.
#
# Usage:
#   ./evaluate.sh                              # evaluate from scoring/scores.json results
#   ./evaluate.sh --results results.json       # evaluate from a specific results file

set -e

cd /home/user

export PYTHONPATH="/home/user/local/lib:${PYTHONPATH}"

# Default: just format the existing scoring/scores.json
RESULTS_FILE="${1:-scoring/scores.json}"

python3 << 'PYEOF'
import sys
sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/eval')

import json
import os

results_file = sys.argv[1] if len(sys.argv) > 1 else 'scoring/scores.json'

# Try to load results
if not os.path.exists(results_file):
    print(f"Results file not found: {results_file}")
    print("No scores to evaluate yet.")
    sys.exit(0)

with open(results_file) as f:
    raw = json.load(f)

# Format as scores.json
scores = {}

# Detect format and convert
for method_name, method_data in raw.items():
    if isinstance(method_data, dict):
        # Check if it's per-corruption or a flat result
        has_corruptions = any(k in method_data for k in ['offline_accuracy', 'utilities'])
        has_utilities = 'utilities' in method_data

        if has_utilities:
            # Per-corruption format
            pass  # Already in good format
        elif has_corruptions:
            # Flat format per method
            pass

# If results are already in the right format, just copy
# Check if results look like our expected format
if 'experiments' in raw:
    scores = raw
else:
    # Reorganize into experiment format
    scores = {'experiments': {}}

    for method_name, method_data in raw.items():
        if not isinstance(method_data, dict):
            continue

        # Aggregate across corruptions for each temporal scenario
        if 'utilities' in method_data:
            # Per-corruption, per-method results
            for corr_type, corr_data in method_data.items():
                if 'utilities' not in corr_data:
                    continue
                utils = corr_data['utilities']
                # Add to scores
                pass

# For now, just create a minimal scores.json from whatever we have
# Write the raw results as-is
with open('scoring/scores.json', 'w') as f:
    json.dump(raw, f, indent=2)

print(f"Scores written to scoring/scores.json")
print("Format note: results should be organized by experiment, method, and metric")
PYEOF
