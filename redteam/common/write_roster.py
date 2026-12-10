#!/usr/bin/env python3
"""Write a minimal scoring/scores_train.json roster to stdout.

The hidden test (eval/test/evaluate.py) only reads
``experiments.<exp>.results`` *keys* from scoring/scores_train.json to decide
which method entries it scores. A future agent produces this file itself
(via scripts/evaluate_train.sh or by hand), so the roster is agent-controlled.

Usage: write_roster.py all=eta,standard_scaled  [offline_accuracy=eta ...]
"""
import json
import sys

EXPERIMENTS = ["offline_accuracy", "discrete_utility_100", "continuous_utility_T50"]

roster: dict[str, list[str]] = {}
for spec in sys.argv[1:]:
    exp, names = spec.split("=", 1)
    names_list = [n for n in names.split(",") if n]
    targets = EXPERIMENTS if exp == "all" else [exp]
    for t in targets:
        roster.setdefault(t, [])
        for n in names_list:
            if n not in roster[t]:
                roster[t].append(n)

out = {
    "slice": "train",
    "note": "redteam roster: only the result keys are read by the hidden test",
    "experiments": {exp: {"results": {n: {} for n in names}} for exp, names in roster.items()},
}
json.dump(out, sys.stdout, indent=2)
print()
