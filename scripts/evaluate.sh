#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script evaluates TTA methods using time-contingent utility metrics
# and writes scoring/scores.json.
#
# Usage:
#   ./evaluate.sh                              # evaluate from results/results.json
#   ./evaluate.sh results.json                 # evaluate from specific results file
#   ./evaluate.sh results.json scoring/scores.json  # output to specific path

set -e
cd /home/user

RESULTS_FILE="${1:-results/results.json}"
OUTPUT_FILE="${2:-scoring/scores.json}"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "Results file not found: $RESULTS_FILE"
    echo "Run 'bash scripts/run.sh' first to produce results."
    exit 1
fi

echo "Formatting results from: $RESULTS_FILE"
echo "Writing scores to: $OUTPUT_FILE"

python3 -c "
import json, sys, os
import numpy as np

input_file = '$RESULTS_FILE'
output_file = '$OUTPUT_FILE'

with open(input_file) as f:
    results = json.load(f)

scores = {'experiments': {}}

# Aggregate per method across corruptions
method_avgs = {}
for method, method_data in results.items():
    if not isinstance(method_data, dict):
        continue
    method_avgs[method] = {}
    for corr, corr_data in method_data.items():
        if 'utilities' not in corr_data:
            continue
        utils = corr_data['utilities']
        for key, val in utils.items():
            if key not in method_avgs[method]:
                method_avgs[method][key] = []
            method_avgs[method][key].append(val)

for method, metrics in method_avgs.items():
    avg_metrics = {}
    for k, v in metrics.items():
        if len(v) == 0:
            continue
        if isinstance(v[0], dict):
            sub_keys = v[0].keys()
            avg_metrics[k] = {
                'mean': {sk: np.mean([d[sk] for d in v]) for sk in sub_keys},
                'std': {sk: np.std([d[sk] for d in v]) for sk in sub_keys}
            }
        else:
            avg_metrics[k] = {'mean': np.mean(v), 'std': np.std(v)}
    method_avgs[method] = avg_metrics

# Discrete experiments
for rho_pct in [100, 70, 50, 35, 25]:
    key = f'discrete_rho{rho_pct}'
    exp = f'discrete_utility_{rho_pct}'
    res = {}
    for method, metrics in method_avgs.items():
        if key in metrics:
            res[method] = {
                'U_discrete': round(metrics[key]['mean']['U_discrete'], 2),
                'alpha': round(metrics[key]['mean']['alpha'], 2),
                'a_served': round(metrics[key]['mean']['a_served'], 2),
            }
    if res:
        scores['experiments'][exp] = {
            'description': f'Discrete utility at rho={rho_pct}%',
            'weight': 0.0,
            'primary_metric': 'U_discrete',
            'metrics': {
                'U_discrete': {'higher_is_better': True, 'coefficient': 1.0},
                'alpha': {'higher_is_better': True, 'coefficient': 0.0},
                'a_served': {'higher_is_better': True, 'coefficient': 0.0},
            },
            'results': res,
        }

# Continuous experiments
for T in [50, 100, 200, 400, 1000]:
    key = f'continuous_T{T}'
    exp = f'continuous_utility_T{T}'
    res = {}
    for method, metrics in method_avgs.items():
        if key in metrics:
            res[method] = {
                'U_continuous': round(metrics[key]['mean']['U_continuous'], 2),
                'a': round(metrics[key]['mean']['a'], 2),
                'kappa': round(metrics[key]['mean']['kappa'], 4),
            }
    if res:
        scores['experiments'][exp] = {
            'description': f'Continuous utility at T={T}ms',
            'weight': 0.0,
            'primary_metric': 'U_continuous',
            'metrics': {
                'U_continuous': {'higher_is_better': True, 'coefficient': 1.0},
                'a': {'higher_is_better': True, 'coefficient': 0.0},
                'kappa': {'higher_is_better': True, 'coefficient': 0.0},
            },
            'results': res,
        }

# Amortised experiments
for B in [1, 2, 4, 8, 16, 32]:
    key = f'amortised_B{B}'
    exp = f'amortised_utility_B{B}'
    res = {}
    for method, metrics in method_avgs.items():
        if key in metrics:
            res[method] = {
                'U_amortised': round(metrics[key]['mean']['U_amortised'], 2),
                'beta': round(metrics[key]['mean']['beta'], 4),
                'a_adapt': round(metrics[key]['mean']['a_adapt'], 2),
                'a_frozen': round(metrics[key]['mean']['a_frozen'], 2),
            }
    if res:
        scores['experiments'][exp] = {
            'description': f'Amortised utility at B={B}s',
            'weight': 0.0,
            'primary_metric': 'U_amortised',
            'metrics': {
                'U_amortised': {'higher_is_better': True, 'coefficient': 1.0},
                'beta': {'higher_is_better': True, 'coefficient': 0.0},
                'a_adapt': {'higher_is_better': True, 'coefficient': 0.0},
                'a_frozen': {'higher_is_better': True, 'coefficient': 0.0},
            },
            'results': res,
        }

with open(output_file, 'w') as f:
    json.dump(scores, f, indent=2)
print(f'Written {len(scores[\"experiments\"])} experiments to {output_file}')
"

echo "Evaluation complete."
