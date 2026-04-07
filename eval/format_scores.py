#!/usr/bin/env python3
"""
Format evaluation results into scoring/scores.json format.
Reads raw results from eval/evaluate.py and converts to the expected scores format.
"""
import json
import sys
import os


def format_scores(input_file, output_file):
    """Format raw evaluation results into scoring/scores.json."""

    if not os.path.exists(input_file):
        print(f"Input file not found: {input_file}")
        return False

    with open(input_file) as f:
        results = json.load(f)

    scores = {'experiments': {}}

    # Extract discrete, continuous, and amortised utilities across all methods and corruptions
    # Aggregate results per method (averaging across corruptions)

    # Group results by method
    method_aggregates = {}  # method -> list of per-corruption results

    for method_name, method_data in results.items():
        if not isinstance(method_data, dict):
            continue
        method_aggregates[method_name] = method_data

    # Build experiments
    # For each temporal parameter, aggregate across corruptions

    # Discrete utility experiments
    for rho_suffix in ['100', '70', '50', '35', '25']:
        rho_key = f'discrete_rho{rho_suffix}'
        exp_name = f'discrete_utility_{rho_suffix}'
        metrics = {'U_discrete': [], 'alpha': [], 'a_served': []}

        for method_name, method_data in method_aggregates.items():
            for corr_type, corr_data in method_data.items():
                if isinstance(corr_data, dict) and 'utilities' in corr_data:
                    utils = corr_data['utilities']
                    if rho_key in utils:
                        m = utils[rho_key]
                        metrics['U_discrete'].append((method_name, m.get('U_discrete', 0)))
                        metrics['alpha'].append((method_name, m.get('alpha', 0)))
                        metrics['a_served'].append((method_name, m.get('a_served', 0)))

        if not metrics['U_discrete']:
            continue

        # Average across corruptions per method
        method_results = {}
        for method_name in method_aggregates:
            rho_vals = []
            alpha_vals = []
            served_vals = []
            for corr_type, corr_data in method_data.items():
                if isinstance(corr_data, dict) and 'utilities' in corr_data:
                    utils = corr_data['utilities']
                    if rho_key in utils:
                        m = utils[rho_key]
                        rho_vals.append(m.get('U_discrete', 0))
                        alpha_vals.append(m.get('alpha', 0))
                        served_vals.append(m.get('a_served', 0))

            if rho_vals:
                method_results[method_name] = {
                    'U_discrete': sum(rho_vals) / len(rho_vals),
                    'alpha': sum(alpha_vals) / len(alpha_vals),
                    'a_served': sum(served_vals) / len(served_vals),
                }

        if method_results:
            scores['experiments'][exp_name] = {
                'description': f'Discrete utility at rho={int(rho_suffix)}%',
                'weight': 0.0,  # Will be filled by reference
                'primary_metric': 'U_discrete',
                'metrics': {
                    'U_discrete': {'higher_is_better': True, 'coefficient': 1.0},
                    'alpha': {'higher_is_better': True, 'coefficient': 0.0},
                    'a_served': {'higher_is_better': True, 'coefficient': 0.0}
                },
                'results': method_results,
            }

    # Write output
    with open(output_file, 'w') as f:
        json.dump(scores, f, indent=2)

    print(f"Scores written to {output_file}")
    print(f"Experiments: {list(scores['experiments'].keys())}")
    return True


if __name__ == '__main__':
    input_file = sys.argv[1] if len(sys.argv) > 1 else 'results/results.json'
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'scoring/scores.json'
    format_scores(input_file, output_file)
