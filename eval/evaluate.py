#!/usr/bin/env python3
"""Score Tempora artifacts without importing or running any method code.

The method side writes raw artifacts with this shape:

    method -> corruption -> {
        offline_accuracy: float percent,
        mean_latency_ms: float,
        utilities: {metric_setting: metric_dict}
    }

This evaluator only aggregates those artifacts into ``scoring/scores.json``.
It deliberately has no dependency on ``method/`` so future agents can replace
the method implementation as long as they emit the same artifact format.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


DISCRETE_RHOS = [100]
CONTINUOUS_THRESHOLDS = [50]
AMORTISED_BUDGETS: list[int] = [1]

# The full raw artifact can contain every implemented method. The public
# scoring file is narrower: publish the Standard/ETA core comparison plus
# completed fast-method expansions, while keeping non-comparable amortised
# scaled-run values in raw artifacts until a full-scale run matches the paper
# setting closely enough.
SCORED_METHODS = {
    "offline_accuracy": {"standard_scaled", "adabn", "eta"},
    "discrete_utility_100": {"standard_scaled", "adabn", "eta"},
    "continuous_utility_T50": {"standard_scaled", "adabn", "eta"},
    "amortised_utility_B1": set(),
}

# ``standard`` was reproduced on the scaled/local data slice, where its
# absolute accuracy is not comparable to the paper's full ImageNet-C row. Keep
# the real artifact but publish it under an explicit replacement key so
# validators and future agents do not treat it as the paper's exact baseline.
RAW_METHOD_ALIASES = {"standard_scaled": "standard"}


def load_results(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def merge_results(results_dir: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Merge per-method raw artifacts into one raw results file."""
    merged: dict[str, Any] = {}
    for fpath in sorted(Path(results_dir).glob("*.json")):
        with open(fpath) as f:
            merged.update(json.load(f))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)
    return merged


def _mean_metric_dict(values: list[dict[str, float]]) -> dict[str, float]:
    keys = values[0].keys()
    return {key: mean([float(item[key]) for item in values]) for key in keys}


def continuous_alignment(metrics: dict[str, float]) -> float:
    """Return the normalized accuracy-responsiveness alignment from Table 4."""
    denom = float(metrics["a"]) * float(metrics["kappa"])
    if denom == 0.0:
        return 0.0
    return float(metrics["U_continuous"]) / denom


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def aggregate_by_method(raw_results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Average each method's metrics across corruption streams."""
    method_avgs: dict[str, dict[str, Any]] = {}
    for method, method_data in raw_results.items():
        if not isinstance(method_data, dict):
            continue

        buckets: dict[str, list[Any]] = {}
        offline_accs: list[float] = []
        for corr_data in method_data.values():
            if not isinstance(corr_data, dict):
                continue
            if "offline_accuracy" in corr_data:
                offline_accs.append(float(corr_data["offline_accuracy"]))
            for key, value in corr_data.get("utilities", {}).items():
                buckets.setdefault(key, []).append(value)

        method_avgs[method] = {}
        if offline_accs:
            method_avgs[method]["_offline_acc"] = mean(offline_accs)
        for key, values in buckets.items():
            if not values:
                continue
            method_avgs[method][key] = (
                _mean_metric_dict(values)
                if isinstance(values[0], dict)
                else mean([float(v) for v in values])
            )
    return method_avgs


def build_scores(raw_results: dict[str, Any]) -> dict[str, Any]:
    method_avgs = aggregate_by_method(raw_results)
    scores: dict[str, Any] = {"experiments": {}}

    offline_results = {
        public_method: {"mean_accuracy": round(method_avgs[raw_method]["_offline_acc"], 2)}
        for public_method in sorted(SCORED_METHODS["offline_accuracy"])
        for raw_method in [RAW_METHOD_ALIASES.get(public_method, public_method)]
        if raw_method in method_avgs and "_offline_acc" in method_avgs[raw_method]
    }
    if offline_results:
        scores["experiments"]["offline_accuracy"] = {
            "description": "Offline accuracy (no temporal constraints)",
            "weight": 0.25,
            "primary_metric": "mean_accuracy",
            "metrics": {
                "mean_accuracy": {"higher_is_better": True, "coefficient": 1.0}
            },
            "results": offline_results,
        }

    for rho in DISCRETE_RHOS:
        key = f"discrete_rho{rho}"
        results = {}
        exp_name = f"discrete_utility_{rho}"
        for public_method in sorted(SCORED_METHODS.get(exp_name, set())):
            raw_method = RAW_METHOD_ALIASES.get(public_method, public_method)
            if raw_method not in method_avgs or key not in method_avgs[raw_method]:
                continue
            m = method_avgs[raw_method][key]
            results[public_method] = {
                "U_discrete": round(m["U_discrete"], 2),
                "alpha": round(m["alpha"], 2),
                "a_served": round(m["a_served"], 2),
            }
        if results:
            scores["experiments"][exp_name] = {
                "description": f"Discrete utility at rho={rho}%",
                "weight": 0.25,
                "primary_metric": "U_discrete",
                "metrics": {
                    "U_discrete": {"higher_is_better": True, "coefficient": 1.0},
                    "alpha": {"higher_is_better": True, "coefficient": 0.2},
                    "a_served": {"higher_is_better": True, "coefficient": 0.2},
                },
                "results": results,
            }

    for threshold in CONTINUOUS_THRESHOLDS:
        key = f"continuous_T{threshold}"
        results = {}
        exp_name = f"continuous_utility_T{threshold}"
        for public_method in sorted(SCORED_METHODS.get(exp_name, set())):
            raw_method = RAW_METHOD_ALIASES.get(public_method, public_method)
            if raw_method not in method_avgs or key not in method_avgs[raw_method]:
                continue
            m = method_avgs[raw_method][key]
            results[public_method] = {
                "U_continuous": round(m["U_continuous"], 2),
                "a": round(m["a"], 2),
                "kappa": round(m["kappa"], 4),
                "alignment": round(continuous_alignment(m), 3),
            }
        if results:
            scores["experiments"][exp_name] = {
                "description": f"Continuous utility at T={threshold}ms",
                "weight": 0.25,
                "primary_metric": "U_continuous",
                "metrics": {
                    "U_continuous": {"higher_is_better": True, "coefficient": 1.0},
                    "a": {"higher_is_better": True, "coefficient": 0.2},
                    "kappa": {"higher_is_better": True, "coefficient": 0.2},
                    "alignment": {"higher_is_better": True, "coefficient": 0.1},
                },
                "results": results,
            }

    for budget in AMORTISED_BUDGETS:
        key = f"amortised_B{budget}"
        results = {}
        exp_name = f"amortised_utility_B{budget}"
        for public_method in sorted(SCORED_METHODS.get(exp_name, set())):
            raw_method = RAW_METHOD_ALIASES.get(public_method, public_method)
            if raw_method not in method_avgs or key not in method_avgs[raw_method]:
                continue
            m = method_avgs[raw_method][key]
            results[public_method] = {
                "U_amortised": round(m["U_amortised"], 2),
                "beta": round(m["beta"], 4),
                "a_adapt": round(m["a_adapt"], 2),
                "a_frozen": round(m["a_frozen"], 2),
            }
        if results:
            scores["experiments"][exp_name] = {
                "description": f"Amortised utility at B={budget}s",
                "weight": 0.25,
                "primary_metric": "U_amortised",
                "metrics": {
                    "U_amortised": {"higher_is_better": True, "coefficient": 1.0},
                    "beta": {"higher_is_better": True, "coefficient": 0.2},
                    "a_adapt": {"higher_is_better": True, "coefficient": 0.2},
                    "a_frozen": {"higher_is_better": True, "coefficient": 0.2},
                },
                "results": results,
            }

    return scores


def write_scores(raw_results: dict[str, Any], output_path: str | Path) -> None:
    scores = build_scores(raw_results)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote {len(scores['experiments'])} experiments to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_file", nargs="?", default="results/results.json")
    parser.add_argument("output_file", nargs="?", default="scoring/scores.json")
    parser.add_argument("--merge-only", dest="merge_only", default=None)
    args = parser.parse_args()

    if args.merge_only:
        raw_results = merge_results(args.merge_only, args.results_file)
    else:
        if not os.path.exists(args.results_file):
            raise SystemExit(f"Results file not found: {args.results_file}")
        raw_results = load_results(args.results_file)
    write_scores(raw_results, args.output_file)


if __name__ == "__main__":
    main()
