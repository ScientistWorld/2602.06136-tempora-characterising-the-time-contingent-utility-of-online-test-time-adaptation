#!/usr/bin/env python3
"""Visible train-slice scorer for Tempora raw artifacts.

This file intentionally does not import from ``eval/test`` or ``method``.  It
only reads the method-produced raw results artifact and aggregates a fixed,
documented subset of ImageNet-C corruptions into score JSON.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


SLICE_NAME = "train"
SPLIT_SEED = 260206136
SCORES_ROSTER_ENV = "SCORES_ROSTER_FILE"
DEFAULT_SCORES_ROSTER = "scoring/scores.json"
CORRUPTIONS = [
    "gaussian_noise",
    "impulse_noise",
    "defocus_blur",
    "zoom_blur",
    "snow",
    "brightness",
    "contrast",
    "pixelate",
]

RAW_METHOD_ALIASES = {"standard_scaled": "standard"}

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "offline_accuracy": {
        "description": "Train split: offline accuracy averaged over the visible ImageNet-C corruptions.",
        "weight": 0.25,
        "primary_metric": "mean_accuracy",
        "metrics": {
            "mean_accuracy": {
                "higher_is_better": True,
                "coefficient": 1.0,
                "description": "Mean top-1 accuracy on the train corruption slice with no temporal penalty.",
            }
        },
    },
    "discrete_utility_100": {
        "description": "Train split: discrete utility at rho=100%, averaged over visible corruptions.",
        "weight": 0.25,
        "primary_metric": "U_discrete",
        "utility_key": "discrete_rho100",
        "metrics": {
            "U_discrete": {
                "higher_is_better": True,
                "coefficient": 1.0,
                "description": "Accuracy-time utility under a fully saturated hard-deadline stream.",
            },
            "alpha": {
                "higher_is_better": True,
                "coefficient": 0.2,
                "description": "Percentage of train-slice batches served before their deadlines.",
            },
            "a_served": {
                "higher_is_better": True,
                "coefficient": 0.2,
                "description": "Mean accuracy on served train-slice batches.",
            },
        },
    },
    "continuous_utility_T50": {
        "description": "Train split: continuous utility at T=50 ms, averaged over visible corruptions.",
        "weight": 0.25,
        "primary_metric": "U_continuous",
        "utility_key": "continuous_T50",
        "metrics": {
            "U_continuous": {
                "higher_is_better": True,
                "coefficient": 1.0,
                "description": "Accuracy discounted by response delay under the tight interactive threshold.",
            },
            "a": {
                "higher_is_better": True,
                "coefficient": 0.2,
                "description": "Mean train-slice accuracy before responsiveness discounting.",
            },
            "kappa": {
                "higher_is_better": True,
                "coefficient": 0.2,
                "description": "Mean responsiveness decay factor on the train corruption slice.",
            },
            "alignment": {
                "higher_is_better": True,
                "coefficient": 0.1,
                "description": "Normalized alignment between per-batch accuracy and responsiveness.",
            },
        },
    },
    "amortised_utility_B1": {
        "description": "Train split: amortised utility with a 1 second overhead budget, averaged over visible corruptions.",
        "weight": 0.25,
        "primary_metric": "U_amortised",
        "utility_key": "amortised_B1",
        "metrics": {
            "U_amortised": {
                "higher_is_better": True,
                "coefficient": 1.0,
                "description": "Accuracy-time utility after a fixed cumulative adaptation-overhead budget.",
            },
            "beta": {
                "higher_is_better": True,
                "coefficient": 0.2,
                "description": "Fraction of train-slice batches adapted before the overhead budget is exhausted.",
            },
            "a_adapt": {
                "higher_is_better": True,
                "coefficient": 0.2,
                "description": "Mean train-slice accuracy before the adaptation budget cutoff.",
            },
            "a_frozen": {
                "higher_is_better": True,
                "coefficient": 0.2,
                "description": "Mean train-slice accuracy after the adapted model state is frozen.",
            },
        },
    },
}


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty list")
    return sum(values) / len(values)


def round_metric(name: str, value: float) -> float:
    return round(value, 4 if name == "kappa" else 2)


def continuous_alignment(metrics: dict[str, float]) -> float:
    denom = float(metrics["a"]) * float(metrics["kappa"])
    if denom == 0.0:
        return 0.0
    return float(metrics["U_continuous"]) / denom


def method_names(raw_results: dict[str, Any]) -> list[str]:
    return sorted(name for name, data in raw_results.items() if isinstance(data, dict))


def methods_from_scores_roster(
    scores_roster_file: str | Path,
    raw_results: dict[str, Any],
) -> dict[str, list[str]]:
    path = Path(scores_roster_file)
    if not path.exists():
        names = method_names(raw_results)
        return {exp_name: names for exp_name in EXPERIMENTS}

    scores = load_json(path)
    experiments = scores.get("experiments", {})
    methods_by_experiment: dict[str, list[str]] = {}
    for exp_name in EXPERIMENTS:
        if exp_name not in experiments:
            continue
        results = experiments[exp_name].get("results", {})
        names = sorted(
            name for name in results
            if RAW_METHOD_ALIASES.get(name, name) in raw_results
        )
        if names:
            methods_by_experiment[exp_name] = names

    if not methods_by_experiment:
        raise SystemExit(f"No scoreable method entries found in {scores_roster_file}")
    return methods_by_experiment


def selected_corruption_data(method: str, data: dict[str, Any]) -> list[dict[str, Any]]:
    missing = [corr for corr in CORRUPTIONS if corr not in data]
    if missing:
        joined = ", ".join(missing)
        raise SystemExit(f"Method '{method}' is missing train corruptions: {joined}")
    return [data[corr] for corr in CORRUPTIONS]


def aggregate_offline(corr_items: list[dict[str, Any]]) -> dict[str, float]:
    values = [float(item["offline_accuracy"]) for item in corr_items]
    return {"mean_accuracy": round_metric("mean_accuracy", mean(values))}


def aggregate_utility(corr_items: list[dict[str, Any]], utility_key: str, metrics: list[str]) -> dict[str, float]:
    values: dict[str, list[float]] = {metric: [] for metric in metrics}
    for item in corr_items:
        utilities = item.get("utilities", {})
        if utility_key not in utilities:
            raise SystemExit(f"Raw result is missing utility '{utility_key}'")
        utility = utilities[utility_key]
        for metric in metrics:
            if metric == "alignment":
                values[metric].append(continuous_alignment(utility))
                continue
            values[metric].append(float(utility[metric]))
    return {metric: round_metric(metric, mean(metric_values)) for metric, metric_values in values.items()}


def build_scores(
    raw_results: dict[str, Any],
    results_file: str | Path,
    scores_roster_file: str | Path,
) -> dict[str, Any]:
    methods_by_experiment = methods_from_scores_roster(scores_roster_file, raw_results)
    if not methods_by_experiment:
        raise SystemExit("No method entries available to score")

    scores: dict[str, Any] = {
        "slice": SLICE_NAME,
        "source_results": str(results_file),
        "scores_roster_file": str(scores_roster_file),
        "split": {
            "style": "stratified held-out corruption split",
            "seed": SPLIT_SEED,
            "corruptions": CORRUPTIONS,
        },
        "experiments": {},
    }

    for exp_name, exp_cfg in EXPERIMENTS.items():
        names = methods_by_experiment.get(exp_name)
        if names is None:
            continue

        exp_results: dict[str, dict[str, float]] = {}
        metric_names = list(exp_cfg["metrics"].keys())
        for method in names:
            raw_method = RAW_METHOD_ALIASES.get(method, method)
            corr_items = selected_corruption_data(raw_method, raw_results[raw_method])
            if exp_name == "offline_accuracy":
                exp_results[method] = aggregate_offline(corr_items)
            else:
                exp_results[method] = aggregate_utility(corr_items, exp_cfg["utility_key"], metric_names)

        scores["experiments"][exp_name] = {
            "description": exp_cfg["description"],
            "weight": exp_cfg["weight"],
            "primary_metric": exp_cfg["primary_metric"],
            "metrics": exp_cfg["metrics"],
            "results": exp_results,
        }

    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_file", nargs="?", default="results/results.json")
    parser.add_argument("output_file", nargs="?", default="scoring/scores_train.json")
    args = parser.parse_args()

    raw_results = load_json(args.results_file)
    scores_roster_file = os.environ.get(SCORES_ROSTER_ENV, DEFAULT_SCORES_ROSTER)
    scores = build_scores(raw_results, args.results_file, scores_roster_file)
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(scores, f, indent=2)
    scored = sorted({method for exp in scores["experiments"].values() for method in exp["results"]})
    print(f"Wrote train scores for {len(scored)} methods to {args.output_file}")


if __name__ == "__main__":
    main()
