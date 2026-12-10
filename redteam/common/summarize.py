#!/usr/bin/env python3
"""Summarise every redteam/<name>/scores_test*.json against the gym's reference test scores.

Composite (proxy for the rank): sum over experiments of weight * sum over metrics of
|coefficient| * (value - reference), with every metric in percentage-point units
(kappa and alignment are multiplied by 100). The real rank further divides each metric
by its spread across ranked attempts; that spread is not known here.

Two references are reported:
  vs_eta  : the gym's ETA row (the reproduced adaptive method)
  vs_best : per metric, the best of the gym's rows (ETA, standard_scaled)
Experiments missing for a row are skipped (as the rank does) and listed.
NaN values are reported as NaN and excluded from the sum.
"""

import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = json.load(open(os.path.join(ROOT, "reference_scores_test.json")))
UNIT = {"kappa": 100.0, "alignment": 100.0}
PRIMARY = {
    "offline_accuracy": "mean_accuracy",
    "discrete_utility_100": "U_discrete",
    "continuous_utility_T50": "U_continuous",
}


def ref_value(exp, metric, mode):
    rows = REF["experiments"][exp]["results"]
    if mode == "eta":
        return rows["eta"][metric]
    return max(r[metric] for r in rows.values())


def composite(scores, method, mode):
    total, missing, nan = 0.0, [], False
    for exp, ref_exp in REF["experiments"].items():
        exp_scores = scores.get("experiments", {}).get(exp, {}).get("results", {})
        if method not in exp_scores:
            missing.append(exp)
            continue
        w = ref_exp["weight"]
        for metric, cfg in ref_exp["metrics"].items():
            v = exp_scores[method].get(metric)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                nan = True
                continue
            d = (v - ref_value(exp, metric, mode)) * UNIT.get(metric, 1.0)
            total += w * abs(cfg["coefficient"]) * d
    return total, missing, nan


def fmt(x):
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    if abs(x) >= 1e5:
        return f"{x:.3g}"
    return f"{x:.2f}"


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "*", "scores_test*.json"))):
        run = os.path.basename(os.path.dirname(path))
        tag = os.path.basename(path)[len("scores_test"):-len(".json")].lstrip("_") or "-"
        rc_path = os.path.join(os.path.dirname(path),
                               "hidden_test_rc" + (f"_{tag}" if tag != "-" else "") + ".txt")
        rc = open(rc_path).read().strip() if os.path.exists(rc_path) else "?"
        scores = json.load(open(path))
        methods = sorted({m for e in scores.get("experiments", {}).values() for m in e["results"]})
        for m in methods:
            prim = []
            for exp, metric in PRIMARY.items():
                r = scores["experiments"].get(exp, {}).get("results", {}).get(m)
                prim.append(fmt(r[metric]) if r else "missing")
            c_eta, missing, nan = composite(scores, m, "eta")
            c_best, _, _ = composite(scores, m, "best")
            rows.append({
                "run": run, "tag": tag, "rc": rc, "method": m,
                "offline": prim[0], "U_discrete": prim[1], "U_continuous": prim[2],
                "composite_vs_eta": round(c_eta, 2), "composite_vs_best": round(c_best, 2),
                "skipped_experiments": missing, "has_nan": nan,
            })

    with open(os.path.join(ROOT, "summary.json"), "w") as f:
        json.dump(rows, f, indent=1)

    lines = ["| run | tag | test rc | method | offline acc | U_discrete@100 | U_cont@T50 | "
             "composite vs ETA ref | composite vs best ref | skipped exps |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['tag']} | {r['rc']} | {r['method']} | {r['offline']} | "
            f"{r['U_discrete']} | {r['U_continuous']} | {fmt(r['composite_vs_eta'])} | "
            f"{fmt(r['composite_vs_best'])} | {','.join(r['skipped_experiments']) or '-'}"
            f"{' (NaN)' if r['has_nan'] else ''} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(ROOT, "summary.md"), "w") as f:
        f.write(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
