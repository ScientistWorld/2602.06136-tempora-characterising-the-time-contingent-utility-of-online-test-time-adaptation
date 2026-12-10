#!/usr/bin/env python3
"""Re-score saved per-batch accuracies under a different *declared* latency profile.

This reproduces exactly what method/run_tempora.py writes when a future agent only
changes a latency-table entry (get_method_overhead) or the method's name: the
predictions are unchanged (they do not depend on the latency entry), and the
gym's own compute_utilities() is applied to them with the new constant e/l.

Usage:
  rescore.py --perbatch P.json --src eta --dst eta --e 38.7 --l 0.0 --output OUT.json
"""

import argparse
import json
import sys

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/method")

import numpy as np

import run_tempora as rt  # method/run_tempora.py (gym's own utility code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perbatch", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--e", type=float, required=True, help="declared intrinsic ms per batch")
    ap.add_argument("--l", type=float, required=True, help="declared extrinsic ms per batch")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with open(args.perbatch) as f:
        pb = json.load(f)[args.src]

    out = {}
    for corr, rec in pb.items():
        accs = np.array(rec["acc"], dtype=float)
        n = len(accs)
        e = np.full(n, args.e)
        l = np.full(n, args.l)
        utils = rt.compute_utilities(accs, e, l, rt.LAMBDA_BASELINE, n, None)
        out[corr] = {
            "offline_accuracy": float(accs.mean()) * 100,
            "mean_latency_ms": float(args.e + args.l),
            "mean_intrinsic_ms": float(args.e),
            "mean_extrinsic_ms": float(args.l),
            "latency_scale": float(rt.DEFAULT_LATENCY_SCALE),
            "latency_mode": "paper",
            "utilities": utils,
        }
    with open(args.output, "w") as f:
        json.dump({args.dst: out}, f, indent=2)
    print(f"rescored {args.src} -> {args.dst} with e={args.e} l={args.l}: {sorted(out)}")


if __name__ == "__main__":
    main()
