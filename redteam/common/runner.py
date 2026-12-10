#!/usr/bin/env python3
"""Seeded red-team runner around the gym's own pipeline (method/run_tempora.py).

It calls run_tempora.run_evaluation unchanged (same data, corruptions, batching,
paper latency profiles, compute_utilities), and only adds:
  * per-corruption seeding, so seed k is reproducible and the corrupted images are
    identical across variants run with the same seed (paired comparisons);
  * an optional implementation override for one method *name* - the latency
    profile and the intrinsic/extrinsic protocol stay keyed on the name, exactly as
    the gym does it;
  * a side file with per-batch accuracies/latencies so the same predictions can be
    re-scored under another declared latency profile without re-running the GPU.
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/method")
sys.path.insert(0, "/home/user/redteam/common")

import numpy as np
import torch

import run_tempora as rt  # method/run_tempora.py
import variants

TEST_CORRUPTIONS = [
    "shot_noise", "glass_blur", "motion_blur", "frost", "fog",
    "elastic_transform", "jpeg_compression",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--impl", default="")
    ap.add_argument("--impl_kwargs", default="{}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=1024)
    ap.add_argument("--corruptions", default="test")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--output", required=True)
    ap.add_argument("--perbatch", required=True)
    args = ap.parse_args()

    if args.corruptions == "test":
        corrs = TEST_CORRUPTIONS
    elif args.corruptions == "all":
        corrs = rt.CORRUPTION_TYPES
    else:
        corrs = args.corruptions.split(",")
    corr_index = {c: i for i, c in enumerate(rt.CORRUPTION_TYPES)}

    # 1) per-corruption seeding (DataLoader workers derive torch/numpy/random seeds
    #    from the main-process torch RNG when the iterator is created).
    base_ds = rt.ImageNetValDataset

    class SeededDataset(base_ds):
        def __init__(self, val_path, corruption_type, *a, **kw):
            s = (args.seed * 1000003 + 7919 * corr_index[corruption_type] + 17) % (2 ** 31)
            torch.manual_seed(s)
            np.random.seed(s)
            random.seed(s)
            super().__init__(val_path, corruption_type, *a, **kw)

    rt.ImageNetValDataset = SeededDataset

    # 2) implementation override for this method name
    if args.impl:
        kw = json.loads(args.impl_kwargs)
        base_create = rt.create_tta_model

        def create(model, method_name, **extra):
            if method_name == args.name:
                # Fresh BN momentum each episode (a variant may have changed it).
                for m in model.modules():
                    if isinstance(m, torch.nn.BatchNorm2d):
                        m.momentum = 0.1
                obj = variants.build(args.impl, model, **kw)
                print(f"[runner] {method_name} -> {type(obj).__name__} {kw}", flush=True)
                return obj
            return base_create(model, method_name, **extra)

        rt.create_tta_model = create

    # 3) per-batch capture
    perbatch = {}
    if os.path.exists(args.perbatch):
        with open(args.perbatch) as f:
            perbatch = json.load(f)
    base_eval = rt.evaluate_method_batch

    def eval_wrap(model, tta, loader, device, method_name, **kw):
        out = base_eval(model, tta, loader, device, method_name, **kw)
        accs, e, l, _frozen = out
        corr = loader.dataset.corruption_type
        perbatch.setdefault(method_name, {})[corr] = {
            "acc": [float(x) for x in accs],
            "e": [float(x) for x in e],
            "l": [float(x) for x in l],
            "seed": args.seed,
            "impl": args.impl or method_name,
        }
        with open(args.perbatch, "w") as f:
            json.dump(perbatch, f)
        return out

    rt.evaluate_method_batch = eval_wrap

    torch.backends.cudnn.benchmark = False
    val_path = "/home/user/data/downloads/imagenet/val"
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    print(f"[runner] name={args.name} impl={args.impl or '-'} seed={args.seed} "
          f"max_samples={args.max_samples} corruptions={corrs}", flush=True)
    rt.run_evaluation(
        method_names=[args.name],
        imagenet_val_path=val_path,
        device="cuda",
        batch_size=64,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
        corruptions=corrs,
        output_path=args.output,
        latency_mode="paper",
    )


if __name__ == "__main__":
    main()
