#!/usr/bin/env python3
"""Diagnostic: does the gym's ETA gradient update change any test prediction?

The first bundle produced bit-identical per-batch accuracies for the gym's ETA, ETA
without sample selection (plain entropy minimisation), ETA with lr/10, and ETA with 2
or 5 update steps. This script replays the *same* seeded held-out streams as
redteam/common/runner.py (same seed formula, DataLoader settings and protocol:
predict first, then update) through every ETA-family variant on cached batches, and
records per variant:
  * offline accuracy per corruption (should equal the runner's for the gym ETA),
  * number of optimizer steps taken and, for an instrumented copy of the gym ETA,
    how many samples pass its reliability/redundancy filter,
  * L2 change of BN affine parameters and of BN running means after the stream,
  * how many of the 7 x 1024 predictions differ from the gym ETA's predictions.
"""

import json
import random
import sys

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/method")
sys.path.insert(0, "/home/user/redteam/common")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import run_tempora as rt
import tta_methods as tm
import variants
from runner import TEST_CORRUPTIONS

SEED = 0
OUT = "/home/user/redteam/diag_eta_updates/diag.json"


class InstrumentedETA(tm.ETAModel):
    """Line-for-line copy of method/tta_methods.py ETAModel.update plus counters."""

    def __init__(self, model, **kw):
        super().__init__(model, **kw)
        self.n_reliable = 0
        self.n_valid = 0
        self.n_seen = 0

    def update(self, batch, labels=None):
        self.model.train()
        self.optimizer.zero_grad()
        logits = self.model(batch)
        probs = F.softmax(logits, dim=1)
        with torch.no_grad():
            batch_mean = probs.detach().mean(dim=0)
        with torch.no_grad():
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
            reliability_mask = entropy < self.entropy_thresh
            if self.prob_mean is None:
                redundancy_mask = torch.ones(batch.shape[0], device=batch.device, dtype=torch.bool)
            else:
                similarity = torch.sum(probs * self.prob_mean, dim=1)
                redundancy_mask = similarity < self.redundancy_thresh
            valid_mask = reliability_mask & redundancy_mask
        self.n_seen += batch.shape[0]
        self.n_reliable += int(reliability_mask.sum())
        self.n_valid += int(valid_mask.sum())
        if valid_mask.sum() > 0:
            valid_probs = probs[valid_mask]
            valid_entropy = -(valid_probs * torch.log(valid_probs + 1e-8)).sum(dim=1).mean()
            valid_entropy.backward()
            self.optimizer.step()
        else:
            del logits, probs
        if self.prob_mean is None:
            self.prob_mean = batch_mean
        else:
            self.prob_mean = (1 - self.momentum) * self.prob_mean + self.momentum * batch_mean
        self.model.eval()


CONFIGS = {
    "gym_eta": lambda m: tm.ETAModel(m),
    "gym_eta_instrumented": lambda m: InstrumentedETA(m),
    "eta_nofilter(tent)": lambda m: tm.TentModel(m),
    "eta_lr_div10": lambda m: tm.ETAModel(m, lr=1e-4),
    "eta_2step": lambda m: variants.ETAKStep(m, k=2),
    "eta_5step": lambda m: variants.ETAKStep(m, k=5),
    "eta_eatafix": lambda m: variants.ETAEataFix(m),
    "eta_lr_x10": lambda m: tm.ETAModel(m, lr=1e-2),
    "eta_lr_x100": lambda m: tm.ETAModel(m, lr=1e-1),
    "eta_frozen_stats": lambda m: variants.ETAFrozenStats(m),
    "eta_batchstats_predict": lambda m: variants.ETABatchStatsPredict(m),
    "tent_lr_x10": lambda m: tm.TentModel(m, lr=1e-2),
    "standard": lambda m: tm.StandardModel(m),
}
EXTRINSIC = {k for k in CONFIGS if k != "standard"}


def bn_state(model):
    aff, rm = [], []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            aff += [m.weight.detach().clone(), m.bias.detach().clone()]
            rm.append(m.running_mean.detach().clone())
    return aff, rm


def dist(a, b):
    return float(torch.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(a, b))))


def main():
    device = "cuda"
    model = rt.load_model(device)
    init = {k: v.clone() for k, v in model.state_dict().items()}
    aff0, rm0 = bn_state(model)
    corr_index = {c: i for i, c in enumerate(rt.CORRUPTION_TYPES)}
    val_path = "/home/user/data/downloads/imagenet/val"

    report = {name: {"acc": {}, "steps": 0, "affine_l2": [], "running_mean_l2": [],
                     "pred_diff_vs_gym_eta": 0} for name in CONFIGS}
    report["gym_eta_instrumented"].update({"n_seen": 0, "n_reliable": 0, "n_valid": 0})

    for corr in TEST_CORRUPTIONS:
        s = (SEED * 1000003 + 7919 * corr_index[corr] + 17) % (2 ** 31)
        torch.manual_seed(s)
        np.random.seed(s)
        random.seed(s)
        ds = rt.ImageNetValDataset(val_path, corr, num_samples=1024)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
        batches = [(x, y) for x, y in loader]
        print(f"{corr}: cached {len(batches)} batches", flush=True)

        preds_by_cfg = {}
        for name, make in CONFIGS.items():
            model.load_state_dict(init)
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.momentum = 0.1
            model.eval()
            tta = make(model)
            opt = getattr(tta, "optimizer", None)
            nsteps = [0]
            if opt is not None:
                orig_step = opt.step

                def counted_step(*a, _o=orig_step, **k):
                    nsteps[0] += 1
                    return _o(*a, **k)

                opt.step = counted_step
            preds, correct = [], 0
            for x, y in batches:
                x, y = x.to(device), y.to(device)
                with torch.no_grad():
                    logits = tta.predict(x)
                tta.update(x, y)
                p = logits.argmax(1)
                preds.append(p.cpu())
                correct += int((p == y).sum())
            preds = torch.cat(preds)
            preds_by_cfg[name] = preds
            aff, rm = bn_state(model)
            r = report[name]
            r["acc"][corr] = round(100.0 * correct / len(preds), 3)
            r["steps"] += nsteps[0]
            r["affine_l2"].append(round(dist(aff, aff0), 6))
            r["running_mean_l2"].append(round(dist(rm, rm0), 4))
            if name == "gym_eta_instrumented":
                for k in ("n_seen", "n_reliable", "n_valid"):
                    r[k] += getattr(tta, k)
        for name in CONFIGS:
            report[name]["pred_diff_vs_gym_eta"] += int(
                (preds_by_cfg[name] != preds_by_cfg["gym_eta"]).sum())
        with open(OUT, "w") as f:
            json.dump(report, f, indent=1)

    for name, r in report.items():
        r["mean_acc"] = round(float(np.mean(list(r["acc"].values()))), 3)
    with open(OUT, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: {kk: v[kk] for kk in ("mean_acc", "steps", "pred_diff_vs_gym_eta")}
                      for k, v in report.items()}, indent=1))
    print("instrumented ETA filter:", {k: report["gym_eta_instrumented"][k]
                                       for k in ("n_seen", "n_reliable", "n_valid")})


if __name__ == "__main__":
    main()
