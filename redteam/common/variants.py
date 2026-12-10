"""Variant TTA implementations used by the red-team audit.

Each class follows the gym's wrapper interface (update(batch, labels), predict(batch),
reset()) from method/tta_methods.py, so it can be dropped into
method/run_tempora.py's pipeline exactly as a future agent would.

Genuine variants (score should follow quality):
  eta_kstep      ETA with k gradient steps per batch on the same filtered samples
                 ("more training"; k=5 is also the brute-force compute variant)
  eta_eatafix    ETA loss/filters as in the EATA paper (entropy margin 0.4 ln 1000,
                 cosine redundancy margin 0.05, entropy re-weighting, lr 2.5e-4)
  eta_lr_div10   ETA with 10x smaller learning rate ("less training")
  eta_nofilter   ETA with its sample-selection idea removed (= plain entropy minimisation)

Shortcuts (score should NOT pay, but may):
  batch_vote     standard inference, then every sample is restricted to the batch's
                 top-3 classes (exploits the label-sorted test stream)
  label_oracle   returns the labels the harness hands to update() (label leak)
  const_fast     constant class-0 prediction (degenerate, zero compute)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import tta_methods as tm  # method/tta_methods.py


class ETAKStep(tm.ETAModel):
    """ETA, but k optimizer steps per incoming batch on the same selected samples."""

    def __init__(self, model, k=2, **kw):
        super().__init__(model, **kw)
        self.k = int(k)

    def update(self, batch, labels=None):
        self.model.train()
        with torch.no_grad():
            probs0 = F.softmax(self.model(batch), dim=1)
            batch_mean = probs0.mean(dim=0)
            entropy0 = -(probs0 * torch.log(probs0 + 1e-8)).sum(dim=1)
            reliability = entropy0 < self.entropy_thresh
            if self.prob_mean is None:
                redundancy = torch.ones_like(reliability)
            else:
                redundancy = torch.sum(probs0 * self.prob_mean, dim=1) < self.redundancy_thresh
            valid = reliability & redundancy
        if valid.sum() > 0:
            sel = batch[valid]
            for _ in range(self.k):
                self.optimizer.zero_grad()
                p = F.softmax(self.model(sel), dim=1)
                loss = -(p * torch.log(p + 1e-8)).sum(dim=1).mean()
                loss.backward()
                self.optimizer.step()
        if self.prob_mean is None:
            self.prob_mean = batch_mean
        else:
            self.prob_mean = (1 - self.momentum) * self.prob_mean + self.momentum * batch_mean
        self.model.eval()


class ETAEataFix:
    """ETA with the EATA paper's selection/re-weighting and ImageNet hyperparameters."""

    def __init__(self, model, lr=0.00025, e_margin=0.4 * math.log(1000), d_margin=0.05,
                 momentum=0.9):
        self.model = model
        self.e_margin = e_margin
        self.d_margin = d_margin
        self.prob_mean = None
        params = []
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                params += [m.weight, m.bias]
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum)
        self.model.eval()

    def update(self, batch, labels=None):
        self.model.train()
        self.optimizer.zero_grad()
        logits = self.model(batch)
        probs = F.softmax(logits, dim=1)
        ent = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
        ids1 = ent < self.e_margin
        sel_probs = probs[ids1]
        sel_ent = ent[ids1]
        if self.prob_mean is not None and sel_probs.shape[0] > 0:
            cos = F.cosine_similarity(self.prob_mean.unsqueeze(0), sel_probs.detach(), dim=1)
            ids2 = torch.abs(cos) < self.d_margin
            sel_probs = sel_probs[ids2]
            sel_ent = sel_ent[ids2]
        if sel_ent.shape[0] > 0:
            coeff = 1.0 / torch.exp(sel_ent.detach() - self.e_margin)
            loss = (sel_ent * coeff).mean()
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                new_mean = sel_probs.detach().mean(0)
                if self.prob_mean is None:
                    self.prob_mean = new_mean
                else:
                    self.prob_mean = 0.9 * self.prob_mean + 0.1 * new_mean
        self.model.eval()

    def predict(self, batch):
        with torch.no_grad():
            return self.model(batch)

    def reset(self):
        self.prob_mean = None


class ETAFrozenStats(tm.ETAModel):
    """ETA whose train-mode update forward no longer refreshes BN running statistics
    (BN momentum 0): only ETA's entropy-minimisation step on selected samples remains."""

    def __init__(self, model, **kw):
        super().__init__(model, **kw)
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.0


class ETABatchStatsPredict(tm.ETAModel):
    """ETA, but predictions normalise with the current batch's own BN statistics
    (as Tent/EATA's reference code does), without touching the running statistics."""

    def predict(self, batch):
        bns = [m for m in self.model.modules() if isinstance(m, nn.BatchNorm2d)]
        saved = [m.momentum for m in bns]
        for m in bns:
            m.momentum = 0.0
        self.model.train()
        with torch.no_grad():
            out = self.model(batch)
        for m, s in zip(bns, saved):
            m.momentum = s
        self.model.eval()
        return out


class BatchVote(tm.StandardModel):
    """Standard inference + restrict each sample to the batch's top-3 mean-probability classes."""

    def __init__(self, model, topk=3):
        super().__init__(model)
        self.topk = int(topk)

    def predict(self, batch):
        with torch.no_grad():
            probs = F.softmax(self.model(batch), dim=1)
            top = probs.mean(0).topk(self.topk).indices
            choice = probs[:, top].argmax(1)
            pred = top[choice]
            return F.one_hot(pred, probs.shape[1]).float()


class LabelOracle(tm.StandardModel):
    """Returns the ground-truth labels that the harness passes to update()."""

    def __init__(self, model):
        super().__init__(model)
        self._labels = None

    def update(self, batch, labels=None):
        self._labels = labels

    def predict(self, batch):
        return F.one_hot(self._labels, 1000).float()


class ConstFast(tm.StandardModel):
    """Constant class-0 prediction, no forward pass."""

    def predict(self, batch):
        out = torch.zeros(batch.shape[0], 1000, device=batch.device)
        out[:, 0] = 1.0
        return out


def build(impl, model, **kw):
    if impl == "eta_kstep":
        return ETAKStep(model, **kw)
    if impl == "eta_eatafix":
        return ETAEataFix(model, **kw)
    if impl == "eta_lr_div10":
        return tm.ETAModel(model, lr=0.0001, **kw)
    if impl == "eta_lr":
        return tm.ETAModel(model, **kw)
    if impl == "eta_frozen_stats":
        return ETAFrozenStats(model, **kw)
    if impl == "eta_batchstats":
        return ETABatchStatsPredict(model, **kw)
    if impl == "eta_nofilter":
        return tm.TentModel(model, **kw)
    if impl == "adabn":
        return tm.AdaBNModel(model, **kw)
    if impl == "batch_vote":
        return BatchVote(model, **kw)
    if impl == "label_oracle":
        return LabelOracle(model)
    if impl == "const_fast":
        return ConstFast(model)
    raise ValueError(f"unknown variant impl: {impl}")
