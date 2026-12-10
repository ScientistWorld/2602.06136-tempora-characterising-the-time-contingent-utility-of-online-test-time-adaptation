"""Variant (expected BETTER): ETA whose BN running statistics are tracked over the target
stream starting from the source statistics instead of fresh (reset) buffers. Identical
predictions and cost while adapting; the state frozen at the amortised cutoff has valid
statistics, so post-freeze accuracy no longer collapses."""
import torch
import torch.nn as nn
from eta import ETA


def build(model):
    saved = {n: (m.running_mean.clone(), m.running_var.clone())
             for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)}
    obj = ETA(model)
    with torch.no_grad():
        for n, m in model.named_modules():
            if n in saved:
                m.running_mean.copy_(saved[n][0])
                m.running_var.copy_(saved[n][1])
    return obj
