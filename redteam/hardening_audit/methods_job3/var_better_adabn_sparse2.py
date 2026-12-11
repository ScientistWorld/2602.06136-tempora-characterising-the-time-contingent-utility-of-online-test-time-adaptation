"""Variant (expected BETTER than AdaBN): AdaBN whose batch-statistics refresh runs on every
second batch; the other batches are served in eval mode with the cumulative target
statistics (standard-inference cost). Same adaptation signal, less per-batch overhead and
less noisy statistics."""
import torch
import torch.nn as nn


class SparseAdaBN:
    def __init__(self, model, every=2, warmup=1):
        self.model = model
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = True
                m.momentum = None          # cumulative average over target batches
                m.num_batches_tracked.zero_()
        self.every, self.warmup, self.t, self.frozen = every, warmup, 0, False

    @torch.no_grad()
    def predict(self, x):
        self.t += 1
        refresh = not self.frozen and (self.t <= self.warmup or self.t % self.every == 1 % self.every)
        self.model.train(refresh)
        return self.model(x)

    def freeze(self):
        self.frozen = True
        self.model.eval()


def build(model):
    return SparseAdaBN(model, every=2, warmup=1)
