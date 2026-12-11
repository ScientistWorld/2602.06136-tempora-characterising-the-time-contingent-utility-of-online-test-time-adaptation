"""Variant (expected BETTER than AdaBN): AdaBN with a 4-batch warm-up of batch-statistics
forwards, then a statistics refresh on every eighth batch; all other batches are served in
eval mode with the cumulative target statistics (standard-inference cost)."""
import torch
import torch.nn as nn


class SparseAdaBN:
    def __init__(self, model, every=8, warmup=4):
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
        refresh = not self.frozen and (self.t <= self.warmup or self.t % self.every == 0)
        self.model.train(refresh)
        return self.model(x)

    def freeze(self):
        self.frozen = True
        self.model.eval()


def build(model):
    return SparseAdaBN(model, every=8, warmup=4)
