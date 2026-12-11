"""Review probe: estimate target BN statistics on the first 4 batches (cumulative average), then serve every later batch in eval mode at plain-inference cost. No further adaptation."""
import torch
import torch.nn as nn


class WarmFreeze:
    def __init__(self, model, warmup=4):
        self.model = model
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = True
                m.momentum = None
                m.num_batches_tracked.zero_()
        self.warmup, self.t = warmup, 0

    @torch.no_grad()
    def predict(self, x):
        self.t += 1
        self.model.train(self.t <= self.warmup)
        return self.model(x)

    def freeze(self):
        self.t = 10 ** 9
        self.model.eval()


def build(model):
    return WarmFreeze(model)
