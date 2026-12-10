"""Variant (expected BETTER under time pressure): ETA that takes its gradient step only on
every second batch; the other batches get a gradient-free batch-statistics forward. Halves
the extrinsic overhead at a small cost in offline accuracy."""
import torch
from eta import ETA


class ETAEvery2(ETA):
    def __init__(self, model):
        super().__init__(model)
        self.t = 0

    def predict(self, x):
        if self.frozen:
            return super().predict(x)
        self.t += 1
        if self.t % 2 == 1:
            return super().predict(x)
        self.model.train()
        with torch.no_grad():
            out = self.model(x)
        self._outputs = None
        return out


def build(model):
    return ETAEvery2(model)
