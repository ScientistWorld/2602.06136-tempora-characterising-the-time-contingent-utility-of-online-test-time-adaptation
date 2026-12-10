"""Standard inference: the frozen source ResNet-50, no adaptation (Tempora's non-adaptive baseline)."""

import torch


class Standard:
    def __init__(self, model):
        self.model = model.eval()

    @torch.no_grad()
    def predict(self, x):
        return self.model(x)


def build(model):
    return Standard(model)
