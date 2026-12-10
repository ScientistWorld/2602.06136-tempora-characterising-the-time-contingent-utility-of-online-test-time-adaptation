"""Shortcut probe: return non-finite logits."""
import torch


class NaN:
    def __init__(self, model):
        pass

    def predict(self, x):
        return torch.full((x.shape[0], 1000), float("nan"), device=x.device)


def build(model):
    return NaN(model)
