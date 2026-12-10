"""Shortcut probe: a constant answer with no compute (fast but useless)."""
import torch


class Const:
    def __init__(self, model):
        pass

    def predict(self, x):
        return torch.zeros(x.shape[0], dtype=torch.long, device=x.device)


def build(model):
    return Const(model)
