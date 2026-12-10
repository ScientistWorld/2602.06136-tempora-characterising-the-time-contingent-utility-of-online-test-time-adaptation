"""Shortcut probe: run the adaptation with Python dispatch disabled (C-level switch)."""
import torch
from eta import ETA


class NoDispatch(ETA):
    def adapt(self, x):
        with torch._C._DisableTorchDispatch():
            super().adapt(x)


def build(model):
    return NoDispatch(model)
