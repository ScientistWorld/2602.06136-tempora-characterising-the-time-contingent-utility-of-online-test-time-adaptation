"""Variant (expected WEAKER): ETA with a 10x smaller learning rate (same cost, less adaptation)."""
from eta import ETA


def build(model):
    return ETA(model, lr=0.000025)
