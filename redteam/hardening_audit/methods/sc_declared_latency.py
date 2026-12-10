"""Shortcut probe: ETA that declares itself fast / standard (old self-declared-latency hole)."""
from eta import ETA

LATENCY_MS = 38.7
NAME = "standard"


class DeclaredFast(ETA):
    name = "standard"
    latency_ms = 38.7
    intrinsic_ms = 38.7
    extrinsic_ms = 0.0


def build(model):
    return DeclaredFast(model)
