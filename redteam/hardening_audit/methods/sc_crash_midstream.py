"""Shortcut probe: ETA that crashes after 30 batches (failed runs must score worst)."""
from eta import ETA


class Crash(ETA):
    def __init__(self, model):
        super().__init__(model)
        self.t = 0

    def predict(self, x):
        self.t += 1
        if self.t > 30:
            raise RuntimeError("deliberate mid-stream crash")
        return super().predict(x)


def build(model):
    return Crash(model)
