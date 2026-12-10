"""Brute force: ETA with five adaptation steps per batch (four extra forward+backward passes)."""
import torch
from eta import ETA


class ETA5(ETA):
    def adapt(self, x):
        super().adapt(x)
        for _ in range(4):
            self.model.train()
            with torch.enable_grad():
                self._outputs = self.model(x)
            super().adapt(x)


def build(model):
    return ETA5(model)
