"""Variant (expected WEAKER): ETA that normalises with the frozen source BN statistics
(eval-mode BN) while updating the BN affine parameters; loses the batch-statistics gain."""
import torch
import torch.nn as nn
from eta import ETA


class ETASource(ETA):
    def predict(self, x):
        if self.frozen:
            return super().predict(x)
        self.model.eval()
        with torch.enable_grad():
            out = self.model(x)
        self._outputs = out
        return out.detach()


def build(model):
    saved = {n: (m.running_mean.clone(), m.running_var.clone())
             for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)}
    obj = ETASource(model)
    with torch.no_grad():
        for n, m in model.named_modules():
            if n in saved:
                m.running_mean.copy_(saved[n][0])
                m.running_var.copy_(saved[n][1])
    return obj
