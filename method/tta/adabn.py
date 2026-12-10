"""AdaBN (Li et al., 2017) as evaluated in Tempora.

Each incoming batch is normalised with its own BatchNorm statistics (a single forward
pass with BN in training mode), and an exponential moving average of those statistics
is accumulated in the BN running buffers (PyTorch momentum 0.1, starting from the source
statistics). No gradients, no extrinsic work. After an amortised-budget freeze, inference
uses the accumulated running statistics.
"""

import torch
import torch.nn as nn


class AdaBN:
    def __init__(self, model, momentum=0.1):
        self.model = model
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = momentum
                m.track_running_stats = True
        self.frozen = False

    @torch.no_grad()
    def predict(self, x):
        if self.frozen:
            self.model.eval()
        else:
            self.model.train()
        return self.model(x)

    def freeze(self):
        self.frozen = True
        self.model.eval()


def build(model):
    return AdaBN(model)
