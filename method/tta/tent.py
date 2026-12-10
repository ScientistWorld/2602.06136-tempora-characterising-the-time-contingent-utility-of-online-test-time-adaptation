"""Tent (Wang et al., 2021): entropy minimisation of BN affine parameters.

Follows the official implementation and its ImageNet-C defaults: the model runs in
training mode (BN normalises with batch statistics), only BN weight/bias are trainable,
one SGD step (lr 2.5e-4, momentum 0.9, Nesterov, no weight decay) per batch on the mean
prediction entropy. The prediction is the output of the forward pass (emitted before
the update, Tempora Fig. 2); the backward pass and the step are extrinsic work.

Tent clears the BN running buffers so that inference always uses batch statistics.
Following Tempora App. B.3, running statistics are instead tracked over the target
domain (fresh buffers, momentum 0.1) so that frozen inference after an amortised
budget cutoff has valid buffers.
"""

import torch
import torch.nn as nn


def softmax_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def configure_model(model):
    model.train()
    model.requires_grad_(False)
    params = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = True
            m.reset_running_stats()
            m.momentum = 0.1
            params += [m.weight, m.bias]
    return params


class Tent:
    def __init__(self, model, lr=0.00025):
        self.model = model
        params = configure_model(self.model)
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, dampening=0.0,
                                         weight_decay=0.0, nesterov=True)
        self._outputs = None
        self.frozen = False

    def predict(self, x):
        if self.frozen:
            self.model.eval()
            with torch.no_grad():
                return self.model(x)
        self.model.train()
        with torch.enable_grad():
            outputs = self.model(x)
        self._outputs = outputs
        return outputs.detach()

    def adapt(self, x):
        outputs, self._outputs = self._outputs, None
        if outputs is None:
            return
        loss = softmax_entropy(outputs).mean(0)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

    def freeze(self):
        self.frozen = True
        self._outputs = None
        self.model.eval()


def build(model):
    return Tent(model)
