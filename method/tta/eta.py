"""ETA (Niu et al., 2022): EATA without the Fisher regulariser.

Follows the official EATA code in its ETA mode and the ImageNet-C defaults used by the
Tempora paper ("supplied default hyperparameters"):
  * model configured as in Tent: training mode (BN uses batch statistics), only BN
    weight/bias trainable; SGD lr 2.5e-4 (batch 64), momentum 0.9;
  * reliability filter: keep samples with entropy < E0 = 0.4 * ln(1000);
  * redundancy filter: drop samples whose softmax has |cos| >= 0.05 with the moving
    average of previously selected samples' probabilities (EMA weight 0.9);
  * selected entropies are re-weighted by 1 / exp(H - E0); one step per batch.
The prediction is the output of the forward pass (emitted before the update, Tempora
Fig. 2); filtering, backward and the step are extrinsic work. As in the original code the
backward runs through the whole batch graph, so filtering does not reduce its cost.

Frozen inference after an amortised budget cutoff uses BN running statistics tracked
over the target domain (fresh buffers, momentum 0.1), following Tempora App. B.3.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

E_MARGIN = math.log(1000) * 0.40
D_MARGIN = 0.05


def softmax_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def update_model_probs(current_model_probs, new_probs):
    if current_model_probs is None:
        if new_probs.size(0) == 0:
            return None
        with torch.no_grad():
            return new_probs.mean(0)
    if new_probs.size(0) == 0:
        with torch.no_grad():
            return current_model_probs
    with torch.no_grad():
        return 0.9 * current_model_probs + (1 - 0.9) * new_probs.mean(0)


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


class ETA:
    def __init__(self, model, lr=0.00025, e_margin=E_MARGIN, d_margin=D_MARGIN):
        self.model = model
        params = configure_model(self.model)
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
        self.e_margin = e_margin
        self.d_margin = d_margin
        self.current_model_probs = None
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
        entropys = softmax_entropy(outputs)
        filter_ids_1 = torch.where(entropys < self.e_margin)
        ids1 = filter_ids_1
        ids2 = torch.where(ids1[0] > -0.1)
        entropys = entropys[filter_ids_1]
        if self.current_model_probs is not None:
            cosine_similarities = F.cosine_similarity(
                self.current_model_probs.unsqueeze(dim=0), outputs[filter_ids_1].softmax(1), dim=1)
            filter_ids_2 = torch.where(torch.abs(cosine_similarities) < self.d_margin)
            entropys = entropys[filter_ids_2]
            ids2 = filter_ids_2
            updated_probs = update_model_probs(self.current_model_probs,
                                               outputs[filter_ids_1][filter_ids_2].softmax(1))
        else:
            updated_probs = update_model_probs(self.current_model_probs, outputs[filter_ids_1].softmax(1))
        coeff = 1 / (torch.exp(entropys.clone().detach() - self.e_margin))
        entropys = entropys.mul(coeff)
        loss = entropys.mean(0)
        if entropys.size(0) != 0:
            loss.backward()
            self.optimizer.step()
        self.optimizer.zero_grad()
        self.current_model_probs = updated_probs

    def freeze(self):
        self.frozen = True
        self._outputs = None
        self.model.eval()


def build(model):
    return ETA(model)
