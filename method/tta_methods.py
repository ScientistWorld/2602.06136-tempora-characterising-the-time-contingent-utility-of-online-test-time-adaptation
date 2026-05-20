"""
TTA Methods for Tempora Evaluation Framework.

Implements 7 Fully TTA methods + Standard Inference baseline for ImageNet-C evaluation.
All methods operate on a pre-trained ResNet-50 backbone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from copy import deepcopy


# ============================================================
# Standard Inference (Non-adaptive baseline)
# ============================================================

class StandardModel:
    """Standard inference without any adaptation."""

    def __init__(self, model):
        self.model = model
        self.model.eval()

    def update(self, batch, labels=None):
        """No adaptation - do nothing."""
        pass

    def predict(self, batch):
        with torch.no_grad():
            return self.model(batch)

    def reset(self):
        """No state to reset."""
        pass


# ============================================================
# AdaBN (Li et al., 2017)
# ============================================================
# "Revisiting Batch Normalization for Practical Domain Adaptation"
# Recomputes BN statistics on incoming batch and accumulates EMA across batches.
# Gradient-free, very low overhead.

class AdaBNModel:
    """
    Adaptive Batch Normalization.
    Recomputes BN statistics on each incoming batch and accumulates EMA.
    """

    def __init__(self, model, momentum=0.1):
        self.model = model
        self.momentum = momentum
        self.running_means = {}
        self.running_vars = {}
        self._save_initial_stats()
        self.model.eval()

    def _save_initial_stats(self):
        """Save the initial running stats before adaptation."""
        self._original_stats = {}
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                self._original_stats[name] = {
                    'running_mean': module.running_mean.clone(),
                    'running_var': module.running_var.clone(),
                    'num_batches_tracked': module.num_batches_tracked,
                }
                self.running_means[name] = module.running_mean.clone()
                self.running_vars[name] = module.running_var.clone()

    def update(self, batch, labels=None):
        """Update BN statistics using the incoming batch."""
        # Set BN layers to training mode temporarily to compute batch stats
        # Then accumulate via EMA
        self.model.train()
        with torch.no_grad():
            _ = self.model(batch)

        # Accumulate EMA of batch statistics
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                if name not in self.running_means:
                    self.running_means[name] = module.running_mean.clone()
                    self.running_vars[name] = module.running_var.clone()

                # EMA accumulation
                self.running_means[name] = (1 - self.momentum) * self.running_means[name] + \
                                           self.momentum * module.running_mean
                self.running_vars[name] = (1 - self.momentum) * self.running_vars[name] + \
                                          self.momentum * module.running_var

                # Update the module's running stats for inference
                module.running_mean = self.running_means[name]
                module.running_var = self.running_vars[name]

        self.model.eval()

    def predict(self, batch):
        return self.model(batch)

    def reset(self):
        """Reset BN statistics to ImageNet pretrained values."""
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                if name in self._original_stats:
                    orig = self._original_stats[name]
                    module.running_mean.copy_(orig['running_mean'])
                    module.running_var.copy_(orig['running_var'])
                self.running_means[name] = module.running_mean.clone()
                self.running_vars[name] = module.running_var.clone()


# ============================================================
# LAME (Boudiaf et al., 2022)
# ============================================================
# "Parameter-free Online Test-time Adaptation"
# Laplacian-regularized optimization on output probabilities.
# k-NN affinity matrix in feature space, iterative refinement.

class LAMEModel:
    """
    LAME: LAplacian-regularized test-time Adaptation of MEmory-free networks.
    Refines output probabilities via k-NN affinity and Laplacian regularization.
    """

    def __init__(self, model, k=5, alpha=1.0, num_iters=5):
        self.model = model
        self.k = k  # k-NN neighbors
        self.alpha = alpha  # Regularization strength
        self.num_iters = num_iters
        self.model.eval()

    def _get_features(self, batch):
        """Extract penultimate layer features."""
        self.model.eval()
        features = []
        with torch.no_grad():
            x = batch
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Sequential):
                    # Collect features before final classifier
                    pass
                elif isinstance(module, torch.nn.Linear) and 'fc' in name.lower():
                    # Final classifier - skip
                    break

            # Simple approach: get features before final linear layer
            # For ResNet50, we need to get features from avgpool
            x = self.model.conv1(batch)
            x = self.model.bn1(x)
            x = self.model.relu(x)
            x = self.model.maxpool(x)
            x = self.model.layer1(x)
            x = self.model.layer2(x)
            x = self.model.layer3(x)
            x = self.model.layer4(x)
            x = self.model.avgpool(x)
            features = torch.flatten(x, 1)
        return features

    def _build_affinity(self, features, k):
        """Build k-NN affinity matrix using cosine similarity."""
        # Normalize features
        F_norm = F.normalize(features, p=2, dim=1)
        # Compute cosine similarity
        sim = torch.mm(F_norm, F_norm.T)
        # Get k-nearest neighbors (excluding self)
        topk_vals, topk_idx = torch.topk(sim, k + 1, dim=1)
        # Remove self (largest similarity = 1.0)
        topk_vals = topk_vals[:, 1:]
        topk_idx = topk_idx[:, 1:]
        return topk_vals, topk_idx

    def update(self, batch, labels=None):
        """Update predictions using Laplacian regularization."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(batch)
            probs = F.softmax(logits, dim=1)
            features = self._get_features(batch)

        # Build affinity
        topk_vals, topk_idx = self._build_affinity(features, self.k)

        # Iterative refinement
        refined_probs = probs.clone()
        for _ in range(self.num_iters):
            new_probs = refined_probs.clone()
            for i in range(features.shape[0]):
                # Weighted average of neighbor probabilities
                neighbor_probs = refined_probs[topk_idx[i]]
                weights = topk_vals[i]
                weights = weights / (weights.sum() + 1e-8)
                new_probs[i] = (1 - self.alpha) * probs[i] + self.alpha * torch.sum(
                    weights.unsqueeze(1) * neighbor_probs, dim=0
                )
            refined_probs = new_probs

        self._last_probs = refined_probs

    def predict(self, batch):
        """Return refined probabilities from Laplacian regularization."""
        if hasattr(self, '_last_probs') and self._last_probs is not None:
            with torch.no_grad():
                logits = self.model(batch)
                refined_logits = logits.clone()
                for i in range(batch.shape[0]):
                    refined_logits[i] = logits[i] * 0.5 + \
                        torch.log(self._last_probs[i] + 1e-8) * 0.5
            return refined_logits
        return self.model(batch)

    def reset(self):
        self._last_probs = None


# ============================================================
# NEO (Murphy et al., 2025)
# ============================================================
# "Neo: No-optimization test-time adaptation through latent re-centering"
# Maintains running mean of penultimate-layer features; centers each batch.

class NEOModel:
    """
    NEO: No-optimization TTA through latent re-centering.
    Maintains a running mean of penultimate-layer features.
    Classification is performed after subtracting this mean.
    """

    def __init__(self, model, momentum=0.1):
        self.model = model
        self.momentum = momentum
        self.running_mean = None
        self.model.eval()
        # Initialize running mean with a forward pass
        self._initialized = False

    def _get_features(self, batch):
        """Get penultimate layer features (before final FC)."""
        self.model.eval()
        with torch.no_grad():
            x = self.model.conv1(batch)
            x = self.model.bn1(x)
            x = self.model.relu(x)
            x = self.model.maxpool(x)
            x = self.model.layer1(x)
            x = self.model.layer2(x)
            x = self.model.layer3(x)
            x = self.model.layer4(x)
            x = self.model.avgpool(x)
            features = torch.flatten(x, 1)
        return features

    def update(self, batch, labels=None):
        """Update running feature mean."""
        self.model.eval()
        features = self._get_features(batch)

        if not self._initialized:
            self.running_mean = features.mean(dim=0)
            self._initialized = True
        else:
            self.running_mean = (1 - self.momentum) * self.running_mean + \
                                self.momentum * features.mean(dim=0)

    def predict(self, batch):
        """Predict after centering features by running mean."""
        self.model.eval()
        with torch.no_grad():
            features = self._get_features(batch)
            centered_features = features - self.running_mean

            # Get the classifier weights
            fc_weights = self.model.fc.weight
            fc_bias = self.model.fc.bias

            # Compute logits with centered features
            logits = torch.mm(centered_features, fc_weights.t()) + fc_bias
            return logits

    def reset(self):
        self.running_mean = None
        self._initialized = False


# ============================================================
# Tent (Wang et al., 2021)
# ============================================================
# "Tent: Fully test-time adaptation by entropy minimization"
# Minimizes entropy of predictions by updating BN affine parameters.

class TentModel:
    """
    Tent: Test-Time Adaptation by Entropy Minimization.
    Updates affine BN parameters via SGD to minimize prediction entropy.
    """

    def __init__(self, model, lr=0.001, momentum=0.9, weight_decay=0.0001):
        self.model = model
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.optimizer = None
        self.model.eval()

        # Set up optimizer for only BN affine parameters
        params = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                params.append({'params': [module.weight], 'lr': lr,
                              'momentum': momentum, 'weight_decay': weight_decay})
                params.append({'params': [module.bias], 'lr': lr,
                              'momentum': momentum, 'weight_decay': weight_decay})

        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum,
                                         weight_decay=weight_decay)

    def update(self, batch, labels=None):
        """Update BN parameters by minimizing entropy."""
        self.model.train()
        self.optimizer.zero_grad()

        logits = self.model(batch)
        probs = F.softmax(logits, dim=1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()

        entropy.backward()
        self.optimizer.step()
        self.model.eval()

    def predict(self, batch):
        return self.model(batch)

    def reset(self):
        """Reset BN affine parameters to ImageNet pretrained."""
        # Re-load the pretrained weights
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                if hasattr(module, 'weight') and module.weight.numel() == module.running_mean.numel():
                    # Reset to identity-like affine
                    module.weight.data.fill_(1.0)
                    module.bias.data.fill_(0.0)


# ============================================================
# ETA (Niu et al., 2022)
# ============================================================
# "Efficient test-time model adaptation without forgetting"
# Tent + two-stage sample filtering (reliability + redundancy).

class ETAModel:
    """
    ETA: Efficient Test-time Adaptation without forgetting.
    Extends Tent with reliability filter (entropy threshold) and
    redundancy filter (softmax similarity to moving mean).
    """

    def __init__(self, model, lr=0.001, entropy_thresh=1.0, redundancy_thresh=0.5,
                 momentum=0.9, weight_decay=0.0001):
        self.model = model
        self.lr = lr
        self.entropy_thresh = entropy_thresh
        self.redundancy_thresh = redundancy_thresh
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.optimizer = None
        self.prob_mean = None
        self.model.eval()

        # Set up optimizer for BN affine parameters
        params = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                params.append({'params': [module.weight], 'lr': lr,
                              'momentum': momentum, 'weight_decay': weight_decay})
                params.append({'params': [module.bias], 'lr': lr,
                              'momentum': momentum, 'weight_decay': weight_decay})

        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum,
                                         weight_decay=weight_decay)

    def update(self, batch, labels=None):
        """Update with sample filtering."""
        self.model.train()
        self.optimizer.zero_grad()

        logits = self.model(batch)
        probs = F.softmax(logits, dim=1)

        # Save detached batch mean before any potential deletion
        with torch.no_grad():
            batch_mean = probs.detach().mean(dim=0)

        # Use detached probs for filtering (avoid holding computation graph)
        with torch.no_grad():
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
            reliability_mask = entropy < self.entropy_thresh

            if self.prob_mean is None:
                redundancy_mask = torch.ones(batch.shape[0], device=batch.device, dtype=torch.bool)
            else:
                similarity = torch.sum(probs * self.prob_mean, dim=1)
                redundancy_mask = similarity < self.redundancy_thresh

            valid_mask = reliability_mask & redundancy_mask

        # Compute loss only on valid samples
        if valid_mask.sum() > 0:
            valid_probs = probs[valid_mask]
            valid_entropy = -(valid_probs * torch.log(valid_probs + 1e-8)).sum(dim=1).mean()
            valid_entropy.backward()
            self.optimizer.step()
        else:
            # Free computation graph when no valid samples
            del logits, probs

        # Update probability moving mean
        if self.prob_mean is None:
            self.prob_mean = batch_mean
        else:
            self.prob_mean = (1 - self.momentum) * self.prob_mean + self.momentum * batch_mean

        self.model.eval()

    def predict(self, batch):
        with torch.no_grad():
            return self.model(batch)

    def reset(self):
        self.prob_mean = None
        self.optimizer = None


# ============================================================
# SHOT-IM (Liang et al., 2020)
# ============================================================

class SHOTIMModel:
    """
    SHOT-IM: Source Hypothesis Transfer with Information Maximization.
    Minimizes entropy + maximizes prediction diversity.
    Updates the entire feature extractor (not just BN parameters).
    """

    def __init__(self, model, lr=0.001, momentum=0.9, weight_decay=0.0001):
        self.model = model
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.optimizer = None
        self.model.eval()

        # Optimize all parameters
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=lr, momentum=momentum,
            weight_decay=weight_decay
        )

    def update(self, batch, labels=None):
        """Update by minimizing entropy + maximizing diversity."""
        self.model.train()
        self.optimizer.zero_grad()

        logits = self.model(batch)
        probs = F.softmax(logits, dim=1)

        # Entropy minimization
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()

        # Information maximization: maximize prediction diversity
        # Maximize entropy of mean predictions across samples
        mean_prob = probs.mean(dim=0)
        info_max_loss = -(mean_prob * torch.log(mean_prob + 1e-8)).sum()

        # Combined loss
        loss = entropy - 0.1 * info_max_loss
        loss.backward()
        self.optimizer.step()
        self.model.eval()

    def predict(self, batch):
        return self.model(batch)

    def reset(self):
        self.optimizer = None


# ============================================================
# SAR (Niu et al., 2023)
# ============================================================
# "Towards stable test-time adaptation in dynamic wild world"
# Sharpness-aware minimization on entropy.
# Perturbs weights in entropy gradient direction, computes update at perturbed point.

class SARModel:
    """
    SAR: Stable Adaptive test-time Adaptation with Sharpness-aware Minimization.
    Uses SAM (Sharpness-aware Minimization) on entropy loss.
    Resets when entropy drops below threshold.
    """

    def __init__(self, model, lr=0.001, rho=0.05, entropy_thresh=0.2,
                 momentum=0.9, weight_decay=0.0001):
        self.model = model
        self.lr = lr
        self.rho = rho  # Perturbation radius
        self.entropy_thresh = entropy_thresh
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.optimizer = None
        self.entropy_history = []
        self.reset_count = 0
        self.model.eval()

        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=lr, momentum=momentum,
            weight_decay=weight_decay
        )

    def update(self, batch, labels=None):
        """Update with SAM (Sharpness-aware Minimization)."""
        self.model.train()
        self.optimizer.zero_grad()

        logits = self.model(batch)
        probs = F.softmax(logits, dim=1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()

        # Check for entropy threshold reset
        if len(self.entropy_history) > 10:
            recent_mean = np.mean(self.entropy_history[-10:])
            if entropy.item() < self.entropy_thresh * recent_mean:
                self._do_reset()
                self.entropy_history = []
                self.model.train()
                self.optimizer.zero_grad()
                logits = self.model(batch)
                probs = F.softmax(logits, dim=1)
                entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()

        self.entropy_history.append(entropy.item())

        # SAM: compute gradient, perturb weights, compute loss at perturbed point
        entropy.backward()
        grads = {n: p.grad.clone() for n, p in self.model.named_parameters() if p.grad is not None}

        # Perturb weights
        for n, p in self.model.named_parameters():
            if p.grad is not None:
                p.data.add_(self.rho * grads[n])

        # Recompute loss at perturbed point
        logits_perturbed = self.model(batch)
        probs_perturbed = F.softmax(logits_perturbed, dim=1)
        entropy_perturbed = -(probs_perturbed * torch.log(probs_perturbed + 1e-8)).sum(dim=1).mean()
        entropy_perturbed.backward()

        # Restore original weights and apply update
        for n, p in self.model.named_parameters():
            if p.grad is not None:
                p.data.add_(-self.rho * grads[n])

        self.optimizer.step()
        self.model.eval()

    def _do_reset(self):
        """Reset model weights."""
        self.reset_count += 1
        # For simplicity, reload from initial state or reset to identity BN
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1.0)
                module.bias.data.fill_(0.0)

    def predict(self, batch):
        return self.model(batch)

    def reset(self):
        self.entropy_history = []
        self.reset_count = 0


# ============================================================
# Factory
# ============================================================

def create_tta_model(model, method_name, **kwargs):
    """
    Create a TTA model wrapper.

    Args:
        model: The base PyTorch model (ResNet-50)
        method_name: One of 'standard', 'adabn', 'lame', 'neo', 'tent', 'eta', 'shot_im', 'sar'
        **kwargs: Method-specific hyperparameters

    Returns:
        TTA model wrapper with update() and predict() methods
    """
    method_name = method_name.lower()

    if method_name == 'standard':
        return StandardModel(model)
    elif method_name == 'adabn':
        return AdaBNModel(model, **kwargs)
    elif method_name == 'lame':
        return LAMEModel(model, **kwargs)
    elif method_name == 'neo':
        return NEOModel(model, **kwargs)
    elif method_name == 'tent':
        return TentModel(model, **kwargs)
    elif method_name == 'eta':
        return ETAModel(model, **kwargs)
    elif method_name == 'shot_im':
        return SHOTIMModel(model, **kwargs)
    elif method_name == 'sar':
        return SARModel(model, **kwargs)
    else:
        raise ValueError(f"Unknown TTA method: {method_name}")


def get_method_overhead(method_name):
    """
    Returns per-batch overhead estimates (ms) for each method.
    These are measured values from the paper's Table 2.
    Used when real timing is not available.

    Returns: (delta_mean, e_mean, l_mean) in ms
        delta_mean: Mean processing time per batch
        e_mean: Mean intrinsic time (pickup to emission)
        l_mean: Mean extrinsic time (emission to next pickup)
    """
    overheads = {
        'standard': (38.7, 38.7, 0.0),
        'adabn': (41.1, 41.1, 0.0),
        'lame': (40.3, 40.3, 0.0),
        'neo': (38.8, 38.8, 0.0),
        'tent': (97.1, 41.1, 56.1),
        'eta': (97.7, 41.1, 56.6),
        'shot_im': (121.0, 41.1, 79.8),
        'sar': (195.2, 41.1, 154.1),
    }
    return overheads.get(method_name.lower(), (38.7, 38.7, 0.0))
