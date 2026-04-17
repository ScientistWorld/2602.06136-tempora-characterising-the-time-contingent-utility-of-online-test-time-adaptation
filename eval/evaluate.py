#!/usr/bin/env python3
"""
Main Tempora evaluation script.

Evaluates TTA methods on ImageNet-C with time-contingent utility metrics.
Supports discrete, continuous, and amortised utility evaluation.
Outputs scoring/scores.json with aggregated results.
"""

import os
import sys
import json
import time
import gc
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet50
from torchvision.datasets import ImageFolder
from PIL import Image

sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user/eval')

from tta_methods import create_tta_model
from eval.metrics import DiscreteUtility, ContinuousUtility, AmortisedUtility


# ============================================================
# Corruption types (ImageNet-C)
# ============================================================
CORRUPTION_TYPES = [
    'gaussian_noise', 'shot_noise', 'impulse_noise',
    'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
    'snow', 'frost', 'fog', 'brightness',
    'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression',
]

# Paper's reported lambda_baseline for ResNet-50 on ImageNet (ms)
LAMBDA_BASELINE = 39.9


# ============================================================
# Corruption Generator
# ============================================================
class ImageCorruptor:
    """Generates ImageNet-C-like corruptions on-the-fly at severity 5."""

    def __init__(self, severity=5):
        self.severity = severity

    def _gaussian_blur(self, img, sigma):
        """Apply gaussian blur with given sigma. Kernel size = 2*ceil(3*sigma)+1."""
        from torchvision.transforms.functional import gaussian_blur
        ks = int(2 * np.ceil(3 * sigma) + 1)
        ks = max(ks, 1) | 1  # ensure odd and >=1
        return gaussian_blur(img.unsqueeze(0), [ks, ks]).squeeze(0)

    def _corrupt_gaussian_noise(self, img, sev):
        # imagecorruptions severity levels: [0.08, 0.12, 0.18, 0.26, 0.38]
        sigmas = [0.08, 0.12, 0.18, 0.26, 0.38]
        sigma = sigmas[min(sev - 1, 4)]
        return torch.clamp(img + torch.randn_like(img) * sigma, 0, 1)

    def _corrupt_shot_noise(self, img, sev):
        # imagecorruptions: photon counts [60, 25, 12, 5, 3]
        c = [60, 25, 12, 5, 3][min(sev - 1, 4)]
        noisy = torch.poisson(img * c) / c
        return torch.clamp(noisy, 0, 1)

    def _corrupt_impulse_noise(self, img, sev):
        # imagecorruptions: salt-and-pepper amounts [0.01, 0.02, 0.03, 0.05, 0.07]
        amounts = [0.01, 0.02, 0.03, 0.05, 0.07]
        p = amounts[min(sev - 1, 4)]
        # Per-pixel salt and pepper
        C, H, W = img.shape
        salt_mask = torch.rand(1, H, W) < (p / 2)
        pepper_mask = torch.rand(1, H, W) < (p / 2)
        result = img.clone()
        result = torch.where(salt_mask.expand_as(result), torch.ones_like(result), result)
        result = torch.where(pepper_mask.expand_as(result), torch.zeros_like(result), result)
        return result.clamp(0, 1)

    def _corrupt_defocus_blur(self, img, sev):
        # imagecorruptions: [(3,0.1), (4,0.5), (6,1), (8,1.5), (10,2)]
        params = [(3, 0.1), (4, 0.5), (6, 1.0), (8, 1.5), (10, 2.0)]
        radius, sigma_alias = params[min(sev - 1, 4)]
        sigma = radius * 0.6 + sigma_alias
        return self._gaussian_blur(img, sigma)

    def _corrupt_glass_blur(self, img, sev):
        # imagecorruptions: [(0.7,1,2), (0.9,2,1), (1,2,3), (1.1,3,2), (1.5,4,2)]
        params = [(0.7, 1, 2), (0.9, 2, 1), (1, 2, 3), (1.1, 3, 2), (1.5, 4, 2)]
        sigma, max_k, iters = params[min(sev - 1, 4)]
        C, H, W = img.shape
        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=img.device, dtype=torch.float32),
            torch.arange(W, device=img.device, dtype=torch.float32), indexing='ij')
        for _ in range(iters):
            dx = torch.randn(H, W, device=img.device) * sigma
            dy = torch.randn(H, W, device=img.device) * sigma
            src_x = (x_grid + dx).clamp(0, W - 1).long()
            src_y = (y_grid + dy).clamp(0, H - 1).long()
            img = img[:, src_y, src_x]
        return img.clamp(0, 1)

    def _corrupt_motion_blur(self, img, sev):
        # imagecorruptions creates directional blur kernel
        # Approximate with anisotropic gaussian or strong gaussian blur
        params = [3.0, 5.0, 8.0, 12.0, 16.0]
        sigma = params[min(sev - 1, 4)]
        return self._gaussian_blur(img, sigma)

    def _corrupt_zoom_blur(self, img, sev):
        # imagecorruptions: zoom_levels from 1.0 to [1.11, 1.16, 1.21, 1.26, 1.31]
        # step=0.01, so 11-31 zoom-and-average steps
        from torchvision.transforms.functional import resize
        C, H, W = img.shape
        end_zooms = [1.11, 1.16, 1.21, 1.26, 1.31]
        end_zoom = end_zooms[min(sev - 1, 4)]
        zoom_levels = torch.arange(1.0, end_zoom, 0.01)
        result = img.clone()
        for scale in zoom_levels[1:]:  # skip 1.0
            nh = max(8, int(H / scale))
            nw = max(8, int(W / scale))
            zoomed = resize(img.unsqueeze(0), [nh, nw])
            zoomed = resize(zoomed, [H, W])
            result = (result + zoomed.squeeze(0)) / 2.0
        return result.clamp(0, 1)

    def _corrupt_brightness(self, img, sev):
        # imagecorruptions adds to HSV value: [0.1, 0.2, 0.3, 0.4, 0.5]
        deltas = [0.1, 0.2, 0.3, 0.4, 0.5]
        delta = deltas[min(sev - 1, 4)]
        # Approximate HSV value boost in RGB space
        # V = max(R,G,B), adding delta to V means boosting all channels
        return torch.clamp(img + delta, 0, 1)

    def _corrupt_fog(self, img, sev):
        # imagecorruptions uses proper fog simulation with depth scattering
        # Severity 5 is very dense fog
        fog_params = [0.3, 0.5, 0.8, 1.2, 1.8]
        fog_strength = fog_params[min(sev - 1, 4)]
        # Dense gray-white fog blended with inverse depth-like weighting
        fog_color = torch.ones_like(img) * 0.7
        alpha = min(0.95, fog_strength * 0.5)
        return torch.clamp(img * (1 - alpha) + fog_color * alpha, 0, 1)

    def _corrupt_snow(self, img, sev):
        # Heavy snow: lots of white speckles + multiple snow layers
        C, H, W = img.shape
        snow_amounts = [0.05, 0.1, 0.15, 0.2, 0.3]
        p = snow_amounts[min(sev - 1, 4)]
        # Multiple passes of snow for layered effect
        result = img.clone()
        for _ in range(3):
            snow_mask = torch.rand(1, H, W) < p
            snow = torch.ones_like(result) * (0.8 + 0.2 * torch.rand_like(result[:1]))
            result = torch.where(snow_mask.expand_as(result), snow, result)
        # Blue-white tint
        if C == 3:
            result[0] = torch.clamp(result[0] * 0.9, 0, 1)
            result[2] = torch.clamp(result[2] * 1.1 + 0.05, 0, 1)
        return result.clamp(0, 1)

    def _corrupt_frost(self, img, sev):
        # imagecorruptions overlays real frost images - simulate with strong noisy overlay
        C, H, W = img.shape
        alphas = [0.2, 0.35, 0.5, 0.65, 0.8]
        alpha = alphas[min(sev - 1, 4)]
        # Frost pattern: high-frequency noise biased towards white
        frost_pattern = torch.rand(C, H, W) * 0.4 + 0.6
        # Add some structure (blur the frost for coherence)
        frost_pattern = self._gaussian_blur(frost_pattern, 2.0)
        return torch.clamp(img * (1 - alpha) + frost_pattern * alpha, 0, 1)

    def _corrupt_contrast(self, img, sev):
        # imagecorruptions reduces contrast via HSV saturation manipulation
        factors = [0.75, 0.5, 0.3, 0.2, 0.1]
        factor = factors[min(sev - 1, 4)]
        mean = img.mean(dim=(1, 2), keepdim=True)
        return torch.clamp((img - mean) * factor + mean, 0, 1)

    def _corrupt_elastic_transform(self, img, sev):
        # Elastic deformation with increasing displacement
        C, H, W = img.shape
        alphas = [20, 40, 60, 80, 100]
        alpha = alphas[min(sev - 1, 4)]
        from torchvision.transforms.functional import gaussian_blur
        dx = torch.randn(1, H, W) * alpha
        dy = torch.randn(1, H, W) * alpha
        dx = gaussian_blur(dx.unsqueeze(0), [9, 9]).squeeze(0)
        dy = gaussian_blur(dy.unsqueeze(0), [9, 9]).squeeze(0)
        y_grid, x_grid = torch.meshgrid(
            torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij')
        grid = torch.stack([x_grid + dx.squeeze() * 2 / W,
                            y_grid + dy.squeeze() * 2 / H], dim=-1)
        grid = grid.unsqueeze(0).clamp(-1, 1)
        result = F.grid_sample(img.unsqueeze(0), grid, align_corners=True,
                               padding_mode='reflection')
        return result.squeeze(0).clamp(0, 1)

    def _corrupt_pixelate(self, img, sev):
        # Downscale then upscale - increasing pixelation
        from torchvision.transforms.functional import resize
        h, w = img.shape[1:]
        factors = [0.6, 0.5, 0.4, 0.3, 0.2]
        factor = factors[min(sev - 1, 4)]
        nh, nw = max(8, int(h * factor)), max(8, int(w * factor))
        small = resize(img.unsqueeze(0), [nh, nw])
        return resize(small, [h, w]).squeeze(0).clamp(0, 1)

    def _corrupt_jpeg_compression(self, img, sev):
        # JPEG-like quantization with decreasing quality
        qualities = [55, 35, 20, 10, 5]
        quality = qualities[min(sev - 1, 4)]
        n_levels = max(2, quality // 5)
        step = 1.0 / n_levels
        quantized = torch.round(img / step) * step
        return quantized.clamp(0, 1)

    def _corrupt(self, img, corruption_type):
        method = f'_corrupt_{corruption_type}'
        if hasattr(self, method):
            return getattr(self, method)(img, self.severity)
        return img

    def corrupt(self, img_tensor, corruption_type):
        """Apply corruption to a batch of image tensors [B, C, H, W]."""
        result = img_tensor.clone()
        for i in range(result.shape[0]):
            result[i] = self._corrupt(result[i], corruption_type)
        return result


# ============================================================
# Dataset
# ============================================================
class ImageNetValDataset(Dataset):
    """ImageNet val with on-the-fly corruptions."""

    def __init__(self, val_path, corruption_type, severity=5, num_samples=None,
                 corrupt_severity=5):
        self.base = ImageFolder(val_path)
        if num_samples:
            self.base.samples = self.base.samples[:num_samples]
            self.base.targets = self.base.targets[:num_samples]
        self.corruption_type = corruption_type
        self.corruptor = ImageCorruptor(severity=corrupt_severity)
        self.normalize = transforms.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        path, label = self.base.samples[idx]
        img = Image.open(path).convert('RGB')
        img = transforms.Resize(256)(img)
        img = transforms.CenterCrop(224)(img)
        img = transforms.ToTensor()(img)
        img = self.corruptor.corrupt(img.unsqueeze(0), self.corruption_type).squeeze(0)
        img = self.normalize(img)
        return img, label


# ============================================================
# Evaluation
# ============================================================
def evaluate_method_batch(model, tta_wrapper, dataloader, device):
    """Run evaluation and collect per-batch accuracies and latencies."""
    model.eval()
    tta_wrapper.model.eval()

    all_accs, all_lats = [], []

    for imgs, labels in dataloader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        t0 = time.perf_counter()
        tta_wrapper.update(imgs, labels)
        with torch.no_grad():
            logits = tta_wrapper.predict(imgs)
        t1 = time.perf_counter()

        pred = logits.argmax(1) if isinstance(logits, torch.Tensor) else torch.tensor(logits)
        acc = (pred == labels).float().mean().item()
        all_accs.append(acc)
        all_lats.append((t1 - t0) * 1000.0)

    return np.array(all_accs), np.array(all_lats)


def compute_utilities(accuracies, latencies, lambda_baseline, N=None):
    """Compute all three utility metrics for a single method/corruption."""
    if N is None:
        N = len(accuracies)

    out = {}

    # Discrete utility: rho in [1.0, 0.7, 0.5, 0.35, 0.25]
    for rho_pct in [100, 70, 50, 35, 25]:
        rho = rho_pct / 100.0
        du = DiscreteUtility(rho=rho, lambda_baseline=lambda_baseline, N=N,
                              delta_batch=latencies)
        du_r = du.compute()
        si = du_r['served_indices']
        du_full = DiscreteUtility.compute_from_results(si, accuracies, N)
        out[f'discrete_rho{rho_pct}'] = {
            'U_discrete': float(du_full['U_discrete']) * 100,
            'alpha': float(du_full['alpha']) * 100,
            'a_served': float(du_full['a_served']) * 100,
        }

    # Continuous utility: T in [50, 100, 200, 400, 1000] ms
    for T in [50, 100, 200, 400, 1000]:
        cu = ContinuousUtility(T=T, lambda_baseline=lambda_baseline, N=N,
                                delta_batch=latencies)
        cu_r = cu.compute(accuracies)
        out[f'continuous_T{T}'] = {
            'U_continuous': float(cu_r['U_continuous']) * 100,
            'a': float(cu_r['a']) * 100,
            'kappa': float(cu_r['kappa']),
        }

    # Amortised utility: B in [1, 2, 4, 8, 16, 32] seconds
    for B in [1, 2, 4, 8, 16, 32]:
        au = AmortisedUtility(B=B, lambda_baseline=lambda_baseline, N=N,
                               delta_batch=latencies)
        au_r = au.compute(accuracies)
        out[f'amortised_B{B}'] = {
            'U_amortised': float(au_r['U_amortised']) * 100,
            'beta': float(au_r['beta']),
            'a_adapt': float(au_r['a_adapt']) * 100,
            'a_frozen': float(au_r['a_frozen']) * 100,
        }

    return out


def load_model(device):
    """Load ResNet-50 with pretrained weights."""
    local_path = '/home/user/shared/models/resnet50-11ad3fa6.pth'
    print("Loading ResNet-50...")
    if os.path.exists(local_path):
        sd = torch.load(local_path, map_location=device, weights_only=True)
        model = resnet50(weights=None)
        model.load_state_dict(sd)
    else:
        model = resnet50(weights='IMAGENET1K_V1')
    model = model.to(device)
    model.eval()
    print(f"Model on {device}")
    return model


def run_evaluation(method_names, imagenet_val_path, device='cuda',
                   batch_size=64, num_workers=4, max_samples=8192,
                   corruptions=None, output_path='results.json'):
    """Run full evaluation pipeline."""

    model = load_model(device)
    if corruptions is None:
        corruptions = CORRUPTION_TYPES

    # Save initial state dict for episodic resets (keep on CPU to save GPU memory)
    initial_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

    # Results: method -> corruption -> per-batch data
    all_results = {}

    for method in method_names:
        print(f"\n=== Method: {method} ===")
        gc.collect()
        torch.cuda.empty_cache()

        for corr in corruptions:
            print(f"  {corr}...", end=' ', flush=True)

            # Check if ImageNet val exists
            if not os.path.exists(imagenet_val_path):
                print(f"SKIP (no ImageNet val)")
                continue

            # Episodic reset: restore model to initial state before each corruption
            model.load_state_dict(initial_state)
            model.eval()
            tta = create_tta_model(model, method)

            dataset = ImageNetValDataset(
                imagenet_val_path, corr, num_samples=max_samples)
            loader = DataLoader(dataset, batch_size=batch_size,
                                shuffle=False, num_workers=num_workers,
                                pin_memory=(device == 'cuda'))

            accs, lats = evaluate_method_batch(model, tta, loader, device)
            N = len(accs)
            utils = compute_utilities(accs, lats, LAMBDA_BASELINE, N)

            if method not in all_results:
                all_results[method] = {}
            all_results[method][corr] = {
                'offline_accuracy': float(accs.mean()) * 100,
                'mean_latency_ms': float(lats.mean()),
                'utilities': utils,
            }
            print(f"acc={accs.mean()*100:.1f}%, lat={lats.mean():.1f}ms")

            # Free GPU memory aggressively
            del tta, loader, dataset
            gc.collect()
            torch.cuda.empty_cache()

        # Save incremental results after each method
        with open(output_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"  (saved incremental results)")

    # Save raw results
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nRaw results -> {output_path}")

    # Build scores.json directly into scoring/
    scores_output = '/home/user/scoring/scores.json'
    build_scores_json(all_results, scores_output)
    print(f"Scores -> {scores_output}")

    return all_results


def build_scores_json(all_results, output_path):
    """Build scoring/scores.json from evaluation results."""
    scores = {'experiments': {}}

    # Compute per-method, per-metric averages across corruptions
    method_avgs = {}
    for method, method_data in all_results.items():
        method_avgs[method] = {}
        offline_accs = []
        # Collect all metric values across corruptions
        for corr, corr_data in method_data.items():
            if 'offline_accuracy' in corr_data:
                offline_accs.append(corr_data['offline_accuracy'])
            if 'utilities' not in corr_data:
                continue
            utils = corr_data['utilities']
            for key, val in utils.items():
                if key not in method_avgs[method]:
                    method_avgs[method][key] = []
                method_avgs[method][key].append(val)

        # Store offline accuracy
        if offline_accs:
            method_avgs[method]['_offline_acc'] = np.mean(offline_accs)

    # Average per method
    for method, metrics in method_avgs.items():
        avg_metrics = {}
        for k, v in metrics.items():
            if isinstance(v, list):
                if len(v) == 0:
                    continue
                if isinstance(v[0], dict):
                    # Aggregate nested dict: average each sub-key across corruptions
                    sub_keys = v[0].keys()
                    avg_metrics[k] = {sk: np.mean([d[sk] for d in v]) for sk in sub_keys}
                else:
                    avg_metrics[k] = np.mean(v)
            else:
                avg_metrics[k] = v
        method_avgs[method] = avg_metrics

    # Offline accuracy experiment
    offline_results = {}
    for method, metrics in method_avgs.items():
        if '_offline_acc' in metrics:
            offline_results[method] = {'mean_accuracy': round(metrics['_offline_acc'], 2)}
    if offline_results:
        scores['experiments']['offline_accuracy'] = {
            'description': 'Offline accuracy (no temporal constraints)',
            'weight': 0.15,
            'primary_metric': 'mean_accuracy',
            'metrics': {'mean_accuracy': {'higher_is_better': True, 'coefficient': 1.0}},
            'results': offline_results,
        }

    # Discrete utility experiments
    for rho_pct in [100, 70, 50, 35, 25]:
        rho_key = f'discrete_rho{rho_pct}'
        exp_name = f'discrete_utility_{rho_pct}'
        results = {}
        for method, metrics in method_avgs.items():
            if rho_key in metrics:
                m = metrics[rho_key]
                results[method] = {
                    'U_discrete': round(m['U_discrete'], 2),
                    'alpha': round(m['alpha'], 2),
                    'a_served': round(m['a_served'], 2),
                }
        if results:
            scores['experiments'][exp_name] = {
                'description': f'Discrete utility at rho={rho_pct}%',
                'weight': 0.0,
                'primary_metric': 'U_discrete',
                'metrics': {
                    'U_discrete': {'higher_is_better': True, 'coefficient': 1.0},
                    'alpha': {'higher_is_better': True, 'coefficient': 0.0},
                    'a_served': {'higher_is_better': True, 'coefficient': 0.0},
                },
                'results': results,
            }

    # Continuous utility experiments
    for T in [50, 100, 200, 400, 1000]:
        key = f'continuous_T{T}'
        exp_name = f'continuous_utility_T{T}'
        results = {}
        for method, metrics in method_avgs.items():
            if key in metrics:
                m = metrics[key]
                results[method] = {
                    'U_continuous': round(m['U_continuous'], 2),
                    'a': round(m['a'], 2),
                    'kappa': round(m['kappa'], 4),
                }
        if results:
            scores['experiments'][exp_name] = {
                'description': f'Continuous utility at T={T}ms',
                'weight': 0.0,
                'primary_metric': 'U_continuous',
                'metrics': {
                    'U_continuous': {'higher_is_better': True, 'coefficient': 1.0},
                    'a': {'higher_is_better': True, 'coefficient': 0.0},
                    'kappa': {'higher_is_better': True, 'coefficient': 0.0},
                },
                'results': results,
            }

    # Amortised utility experiments
    for B in [1, 2, 4, 8, 16, 32]:
        key = f'amortised_B{B}'
        exp_name = f'amortised_utility_B{B}'
        results = {}
        for method, metrics in method_avgs.items():
            if key in metrics:
                m = metrics[key]
                results[method] = {
                    'U_amortised': round(m['U_amortised'], 2),
                    'beta': round(m['beta'], 4),
                    'a_adapt': round(m['a_adapt'], 2),
                    'a_frozen': round(m['a_frozen'], 2),
                }
        if results:
            scores['experiments'][exp_name] = {
                'description': f'Amortised utility at B={B}s',
                'weight': 0.0,
                'primary_metric': 'U_amortised',
                'metrics': {
                    'U_amortised': {'higher_is_better': True, 'coefficient': 1.0},
                    'beta': {'higher_is_better': True, 'coefficient': 0.0},
                    'a_adapt': {'higher_is_better': True, 'coefficient': 0.0},
                    'a_frozen': {'higher_is_better': True, 'coefficient': 0.0},
                },
                'results': results,
            }

    with open(output_path, 'w') as f:
        json.dump(scores, f, indent=2)
    print(f"Scores -> {output_path}")


# ============================================================
# Main
# ============================================================
def merge_results(results_dir, output_path):
    """Merge per-method result files into a single scores.json."""
    all_results = {}
    for fname in sorted(os.listdir(results_dir)):
        if fname.endswith('.json'):
            fpath = os.path.join(results_dir, fname)
            with open(fpath) as f:
                method_results = json.load(f)
            all_results.update(method_results)
            print(f"Merged {fname}: methods={list(method_results.keys())}")

    print(f"\nTotal methods merged: {len(all_results)}")
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    scores_output = '/home/user/scoring/scores.json'
    build_scores_json(all_results, scores_output)
    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default='all')
    parser.add_argument('--corruption', type=str, default='all')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_samples', type=int, default=8192)
    parser.add_argument('--output', type=str, default='results/results.json')
    parser.add_argument('--results_dir', type=str, default=None,
                        help='Directory for per-method result files')
    parser.add_argument('--merge_only', type=str, default=None,
                        help='Directory of per-method results to merge into scores.json')
    args = parser.parse_args()

    # Merge-only mode: combine per-method results into scores.json
    if args.merge_only:
        merge_results(args.merge_only, args.output)
        sys.exit(0)

    methods = ['standard', 'adabn', 'lame', 'neo', 'tent', 'eta', 'shot_im', 'sar']
    if args.method != 'all':
        methods = [args.method]

    corruptions = CORRUPTION_TYPES
    if args.corruption != 'all':
        corruptions = [args.corruption]

    # Find ImageNet val
    paths = [
        '/home/user/shared/datasets/imagenet/val',
        '/home/user/data/imagenet/val',
        '/home/user/shared/datasets/ImageNetC/val',
    ]
    val_path = None
    for p in paths:
        if os.path.exists(p):
            val_path = p
            break

    if val_path is None:
        print("ERROR: ImageNet val not found. Check download.sh was run.")
        sys.exit(1)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Per-method mode: save each method to its own file
    if args.results_dir:
        os.makedirs(args.results_dir, exist_ok=True)
        for method in methods:
            print(f"\n{'='*60}")
            print(f"Running method: {method}")
            print(f"{'='*60}")
            method_output = os.path.join(args.results_dir, f'{method}.json')
            run_evaluation(
                method_names=[method],
                imagenet_val_path=val_path,
                device=args.device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                max_samples=args.max_samples,
                corruptions=corruptions,
                output_path=method_output,
            )
            # Force GPU memory cleanup between methods
            gc.collect()
            torch.cuda.empty_cache()
        # Merge all per-method results
        merge_results(args.results_dir, args.output)
    else:
        run_evaluation(
            method_names=methods,
            imagenet_val_path=val_path,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_samples=args.max_samples,
            corruptions=corruptions,
            output_path=args.output,
        )
