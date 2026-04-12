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
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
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
    """Generates corruptions on-the-fly from clean ImageNet val images."""

    def __init__(self, severity=5):
        self.severity = severity

    def _corrupt_gaussian_noise(self, img, sev):
        noise = torch.randn_like(img) * (sev * 0.06)
        return torch.clamp(img + noise, 0, 1)

    def _corrupt_shot_noise(self, img, sev):
        noise = torch.randn_like(img) * (sev * 0.09)
        return torch.clamp(img + noise, 0, 1)

    def _corrupt_impulse_noise(self, img, sev):
        noise = torch.randn_like(img) * (sev * 0.06)
        mask = torch.rand_like(img) < 0.05
        return torch.where(mask, noise, img).clamp(0, 1)

    def _corrupt_defocus_blur(self, img, sev):
        from torchvision.transforms.functional import gaussian_blur
        ks = min(15, 3 + (sev // 2) * 2)
        return gaussian_blur(img.unsqueeze(0), ks).squeeze(0)

    def _corrupt_glass_blur(self, img, sev):
        B, H, W = img.shape
        for _ in range(sev):
            perm = torch.randperm(H * W)
            img = img.reshape(B, -1)[:, perm].reshape(B, H, W)
        return img.clamp(0, 1)

    def _corrupt_motion_blur(self, img, sev):
        from torchvision.transforms.functional import gaussian_blur
        ks = min(15, 3 + sev)
        return gaussian_blur(img.unsqueeze(0), ks).squeeze(0)

    def _corrupt_zoom_blur(self, img, sev):
        from torchvision.transforms.functional import resize
        h, w = img.shape[1:]
        scale = max(0.5, 1.0 - sev * 0.02)
        nh, nw = max(8, int(h * scale)), max(8, int(w * scale))
        return resize(img.unsqueeze(0), [nh, nw]).squeeze(0)

    def _corrupt_brightness(self, img, sev):
        factor = 1.0 + sev * 0.2
        return torch.clamp(img * factor, 0, 1)

    def _corrupt_fog(self, img, sev):
        fog = torch.ones_like(img) * sev * 0.02
        return torch.clamp(img * (1 - sev * 0.02) + fog, 0, 1)

    def _corrupt_snow(self, img, sev):
        noise = torch.rand_like(img) * sev * 0.1
        return torch.clamp(img + noise, 0, 1)

    def _corrupt_frost(self, img, sev):
        img = img.clone()
        img[0] = torch.clamp(img[0] + sev * 0.05, 0, 1)
        return img

    def _corrupt_contrast(self, img, sev):
        factor = max(0.4, 1.0 - sev * 0.08)
        mean = img.mean(dim=(1, 2), keepdim=True)
        return torch.clamp((img - mean) * factor + mean, 0, 1)

    def _corrupt_elastic_transform(self, img, sev):
        B, H, W = img.shape
        for _ in range(sev):
            perm = torch.randperm(H * W)
            img = img.reshape(B, -1)[:, perm].reshape(B, H, W)
        return img.clamp(0, 1)

    def _corrupt_pixelate(self, img, sev):
        from torchvision.transforms.functional import resize
        h, w = img.shape[1:]
        factor = max(0.4, 1.0 - sev * 0.04)
        nh, nw = max(8, int(h * factor)), max(8, int(w * factor))
        return resize(img.unsqueeze(0), [nh, nw]).squeeze(0)

    def _corrupt_jpeg_compression(self, img, sev):
        noise = torch.randn_like(img) * sev * 0.02
        return torch.clamp(img + noise, 0, 1)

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
        logits = tta_wrapper.predict(imgs)
        t1 = time.perf_counter()

        acc = (logits.argmax(1) == labels).float().mean().item()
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
        model = torch.hub.load('pytorch/vision', 'resnet50', weights=None)
        model.load_state_dict(sd)
    else:
        model = torch.hub.load('pytorch/vision', 'resnet50', weights='IMAGENET1K_V1')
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

    # Results: method -> corruption -> per-batch data
    all_results = {}

    for method in method_names:
        print(f"\n=== Method: {method} ===")
        tta = create_tta_model(model, method)

        for corr in corruptions:
            print(f"  {corr}...", end=' ', flush=True)

            # Check if ImageNet val exists
            if not os.path.exists(imagenet_val_path):
                print(f"SKIP (no ImageNet val)")
                continue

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
        method_avgs[method] = {k: np.mean(v) if isinstance(v, list) else v
                               for k, v in metrics.items()}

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
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default='all')
    parser.add_argument('--corruption', type=str, default='all')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_samples', type=int, default=8192)
    parser.add_argument('--output', type=str, default='results/results.json')
    args = parser.parse_args()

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
