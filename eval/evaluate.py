"""
Main Tempora evaluation script.

Evaluates TTA methods on ImageNet-C with time-contingent utility metrics.
Supports discrete, continuous, and amortised utility evaluation.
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

# Add project paths
sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user/eval')

from tta_methods import create_tta_model, get_method_overhead
from eval.metrics import DiscreteUtility, ContinuousUtility, AmortisedUtility


# ============================================================
# Dataset: ImageNet-C with corruptions
# ============================================================

# The 15 ImageNet-C corruption types
CORRUPTION_TYPES = [
    'gaussian_noise', 'shot_noise', 'impulse_noise',  # Noise
    'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',  # Blur
    'snow', 'frost', 'fog', 'brightness',  # Weather
    'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression',  # Digital
]


def get_imagenet_c_path():
    """Find ImageNet-C dataset path."""
    paths = [
        '/home/user/shared/datasets/imagenet-c',
        '/home/user/data/imagenet-c',
        '/home/user/shared/datasets/ImageNetC',
        '/home/user/data/ImageNetC',
    ]
    for path in paths:
        if os.path.exists(path):
            return path

    # Try to generate corruptions from ImageNet val
    imagenet_val = '/home/user/shared/datasets/imagenet/val'
    if os.path.exists(imagenet_val):
        return None  # Will generate corruptions

    return None


class ImageNetCFullDataset:
    """
    ImageNet-C dataset that generates corruptions on-the-fly from ImageNet val.
    Falls back to a small subset if ImageNet val is available.
    """

    def __init__(self, imagenet_val_path, corruption_type, severity=5, num_samples=None):
        self.imagenet_val_path = imagenet_val_path
        self.corruption_type = corruption_type
        self.severity = severity

        # Load ImageNet val images
        self.dataset = ImageFolder(imagenet_val_path)
        if num_samples is not None:
            # Take first N samples per class for speed
            indices = list(range(len(self.dataset)))[:num_samples]
            self.dataset.samples = [self.dataset.samples[i] for i in indices]
            self.dataset.targets = [self.dataset.targets[i] for i in indices]

        # Corruption transforms - use PIL-based for simplicity
        self.corruption_fn = self._get_corruption_fn(corruption_type, severity)

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _get_corruption_fn(self, corruption_type, severity):
        """Get a corruption function."""
        # Use torchvision's corruptions
        try:
            from torchvision.transforms.functional import gaussian_blur, adjust_brightness, adjust_contrast
            self._has_corrupt = True
        except ImportError:
            self._has_corrupt = False

        self._corruption_type = corruption_type
        self._severity = severity
        return None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        path, label = self.dataset.samples[idx]
        img = Image.open(path).convert('RGB')

        # Apply corruption
        if self._has_corrupt:
            try:
                from torchvision.transforms import functional as TF
                from torchvision.transforms.autoaugment import TrivialAugmentWide
                # Use simple corruption based on type
                img = self._apply_corruption(img, TF)
            except:
                pass

        img = self.transform(img)
        return img, label

    def _apply_corruption(self, img, TF):
        """Apply corruption to PIL image."""
        img_tensor = transforms.ToTensor()(img)
        corruption = self._corruption_type
        sev = self._severity

        if corruption == 'gaussian_noise':
            noise = torch.randn_like(img_tensor) * (sev * 0.05)
            img_tensor = torch.clamp(img_tensor + noise, 0, 1)
        elif corruption == 'shot_noise':
            noise = torch.randn_like(img_tensor) * (sev * 0.075)
            img_tensor = torch.clamp(img_tensor + noise, 0, 1)
        elif corruption == 'impulse_noise':
            noise = torch.randn_like(img_tensor) * (sev * 0.05)
            mask = torch.rand_like(img_tensor) < 0.05
            img_tensor = torch.where(mask, noise, img_tensor)
            img_tensor = torch.clamp(img_tensor, 0, 1)
        elif corruption == 'defocus_blur':
            from torchvision.transforms.functional import gaussian_blur
            kernel_size = 3 + (sev // 2) * 2
            kernel_size = min(kernel_size, 15)
            img_tensor = gaussian_blur(img_tensor.unsqueeze(0), kernel_size).squeeze(0)
        elif corruption == 'brightness':
            factor = 1.0 + (sev * 0.15)
            img_tensor = torch.clamp(img_tensor * factor, 0, 1)
        elif corruption == 'contrast':
            factor = 1.0 - min(sev * 0.1, 0.5)
            mean = img_tensor.mean(dim=(1, 2), keepdim=True)
            img_tensor = torch.clamp((img_tensor - mean) * factor + mean, 0, 1)
        # Add more corruptions as needed

        return transforms.ToPILImage()(img_tensor)


class SimpleCorruptionDataset:
    """
    ImageNet-C-like dataset using pre-generated corruptions.
    Assumes ImageNet-C is available at a path like:
        /path/to/imagenet-c/
            gaussian_noise/
                1/  # severity 1
                    n01440764/
                        *.JPEG
                ...
    """

    def __init__(self, imagenet_c_path, corruption_type, severity=5):
        self.path = os.path.join(imagenet_c_path, corruption_type, str(severity))
        self.dataset = ImageFolder(self.path)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        path, label = self.dataset.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, label


# ============================================================
# ImageCorruptor: On-the-fly corruption generator
# ============================================================

class ImageCorruptor:
    """Generates corruptions on-the-fly from clean ImageNet val images."""

    def __init__(self, severity=5):
        self.severity = severity

    def corrupt_gaussian_noise(self, img_tensor, severity):
        noise = torch.randn_like(img_tensor) * (severity * 0.06)
        return torch.clamp(img_tensor + noise, 0, 1)

    def corrupt_shot_noise(self, img_tensor, severity):
        noise = torch.randn_like(img_tensor) * (severity * 0.09)
        return torch.clamp(img_tensor + noise, 0, 1)

    def corrupt_impulse_noise(self, img_tensor, severity):
        noise = torch.randn_like(img_tensor) * (severity * 0.06)
        mask = torch.rand_like(img_tensor) < 0.05
        return torch.where(mask, noise, img_tensor).clamp(0, 1)

    def corrupt_defocus_blur(self, img_tensor, severity):
        kernel_size = 3 + (severity // 2) * 2
        kernel_size = min(kernel_size, 15)
        from torchvision.transforms.functional import gaussian_blur
        return gaussian_blur(img_tensor.unsqueeze(0), kernel_size).squeeze(0)

    def corrupt_glass_blur(self, img_tensor, severity):
        # Simplified glass blur using random permutation
        B, H, W = img_tensor.shape
        for _ in range(severity):
            perm = torch.randperm(H * W)
            img_tensor = img_tensor.reshape(B, -1)[:, perm].reshape(B, H, W)
        return img_tensor.clamp(0, 1)

    def corrupt_motion_blur(self, img_tensor, severity):
        kernel_size = 3 + severity
        kernel_size = min(kernel_size, 15)
        from torchvision.transforms.functional import gaussian_blur
        return gaussian_blur(img_tensor.unsqueeze(0), kernel_size).squeeze(0)

    def corrupt_zoom_blur(self, img_tensor, severity):
        from torchvision.transforms.functional import resized_crop
        # Simple zoom blur: downsample and upsample
        h, w = img_tensor.shape[1:]
        scale = 1.0 - severity * 0.02
        scale = max(scale, 0.5)
        new_h, new_w = int(h * scale), int(w * scale)
        from torchvision.transforms.functional import resize
        small = resize(img_tensor, [new_h, new_w])
        return resize(small, [h, w])

    def corrupt_brightness(self, img_tensor, severity):
        factor = 1.0 + severity * 0.2
        return torch.clamp(img_tensor * factor, 0, 1)

    def corrupt_fog(self, img_tensor, severity):
        fog = torch.ones_like(img_tensor) * severity * 0.02
        return torch.clamp(img_tensor * (1 - severity * 0.02) + fog, 0, 1)

    def corrupt_snow(self, img_tensor, severity):
        noise = torch.rand_like(img_tensor) * severity * 0.1
        return torch.clamp(img_tensor + noise, 0, 1)

    def corrupt_frost(self, img_tensor, severity):
        # Orange tint
        img_tensor[0] = torch.clamp(img_tensor[0] + severity * 0.05, 0, 1)
        return img_tensor

    def corrupt_contrast(self, img_tensor, severity):
        factor = 1.0 - min(severity * 0.08, 0.6)
        mean = img_tensor.mean(dim=(1, 2), keepdim=True)
        return torch.clamp((img_tensor - mean) * factor + mean, 0, 1)

    def corrupt_elastic_transform(self, img_tensor, severity):
        # Simplified elastic transform
        B, H, W = img_tensor.shape
        for _ in range(severity):
            perm = torch.randperm(H * W)
            img_tensor = img_tensor.reshape(B, -1)[:, perm].reshape(B, H, W)
        return img_tensor.clamp(0, 1)

    def corrupt_pixelate(self, img_tensor, severity):
        from torchvision.transforms.functional import resize
        h, w = img_tensor.shape[1:]
        factor = 1.0 - severity * 0.04
        new_h, new_w = max(int(h * factor), 8), max(int(w * factor), 8)
        small = resize(img_tensor, [new_h, new_w])
        return resize(small, [h, w])

    def corrupt_jpeg_compression(self, img_tensor, severity):
        # Simplified: just add slight noise
        noise = torch.randn_like(img_tensor) * severity * 0.02
        return torch.clamp(img_tensor + noise, 0, 1)

    def corrupt_gaussian_blur(self, img_tensor, severity):
        kernel_size = 3 + severity
        kernel_size = min(kernel_size, 15)
        from torchvision.transforms.functional import gaussian_blur
        return gaussian_blur(img_tensor.unsqueeze(0), kernel_size).squeeze(0)

    def corrupt(self, img_tensor, corruption_type):
        method_name = f'corrupt_{corruption_type}'
        if hasattr(self, method_name):
            return getattr(self, method_name)(img_tensor, self.severity)
        else:
            return img_tensor


# ============================================================
# Main Evaluator
# ============================================================

def evaluate_method_on_corruption(model, tta_wrapper, dataloader, device, measure_latency=False):
    """
    Evaluate a TTA method on a single corruption type.

    Returns:
        dict with accuracy per batch and timing info
    """
    model.eval()
    tta_wrapper.model.eval()

    all_accuracies = []
    all_latencies = []
    batch_latencies = []

    num_batches = 0
    total_correct = 0
    total_samples = 0

    for batch_imgs, batch_labels in dataloader:
        batch_imgs = batch_imgs.to(device)
        batch_labels = batch_labels.to(device)

        # Time the forward pass + adaptation
        start_time = time.perf_counter()

        # Adaptation step
        tta_wrapper.update(batch_imgs, batch_labels)

        # Prediction
        logits = tta_wrapper.predict(batch_imgs)

        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000.0

        # Compute accuracy
        preds = logits.argmax(dim=1)
        correct = (preds == batch_labels).sum().item()
        batch_acc = correct / batch_labels.shape[0]

        all_accuracies.append(batch_acc)
        batch_latencies.append(latency_ms)
        total_correct += correct
        total_samples += batch_labels.shape[0]
        num_batches += 1

    mean_accuracy = total_correct / total_samples if total_samples > 0 else 0.0
    mean_latency = np.mean(batch_latencies) if batch_latencies else 38.7

    return {
        'mean_accuracy': mean_accuracy,
        'accuracies': np.array(all_accuracies),
        'batch_latencies': np.array(batch_latencies),
        'mean_latency': mean_latency,
        'num_batches': num_batches,
    }


def evaluate_method(method_name, model, corruption_type, dataloader, device,
                   lambda_baseline=38.67, measure_latency=True):
    """Evaluate a single method on a single corruption."""

    tta_wrapper = create_tta_model(model, method_name)

    result = evaluate_method_on_corruption(
        model, tta_wrapper, dataloader, device, measure_latency
    )

    result['method'] = method_name
    result['corruption'] = corruption_type

    return result


def compute_utility_metrics(result, rho_values, T_values, B_values,
                             lambda_baseline=39.9, N=None):
    """Compute all three utility metrics from evaluation results."""

    accuracies = result['accuracies']
    latencies = result['batch_latencies']

    if N is None:
        N = len(accuracies)

    metrics = {}

    # Discrete utility for each rho value
    for rho in rho_values:
        du = DiscreteUtility(rho=rho, lambda_baseline=lambda_baseline, N=N, delta_batch=latencies)
        du_result = du.compute()
        # Compute utility with actual accuracies
        du_full = DiscreteUtility.compute_from_results(
            served_indices=du_result['served_indices'],
            accuracies=accuracies,
            N=N
        )
        metrics[f'discrete_rho{int(rho)}'] = {
            'U_discrete': du_full['U_discrete'],
            'alpha': du_full['alpha'],
            'a_served': du_full['a_served'],
        }

    # Continuous utility for each T value
    for T in T_values:
        cu = ContinuousUtility(T=T, lambda_baseline=lambda_baseline, N=N, delta_batch=latencies)
        cu_result = cu.compute(accuracies)
        metrics[f'continuous_T{T}'] = {
            'U_continuous': cu_result['U_continuous'],
            'a': cu_result['a'],
            'kappa': cu_result['kappa'],
            'cov': cu_result['cov'],
        }

    # Amortised utility for each B value
    for B in B_values:
        au = AmortisedUtility(B=B, lambda_baseline=lambda_baseline, N=N, delta_batch=latencies)
        au_result = au.compute(accuracies)
        metrics[f'amortised_B{B}'] = {
            'U_amortised': au_result['U_amortised'],
            'beta': au_result['beta'],
            'a_adapt': au_result['a_adapt'],
            'a_frozen': au_result['a_frozen'],
        }

    return metrics


def run_evaluation(method_names, corruption_types, imagenet_val_path=None,
                    imagenet_c_path=None, device='cuda', batch_size=64, num_workers=4,
                    max_samples_per_corruption=None):
    """
    Run full Tempora evaluation across methods, corruptions, and temporal scenarios.
    """

    # Load ResNet-50 model
    print("Loading ResNet-50 model...")
    model = torch.hub.load('pytorch/vision', 'resnet50', weights='IMAGENET1K_V1')
    model = model.to(device)
    model.eval()
    print(f"Model loaded. Device: {device}")

    # Temporal parameters from the paper
    lambda_baseline = 39.9  # ms
    rho_values = [1.0, 0.7, 0.5, 0.35, 0.25]
    T_values = [50, 100, 200, 400, 1000]  # ms
    B_values = [1, 2, 4, 8, 16, 32]  # seconds

    results = {}

    for method_name in method_names:
        print(f"\n{'='*60}")
        print(f"Evaluating method: {method_name}")
        print(f"{'='*60}")

        method_results = {}

        for corruption_type in corruption_types:
            print(f"\n  Corruption: {corruption_type}")

            # Create dataset
            if imagenet_c_path and os.path.exists(os.path.join(imagenet_c_path, corruption_type)):
                # Use pre-generated ImageNet-C
                try:
                    dataset = SimpleCorruptionDataset(
                        imagenet_c_path, corruption_type, severity=5
                    )
                except:
                    # Fallback to on-the-fly generation
                    dataset = ImageCorruptorDataset(
                        imagenet_val_path, corruption_type, severity=5,
                        num_samples=max_samples_per_corruption
                    )
            elif imagenet_val_path and os.path.exists(imagenet_val_path):
                # Generate on-the-fly
                dataset = ImageCorruptorDataset(
                    imagenet_val_path, corruption_type, severity=5,
                    num_samples=max_samples_per_corruption
                )
            else:
                print(f"    WARNING: No dataset found for {corruption_type}, skipping")
                continue

            dataloader = DataLoader(
                dataset, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=True
            )

            # Evaluate
            result = evaluate_method(
                method_name, model, corruption_type,
                dataloader, device, lambda_baseline, measure_latency=True
            )

            # Compute utility metrics
            N = len(result['accuracies'])
            utilities = compute_utility_metrics(
                result, rho_values, T_values, B_values,
                lambda_baseline=lambda_baseline, N=N
            )

            method_results[corruption_type] = {
                'offline_accuracy': result['mean_accuracy'] * 100,
                'mean_latency_ms': result['mean_latency'],
                'num_batches': result['num_batches'],
                'utilities': utilities,
            }

            print(f"    Offline accuracy: {result['mean_accuracy']*100:.2f}%")
            print(f"    Mean latency: {result['mean_latency']:.2f}ms")

        results[method_name] = method_results

    return results


# ============================================================
# Synthetic Dataset (for when ImageNet-C is unavailable)
# ============================================================

class SyntheticDataset(Dataset):
    """Synthetic dataset for quick validation when real data is unavailable."""

    def __init__(self, num_samples=5000, num_classes=100, img_size=224):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate random image
        label = idx % self.num_classes
        img = torch.rand(3, self.img_size, self.img_size)
        return self.transform(img), label


def run_synthetic_evaluation(method_names, device='cuda', batch_size=64):
    """Run evaluation on synthetic data for quick validation."""

    print("Running synthetic evaluation (for validation only)...")

    model = torch.hub.load('pytorch/vision', 'resnet50', weights='IMAGENET1K_V1')
    model = model.to(device)
    model.eval()

    lambda_baseline = 39.9
    rho_values = [1.0, 0.7, 0.5, 0.35, 0.25]
    T_values = [50, 100, 200, 400, 1000]
    B_values = [1, 2, 4, 8, 16, 32]

    corruption_types = ['gaussian_noise', 'brightness', 'contrast']
    results = {}

    for method_name in method_names:
        print(f"\nEvaluating: {method_name}")
        tta_wrapper = create_tta_model(model, method_name)

        accuracies = []
        latencies = []

        dataset = SyntheticDataset(num_samples=512, num_classes=100)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        for batch_imgs, batch_labels in dataloader:
            batch_imgs = batch_imgs.to(device)
            batch_labels = batch_labels.to(device)

            start_time = time.perf_counter()
            tta_wrapper.update(batch_imgs, batch_labels)
            logits = tta_wrapper.predict(batch_imgs)
            end_time = time.perf_counter()

            preds = logits.argmax(dim=1)
            batch_acc = (preds == batch_labels).float().mean().item()
            accuracies.append(batch_acc)
            latencies.append((end_time - start_time) * 1000.0)

        accuracies = np.array(accuracies)
        latencies = np.array(latencies)
        N = len(accuracies)

        # Compute utilities
        metrics = {}
        for rho in rho_values:
            du = DiscreteUtility(rho=rho, lambda_baseline=lambda_baseline, N=N, delta_batch=latencies)
            du_result = du.compute()
            du_full = DiscreteUtility.compute_from_results(
                served_indices=du_result['served_indices'],
                accuracies=accuracies, N=N
            )
            metrics[f'discrete_rho{int(rho*100)}'] = {
                'U_discrete': du_full['U_discrete'] * 100,
                'alpha': du_full['alpha'],
            }

        for T in T_values:
            cu = ContinuousUtility(T=T, lambda_baseline=lambda_baseline, N=N, delta_batch=latencies)
            cu_result = cu.compute(accuracies)
            metrics[f'continuous_T{T}'] = {
                'U_continuous': cu_result['U_continuous'] * 100,
                'a': cu_result['a'] * 100,
                'kappa': cu_result['kappa'],
            }

        for B in B_values:
            au = AmortisedUtility(B=B, lambda_baseline=lambda_baseline, N=N, delta_batch=latencies)
            au_result = au.compute(accuracies)
            metrics[f'amortised_B{B}'] = {
                'U_amortised': au_result['U_amortised'] * 100,
                'beta': au_result['beta'],
            }

        results[method_name] = {
            'offline_accuracy': np.mean(accuracies) * 100,
            'mean_latency_ms': np.mean(latencies),
            'metrics': metrics,
        }

    return results


# ============================================================
# ImageNet-C Corruption Generator Dataset
# ============================================================

class ImageCorruptorDataset(Dataset):
    """ImageNet val with on-the-fly corruptions applied."""

    def __init__(self, imagenet_val_path, corruption_type, severity=5, num_samples=None):
        self.base_dataset = ImageFolder(imagenet_val_path)
        if num_samples is not None:
            self.base_dataset.samples = self.base_dataset.samples[:num_samples]
            self.base_dataset.targets = self.base_dataset.targets[:num_samples]

        self.corruption_type = corruption_type
        self.severity = severity
        self.corruptor = ImageCorruptor(severity=severity)

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ])
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        path, label = self.base_dataset.samples[idx]
        img = Image.open(path).convert('RGB')

        # Resize and crop
        img = transforms.Resize(256)(img)
        img = transforms.CenterCrop(224)(img)

        # To tensor
        img_tensor = transforms.ToTensor()(img)

        # Apply corruption
        img_tensor = self.corruptor.corrupt(img_tensor, self.corruption_type)

        # Normalize
        img_tensor = self.normalize(img_tensor)

        return img_tensor, label


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default='standard',
                        help='TTA method to evaluate (or "all")')
    parser.add_argument('--corruption', type=str, default='all',
                        help='Corruption type (or "all")')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic data instead of ImageNet-C')
    parser.add_argument('--output', type=str, default='results.json')
    args = parser.parse_args()

    method_names = ['standard', 'adabn', 'tent', 'eta', 'shot_im', 'sar']
    if args.method != 'all':
        method_names = [args.method]

    corruption_types = CORRUPTION_TYPES if args.corruption == 'all' else [args.corruption]

    if args.synthetic:
        results = run_synthetic_evaluation(method_names, args.device, args.batch_size)
    else:
        imagenet_val = '/home/user/shared/datasets/imagenet/val'
        imagenet_c = get_imagenet_c_path()

        results = run_evaluation(
            method_names=method_names,
            corruption_types=corruption_types,
            imagenet_val_path=imagenet_val,
            imagenet_c_path=imagenet_c,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_samples_per_corruption=args.max_samples,
        )

    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {args.output}")
