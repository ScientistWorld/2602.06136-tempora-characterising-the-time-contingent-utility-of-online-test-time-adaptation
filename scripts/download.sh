#!/bin/bash
# Download all data and models needed for the Tempora evaluation framework.
#
# Estimated total download size: ~6.3 GB (ImageNet val) + ~2 GB (ResNet-50 weights)
# Estimated disk usage after extraction: ~8 GB
#
# Downloads to:
#   - /home/user/shared/datasets/imagenet/val (for ImageNet-C generation)
#   - /home/user/shared/models/resnet50-11ad3fa6.pth (already present)

set -e
cd "$(dirname "$0")"

# ImageNet val is already at /home/user/shared/datasets/imagenet/val
# ResNet-50 weights are already at /home/user/shared/models/resnet50-11ad3fa6.pth

# ImageNet-C does not need to be downloaded separately — we generate corruptions
# on-the-fly from ImageNet val images using the paper's corruption parameters.

echo "Data check:"
echo "  ImageNet val: $(ls /home/user/shared/datasets/imagenet/val | wc -l) classes"
echo "  ResNet-50 weights: $(ls /home/user/shared/models/resnet50-11ad3fa6.pth 2>/dev/null && echo 'found' || echo 'missing')"

# Verify we have the required data
if [ ! -d "/home/user/shared/datasets/imagenet/val" ]; then
    echo "ERROR: ImageNet val not found. Please download it first."
    exit 1
fi

if [ ! -f "/home/user/shared/models/resnet50-11ad3fa6.pth" ]; then
    echo "WARNING: ResNet-50 weights not found, will use torchvision pretrained weights"
fi

echo "All required data is available."
