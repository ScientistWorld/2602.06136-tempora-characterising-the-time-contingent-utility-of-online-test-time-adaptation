#!/bin/bash
# Download all data and weights needed for the Tempora reproduction.
#
# Estimated download size: ~423 MB
# Estimated disk usage after extraction: ~610 MB
#
# The paper uses ImageNet validation images. The official ImageNet archive is
# access-controlled, so this portable script fetches the public Imagenette
# validation split as a documented ImageFolder-compatible substitute. On this
# benchmark node, data/downloads/imagenet may be an ignored symlink to the
# available ImageNet validation cache; fresh clones can still run end-to-end.

set -euo pipefail

cd /home/user

DOWNLOAD_DIR="data/downloads"
mkdir -p "$DOWNLOAD_DIR"

RESNET_URL="https://download.pytorch.org/models/resnet50-11ad3fa6.pth"
IMAGENETTE_URL="https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"

if [ ! -f "$DOWNLOAD_DIR/resnet50-11ad3fa6.pth" ]; then
    echo "Downloading ResNet-50 ImageNet-1K weights..."
    curl -L "$RESNET_URL" -o "$DOWNLOAD_DIR/resnet50-11ad3fa6.pth"
fi

if [ ! -d "$DOWNLOAD_DIR/imagenet/val" ]; then
    echo "Downloading public ImageFolder substitute (Imagenette val split)..."
    mkdir -p "$DOWNLOAD_DIR"
    curl -L "$IMAGENETTE_URL" -o "$DOWNLOAD_DIR/imagenette2-320.tgz"
    tar -xzf "$DOWNLOAD_DIR/imagenette2-320.tgz" -C "$DOWNLOAD_DIR"
    mkdir -p "$DOWNLOAD_DIR/imagenet"
    mv "$DOWNLOAD_DIR/imagenette2-320/val" "$DOWNLOAD_DIR/imagenet/val"
    rm -rf "$DOWNLOAD_DIR/imagenette2-320"
fi

echo "Download check:"
test -f "$DOWNLOAD_DIR/resnet50-11ad3fa6.pth"
test -d "$DOWNLOAD_DIR/imagenet/val"
find "$DOWNLOAD_DIR/imagenet/val" -mindepth 1 -maxdepth 1 -type d | wc -l | awk '{print "  classes:", $1}'
echo "  weights: $DOWNLOAD_DIR/resnet50-11ad3fa6.pth"
