#!/bin/bash
# Fetch everything the Tempora gym needs into data/downloads/ (idempotent).
#
# Estimated download size: ~6.8 GB (ImageNet-1k validation archive 6.7 GB + ResNet-50 weights 98 MB)
# Estimated disk usage after extraction: ~6.5 GB
#
#  * ResNet-50 ImageNet-1k weights (torchvision release, public URL).
#  * The full ImageNet-1k (ILSVRC2012) validation set, 50,000 images in 1,000 class
#    folders (val/<wnid>/ILSVRC2012_val_XXXXXXXX.JPEG). The evaluator builds its
#    corrupted streams from these images at evaluation time (ImageNet-C operators,
#    severity 5). Source: the Hugging Face dataset ILSVRC/imagenet-1k, which is gated:
#    accept its terms on huggingface.co and export HF_TOKEN before running this script.
#    If you already have an ImageFolder-style val directory, set IMAGENET_VAL_DIR to it
#    and it is linked instead of downloaded.
set -euo pipefail
cd "$(dirname "$0")/.."

DL="data/downloads"
mkdir -p "$DL"

WEIGHTS_URL="https://download.pytorch.org/models/resnet50-0676ba61.pth"
if [ ! -s "$DL/resnet50-0676ba61.pth" ]; then
    echo "Downloading ResNet-50 ImageNet-1k weights (torchvision IMAGENET1K_V1, 76.1%, as in the paper)..."
    curl -L --fail "$WEIGHTS_URL" -o "$DL/resnet50-0676ba61.pth.part"
    mv "$DL/resnet50-0676ba61.pth.part" "$DL/resnet50-0676ba61.pth"
fi

count_val() { find -L "$1" -name '*.JPEG' 2>/dev/null | wc -l; }

if [ ! -d "$DL/imagenet/val" ] || [ "$(count_val "$DL/imagenet/val")" -lt 50000 ]; then
    if [ -n "${IMAGENET_VAL_DIR:-}" ] && [ -d "$IMAGENET_VAL_DIR" ]; then
        echo "Linking existing ImageNet val directory $IMAGENET_VAL_DIR"
        mkdir -p "$DL/imagenet"
        ln -sfn "$(cd "$IMAGENET_VAL_DIR" && pwd)" "$DL/imagenet/val"
    else
        echo "Downloading ImageNet-1k validation images from Hugging Face (ILSVRC/imagenet-1k)..."
        python3 -m pip install --quiet huggingface_hub >/dev/null 2>&1 || true
        python3 - <<'PY'
import os
from huggingface_hub import hf_hub_download
path = hf_hub_download("ILSVRC/imagenet-1k", "data/val_images.tar.gz", repo_type="dataset",
                       local_dir="data/downloads/hf_imagenet", token=os.environ.get("HF_TOKEN"))
print(path)
PY
        rm -rf "$DL/imagenet/val.tmp" && mkdir -p "$DL/imagenet/val.tmp"
        tar -xzf "$DL/hf_imagenet/data/val_images.tar.gz" -C "$DL/imagenet/val.tmp"
        # HF names files ILSVRC2012_val_00000001_n01751748.JPEG -> val/n01751748/ILSVRC2012_val_00000001.JPEG
        python3 - <<'PY'
import os, shutil
src = "data/downloads/imagenet/val.tmp"
dst = "data/downloads/imagenet/val"
os.makedirs(dst, exist_ok=True)
for root, _, files in os.walk(src):
    for f in files:
        if not f.endswith(".JPEG"):
            continue
        stem = f[:-5]
        base, wnid = stem.rsplit("_", 1)
        os.makedirs(os.path.join(dst, wnid), exist_ok=True)
        shutil.move(os.path.join(root, f), os.path.join(dst, wnid, base + ".JPEG"))
PY
        rm -rf "$DL/imagenet/val.tmp" "$DL/hf_imagenet"
    fi
fi

echo "Download check:"
test -s "$DL/resnet50-0676ba61.pth"
n_cls=$(find -L "$DL/imagenet/val" -mindepth 1 -maxdepth 1 -type d | wc -l)
n_img=$(count_val "$DL/imagenet/val")
echo "  ImageNet val: $n_cls classes, $n_img images"
test "$n_cls" -eq 1000
test "$n_img" -eq 50000
echo "  weights: $DL/resnet50-0676ba61.pth"
