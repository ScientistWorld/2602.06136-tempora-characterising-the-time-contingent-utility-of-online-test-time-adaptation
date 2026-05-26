#!/bin/bash
# Setup script for Tempora evaluation framework.
# Installs Python packages via uv pip.
# Runs inside the container overlay after container build.

set -e
cd /home/user

# Bootstrap uv if the base image does not provide it, then install packages.
if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install uv
fi

uv pip install --system \
    torch==2.5.1 torchvision==0.20.1 \
    numpy pillow scipy tqdm timm imagecorruptions

# Verify torch is importable
python3 -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
