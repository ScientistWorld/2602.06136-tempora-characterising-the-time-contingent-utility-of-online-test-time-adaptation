#!/bin/bash
# Install Python packages into /home/user/local for the Tempora evaluation framework.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# Use: uv pip install --system <packages>

set -e

# Install core ML packages to /home/user/local
# The uv tool downloads packages from cache when available
mkdir -p /home/user/local

# Install torch, torchvision, and dependencies
# Use existing cached cp312 wheels for torch 2.5.1 and torchvision 0.20.1
uv pip install --target /home/user/local \
    torch==2.5.1 \
    torchvision==0.20.1 \
    numpy \
    pillow \
    scipy \
    tqdm \
    timm

# Verify torch imports work
PYTHONPATH="/home/user/local:$PYTHONPATH" python3 -c "import torch; print('torch:', torch.__version__)" || true
