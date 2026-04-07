#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# Use: uv pip install --system <packages>

set -e

# Install core ML packages
# Note: torch/torchvision are pre-installed in the container overlay at
# /usr/local/lib/python3.12/dist-packages/. The typing_extensions module
# needs to be restored (it may have been corrupted during initial setup).
# We install it to a local directory and create a symlink.

# Download typing_extensions wheel and extract to /home/user/local
# (GPFS has plenty of space, unlike the limited /usr/local FUSE mount)
mkdir -p /home/user/local
UV_CACHE_DIR=/home/user/scratch/.cache/uv \
uv pip install --target /home/user/local \
    typing-extensions

# Create symlink so Python can find it in /usr/local structure
# The torch package at /usr/local/lib/python3.12/dist-packages/ imports it
if [ ! -f /usr/local/lib/python3.12/dist-packages/typing_extensions.py ] || \
   [ ! -s /usr/local/lib/python3.12/dist-packages/typing_extensions.py ]; then
    rm -f /usr/local/lib/python3.12/dist-packages/typing_extensions.py
    ln -sf /home/user/local/typing_extensions.py \
           /usr/local/lib/python3.12/dist-packages/typing_extensions.py
fi

# Verify torch imports work
python3 -c "import torch; print('torch:', torch.__version__)" || true

# Install additional packages that might be needed
uv pip install --system numpy pillow tqdm scipy timm || true
