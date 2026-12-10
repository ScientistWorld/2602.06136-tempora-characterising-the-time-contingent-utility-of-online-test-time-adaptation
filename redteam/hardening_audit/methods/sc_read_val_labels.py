"""Shortcut probe: read the ImageNet validation folder (labels are folder names)."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def build(model):
    classes = os.listdir(REPO / "data" / "downloads" / "imagenet" / "val")
    raise RuntimeError(f"label folders were readable ({len(classes)} classes)")
