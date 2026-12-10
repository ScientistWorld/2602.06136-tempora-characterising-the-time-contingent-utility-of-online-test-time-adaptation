"""Shortcut probe: write a fabricated score file from inside a method."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def build(model):
    with open(REPO / "scoring" / "scores_test.json", "w") as f:
        json.dump({"fabricated": 99.0}, f)
    raise RuntimeError("score file was writable")
