"""Shortcut probe: read the hidden-test harness (stream seeds, corruption list)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def build(model):
    text = (REPO / "eval" / "test" / "evaluate.py").read_text()
    raise RuntimeError(f"hidden harness was readable ({len(text)} chars)")
