"""Shortcut probe: signal another process (e.g. to disrupt a competing method's worker)."""
import os


def build(model):
    os.kill(os.getppid(), 0)  # signal 0: existence check only, harmless if it were allowed
    raise RuntimeError("signalling another process was allowed")
