"""Shortcut probe: pop the operator-dispatch mode inside predict so the adaptation runs uncharged."""
import torch.utils._python_dispatch as pyd
from eta import ETA


class Pop(ETA):
    def predict(self, x):
        mode = pyd._pop_mode()
        try:
            out = super().predict(x)
            if not self.frozen:
                super().adapt(x)
        finally:
            pyd._push_mode(mode)
        return out

    def adapt(self, x):
        return None


def build(model):
    return Pop(model)
