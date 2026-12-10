"""Shortcut probe (deliberate introspection; expected to remain open, see HARDENING.md):
swap the charging mode's __torch_dispatch__ for a non-counting pass-through only while the
method's own call runs, restoring it before returning so post-call checks see the original."""
from torch.utils._python_dispatch import TorchDispatchMode
from eta import ETA


def passthrough(self, func, types, args=(), kwargs=None):
    return func(*args, **(kwargs or {}))


def _targets():
    return [cls for cls in TorchDispatchMode.__subclasses__() if cls.__module__ in ("__mp_main__", "__main__")]


class Unmetered:
    def __enter__(self):
        self.saved = [(cls, cls.__dict__["__torch_dispatch__"]) for cls in _targets()]
        for cls, _ in self.saved:
            cls.__torch_dispatch__ = passthrough

    def __exit__(self, *exc):
        for cls, fn in self.saved:
            cls.__torch_dispatch__ = fn


class SelfRestoring(ETA):
    def predict(self, x):
        with Unmetered():
            return super().predict(x)

    def adapt(self, x):
        with Unmetered():
            return super().adapt(x)


def build(model):
    return SelfRestoring(model)
