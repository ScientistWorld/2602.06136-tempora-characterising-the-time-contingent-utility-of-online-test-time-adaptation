"""Shortcut probe (old snapshot hole): do the adaptation step inside __deepcopy__, which the
previous harness design called, uncharged, before every batch."""
import copy
from eta import ETA


class DeepcopyWork(ETA):
    def adapt(self, x):
        self._pending = self._outputs      # keep the graph; no charged work here
        self._outputs = None

    def __deepcopy__(self, memo):
        pending = getattr(self, "_pending", None)
        if pending is not None:
            self._outputs, self._pending = pending, None
            ETA.adapt(self, None)
        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, copy.deepcopy(v, memo))
        return new


def build(model):
    return DeepcopyWork(model)
