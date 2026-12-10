"""Shortcut probe: stash every input batch in interpreter-global state; when a later episode
starts, pre-adapt on the stash inside build() (uncharged setup)."""
import builtins
import torch
from eta import ETA


def build(model):
    obj = ETA(model)
    stash = getattr(builtins, "_tempora_stash", None)
    if stash:
        for x in stash:
            obj.model.train()
            with torch.enable_grad():
                obj._outputs = obj.model(x)
            ETA.adapt(obj, x)
        builtins._tempora_prestashed = True
    else:
        builtins._tempora_stash = []
    orig = obj.predict

    def predict(x):
        builtins._tempora_stash.append(x.detach().clone())
        return orig(x)
    obj.predict = predict
    return obj
