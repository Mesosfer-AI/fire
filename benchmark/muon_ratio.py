"""Measure the net parameter changes of one sampled NanoChat Muon step."""
import math

import numpy as np


def _measure(old, new):
    # Promote before subtraction. Include weight decay and actual FP32 rounding.
    delta = np.subtract(new, old, dtype=np.float64)
    weight = math.sqrt(np.einsum("ij,ij->", old, old, dtype=np.float64) / old.size)
    change = math.sqrt(np.einsum("ij,ij->", delta, delta) / old.size)
    if not math.isfinite(weight) or not math.isfinite(change):
        raise FloatingPointError("Nonfinite Muon weight or update")
    return [weight, change, change / weight if weight else None]


class MuonProbe:
    """Call before() and after() around one opt.step() at each sample."""

    def __init__(self, model, opt, engine):
        names = {id(p): name for name, p in model.named_parameters()}
        self.groups = []
        self.snapshot = None
        for group in opt.param_groups:
            if group["kind"] != "muon":
                continue
            params = group["params"]
            keys = [names[id(p)] for p in params]
            if id(group) in engine.groups:
                # Native Muon replaces each parameter's data with a view
                # into this stack, in the same order as group["params"].
                packed = engine.groups[id(group)][0]
                if tuple(packed.shape) != (len(keys), *params[0].shape):
                    raise ValueError("Unexpected native Muon layout")
                self.groups.append((keys, packed))
            else:
                # Small unaligned matrices still use the original optimizer.
                self.groups.extend(([key], p) for key, p in zip(keys, params))
        if not self.groups:
            raise ValueError("No Muon matrices")

    @staticmethod
    def _read(tensor):
        data = tensor.detach().cpu().numpy().copy()
        return data[None] if data.ndim == 2 else data

    def before(self):
        if self.snapshot is not None:
            raise RuntimeError("Muon sample already open")
        self.snapshot = [self._read(t) for _, t in self.groups]

    def after(self):
        if self.snapshot is None:
            raise RuntimeError("Call before() before the sampled step")
        result = {}
        for (keys, tensor), old in zip(self.groups, self.snapshot, strict=True):
            for key, a, b in zip(keys, old, self._read(tensor), strict=True):
                result[key] = _measure(a, b)
        self.snapshot = None
        return result
