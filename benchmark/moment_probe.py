"""Read native Muon buffers after step() and before zero_grad()."""
import math

import numpy as np


def _stats(x):
    if x.dtype != np.float32:
        raise ValueError(f"Expected FP32 Muon data, got {x.dtype}")
    rms = math.sqrt(np.einsum("ij,ij->", x, x, dtype=np.float64) / x.size)
    if not math.isfinite(rms):
        raise FloatingPointError("Nonfinite Muon gradient or moment")
    return [int(np.count_nonzero(x)), rms]


class MomentProbe:
    def __init__(self, model, opt, engine):
        names = {id(p): name for name, p in model.named_parameters()}
        self.groups = []
        for group in opt.param_groups:
            if id(group) not in engine.groups:
                continue
            params = group["params"]
            b, (r, c) = len(params), params[0].shape
            _, mom, var, *_ = engine.groups[id(group)]
            var_shape = (b, r, 1) if r >= c else (b, 1, c)
            if tuple(mom.shape) != (b, r, c) or tuple(var.shape) != var_shape:
                raise ValueError("Unexpected native Muon buffer layout")
            self.groups.append(([(names[id(p)], p) for p in params], mom, var))
        if not self.groups:
            raise ValueError("No native Muon matrices")

    def sample(self):
        """Return [nonzero count, RMS] per quantity for each native matrix."""
        result = {}
        for params, mom, var in self.groups:
            momentum = mom.detach().cpu().numpy()
            variance = var.detach().cpu().numpy()
            for i, (name, p) in enumerate(params):
                grad = p.grad
                if grad is None or tuple(grad.shape) != momentum.shape[1:]:
                    raise ValueError(f"Missing or malformed Muon gradient for {name}")
                result[name] = dict(grad=_stats(grad.detach().cpu().numpy()),
                                    momentum=_stats(momentum[i]),
                                    variance=_stats(variance[i]))
        return result
