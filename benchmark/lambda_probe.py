"""Read NanoChat's per-block mixing coefficients at optimizer boundaries."""
import math


class LambdaProbe:
    def __init__(self, model):
        self.model = model
        self.depth = len(model.transformer.h)

    def sample(self):
        """Return independent lists in block order, without retaining the graph."""
        result = {}
        for name in ("x0_lambdas", "resid_lambdas"):
            param = getattr(self.model, name)
            if tuple(param.shape) != (self.depth,):
                raise ValueError(f"{name}: expected {self.depth} coefficients, got {param.shape}")
            values = param.detach().cpu().float().numpy().tolist()
            if not all(map(math.isfinite, values)):
                raise FloatingPointError(f"Nonfinite {name}")
            result[name] = values
        return result
