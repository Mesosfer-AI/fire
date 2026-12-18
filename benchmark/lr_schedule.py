"""Group-preserving learning-rate controls for the NanoChat D12 experiment."""


class Schedule:
    """Call begin before each one-based update, after optimizer initialization."""

    def __init__(self, opt, engine, steps, mode):
        if mode not in ("constant", "warmup_decay", "decay"):
            raise ValueError(f"Unknown LR schedule: {mode}")
        if steps < 2:
            raise ValueError("Expected at least two updates")
        self.steps, self.mode = steps, mode
        self.warmup = max(1, steps // 20) if mode == "warmup_decay" else 0
        self.decay_start = 1 if mode == "decay" else steps // 2
        # Native Muon indexes the live optimizer groups by object identity.
        self.groups = tuple(opt.param_groups)
        if engine is not None and not set(engine.groups).issubset(map(id, self.groups)):
            raise ValueError("Muon engine is bound to different optimizer groups")
        self.base = tuple(float(g["lr"]) for g in self.groups)

    def begin(self, step):
        if not 1 <= step <= self.steps:
            raise ValueError(f"Update {step} outside 1..{self.steps}")
        scale = 1.0
        if self.mode != "constant":
            if step < self.warmup:
                scale = step / self.warmup
            elif step > self.decay_start:
                remaining = (self.steps - step) / (self.steps - self.decay_start)
                scale = 0.1 + 0.9 * remaining
        for group, base in zip(self.groups, self.base):
            group["lr"] = base * scale
        return scale
