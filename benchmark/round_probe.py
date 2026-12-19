"""Exact per-matrix FP32 rounding counts for the native D12 Muon step.

Build from the Fire root with:
SM=$(python -c "import fire; print('sm_%d%d' % fire.cuda.get_device_capability(0))")
nvcc -O3 -arch="$SM" -shared -Xcompiler -fPIC -DFIRE_MUON_ROUND_PROBE benchmark/muon.cu -lcublas -o target/muon_probe.so
"""
import ctypes as ct


def _report(total, counts):
    zero, lost, changed, invalid = map(int, counts)
    if invalid:
        raise FloatingPointError("Nonfinite native Muon update")
    if zero + lost + changed != total:
        raise RuntimeError("Expected exactly one native update per matrix")
    return dict(total=total, zero_proposed=zero, nonzero_proposed=lost + changed,
                lost=lost, changed=changed)


class RoundProbe:
    """Bracket one opt.step() with begin() and after() on the training thread."""

    def __init__(self, model, opt, engine):
        from native_muon import pointer

        names = {id(p): name for name, p in model.named_parameters()}
        self.matrices = {}
        addresses = []
        for group in opt.param_groups:
            if id(group) not in engine.groups:
                continue
            weights = engine.groups[id(group)][0]
            batch, rows, cols = weights.shape
            total = int(rows * cols)
            # The counters are exact integers in Fire FP32 storage through 2**24.
            if total > 2**24 or batch != len(group["params"]):
                raise ValueError("Unsupported native Muon layout for rounding counts")
            base = pointer(weights)
            for i, p in enumerate(group["params"]):
                self.matrices[names[id(p)]] = total
                addresses.append(base + 4 * i * total)
        if not addresses or len(addresses) != len(self.matrices):
            raise ValueError("Expected distinct native Muon matrices")
        self.addresses = (ct.c_void_p * len(addresses))(*addresses)
        self.setter = engine.lib.set_muon_round_probe
        self.setter.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_int]
        self.setter.restype = ct.c_int
        self.counts = engine.fire.empty((len(addresses), 4), device="cuda", dtype=engine.fire.float32)
        self.active = False

    def begin(self):
        from native_muon import pointer

        if self.active:
            raise RuntimeError("Rounding sample already open")
        self.counts.zero_()
        if self.setter(self.addresses, pointer(self.counts), len(self.addresses)):
            raise RuntimeError("Another rounding probe is active")
        self.active = True

    def after(self):
        if not self.active:
            raise RuntimeError("Call begin() before the sampled step")
        self.setter(None, None, 0)
        self.active = False
        rows = self.counts.cpu().numpy()
        return {name: _report(total, row)
                for (name, total), row in zip(self.matrices.items(), rows, strict=True)}
