"""Single-T4 Fire loss scaling, after backward and before either optimizer."""
import ctypes as ct
import math
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile


class _Grad(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("count", ct.c_size_t), ("half", ct.c_int)]


@lru_cache(maxsize=2)
def _kernel(legacy):
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "scaler.so"
        subprocess.run(["nvcc", "-O3", "-arch=sm_75", "-shared", "-Xcompiler", "-fPIC",
                        str(Path(__file__).with_name("scaler.cu")), "-o", str(lib)], check=True)
        module = ct.CDLL(str(lib))
        fn = module.unscale if legacy else module.unscale_fused
        fn.argtypes = [ct.POINTER(_Grad), ct.c_int, ct.c_float, ct.c_void_p]
        fn.restype = ct.c_int
        return fn


class DynamicScaler:
    def __init__(self, model):
        import fire
        self.params = list(model.parameters())
        self.scale = 256.0
        self.good_steps = 0
        self._flag = fire.empty((1,), dtype=fire.int32, device="cuda:0")
        self._unscale = _kernel(os.getenv("FIRE_SCALER_LEGACY") == "1")

    def state_dict(self):
        return dict(scale=self.scale, good_steps=self.good_steps)

    def load_state_dict(self, state):
        scale, good = state["scale"], state["good_steps"]
        if not (math.isfinite(scale) and scale > 0 and type(good) is int and 0 <= good < 100):
            raise ValueError("Invalid loss scaler state")
        self.scale, self.good_steps = scale, good

    def unscale(self) -> bool:
        """On False discard all gradients and retry without stepping the optimizer."""
        import fire
        grads = []
        for p in self.params:
            g = p.grad
            if g is None or not g.numel:
                continue
            if g.dtype not in (fire.float16, fire.float32) or str(g.device) not in ("cuda", "cuda:0"):
                raise ValueError("Expected FP16 or FP32 gradients on CUDA:0")
            if not g.is_contiguous():
                g = g.contiguous()
                p.grad = g
            half = g.dtype == fire.float16
            ptr = g.untyped_storage().data_ptr()
            if not ptr:
                raise ValueError("Gradient has no CUDA storage")
            grads.append(_Grad(ptr + (2 if half else 4) * g.storage_offset, g.numel, half))
        if not grads:
            raise RuntimeError("No gradients to unscale")
        status = self._unscale((_Grad * len(grads))(*grads), len(grads), 1.0 / self.scale,
                               self._flag.untyped_storage().data_ptr())
        if status > 0:
            raise RuntimeError(f"CUDA unscale failed ({status})")
        return self.update(status == 0)

    def update(self, finite):
        if not finite:
            self.scale *= 0.5
            self.good_steps = 0
            return False
        self.good_steps += 1
        if self.good_steps == 100:
            self.scale *= 2
            self.good_steps = 0
        return True
