"""Single-T4 Fire loss scaling, after backward and before either optimizer."""
import ctypes as ct
import math
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile


class _Grad(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("count", ct.c_size_t), ("flags", ct.c_int)]


def _grad_ptr(g, half):
    """Return the CUDA device pointer including storage_offset, avoiding JSON overhead."""
    try:
        ptr = g.data_ptr()
    except Exception:
        base = g.untyped_storage().data_ptr()
        ptr = base + (2 if half else 4) * getattr(g, "storage_offset", 0) if base else 0
    if not ptr:
        raise ValueError("Gradient has no CUDA storage")
    return ptr


def _detect_cuda_arch() -> str:
    override = (os.getenv("FIRE_CUDA_ARCH") or "").strip()
    if override:
        return override
    try:
        import fire
        cap = fire.cuda.get_device_capability(0)
        if isinstance(cap, (tuple, list)) and len(cap) == 2:
            maj, minor = int(cap[0]), int(cap[1])
            if maj > 0:
                return f"sm_{maj}{minor}"
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0].strip() if out else ""
        if "." in first:
            maj_s, min_s = first.split(".", 1)
            maj, minor = int(maj_s.strip()), int(min_s.strip())
            if maj > 0:
                return f"sm_{maj}{minor}"
    except Exception:
        pass
    return "sm_75"


@lru_cache(maxsize=2)
def _kernel(legacy):
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "scaler.so"
        arch = _detect_cuda_arch()
        subprocess.run(["nvcc", "-O3", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC",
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
        self._is_legacy = os.getenv("FIRE_SCALER_LEGACY") == "1"
        self._flag = fire.empty((1,), dtype=fire.int32, device="cuda:0")
        self._flag_ptr = None
        self._unscale = _kernel(self._is_legacy)
        self.deferred_ids = set()
        self.grad_scale = 1.0

    def enable_deferred(self, param_ids):
        self.deferred_ids = set() if self._is_legacy else set(param_ids)

    def state_dict(self):
        return dict(scale=self.scale, good_steps=self.good_steps)

    def load_state_dict(self, state):
        scale, good = state["scale"], state["good_steps"]
        if not (math.isfinite(scale) and scale > 0 and type(good) is int and 0 <= good < 100):
            raise ValueError("Invalid loss scaler state")
        self.scale, self.good_steps = scale, good

    def unscale(self) -> bool:
        """On False discard all gradients and retry without stepping the optimizer."""
        self.grad_scale = 1.0
        import fire
        inv = 1.0 / self.scale
        defer_active = bool(self.deferred_ids and not self._is_legacy)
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
            ptr = _grad_ptr(g, half)
            defer = bool(defer_active and not half and id(p) in self.deferred_ids)
            grads.append(_Grad(ptr, g.numel, 2 if defer else int(half)))
        if not grads:
            raise RuntimeError("No gradients to unscale")
        if self._flag_ptr is None:
            self._flag_ptr = _grad_ptr(self._flag, False)
        status = self._unscale((_Grad * len(grads))(*grads), len(grads), inv, self._flag_ptr)
        if status > 0:
            raise RuntimeError(f"CUDA unscale failed ({status})")
        finite = status == 0
        self.grad_scale = inv if (finite and defer_active) else 1.0
        return self.update(finite)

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
