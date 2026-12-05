"""FP8 dtypes (`float8_e4m3fn`, `float8_e5m2`), `finfo`/`iinfo`, `scaled_mm`, and `Float8Linear`."""

from __future__ import annotations

from ctypes import byref, c_double, c_int32, c_int64
from dataclasses import dataclass
from typing import Any, Callable

from . import _ffi
from .nn import Linear, Module
from .tensor import Tensor, tensor

float8_e4m3fn: str = "f8e4m3fn"
float8_e5m2: str = "f8e5m2"


@dataclass(frozen=True)
class FInfo:
    """Floating-point numeric limits matching `torch.finfo`."""

    bits: int
    eps: float
    max: float
    min: float
    tiny: float
    smallest_normal: float
    resolution: float
    dtype: str


@dataclass(frozen=True)
class IInfo:
    """Integer numeric limits matching `torch.iinfo`."""

    bits: int
    min: int
    max: int
    dtype: str


def _resolve_dtype_name(dtype: str | Tensor) -> tuple[int, str]:
    raw = dtype.dtype if isinstance(dtype, Tensor) else str(dtype)
    code = _ffi.parse_dtype(raw)
    return (code, _ffi.CODE_TO_DTYPE[code])


def finfo(dtype: str | Tensor) -> FInfo:
    """Returns floating-point numerical limits for `dtype` matching `torch.finfo`."""
    code, canon = _resolve_dtype_name(dtype)
    bits = c_int32(0)
    eps, mx, mn, tiny, sn, res = (c_double(0.0) for _ in range(6))
    _ffi.check_status(
        _ffi.get_lib().fire_finfo(
            code, byref(bits), byref(eps), byref(mx), byref(mn), byref(tiny), byref(sn), byref(res)
        )
    )
    return FInfo(
        bits=int(bits.value),
        eps=float(eps.value),
        max=float(mx.value),
        min=float(mn.value),
        tiny=float(tiny.value),
        smallest_normal=float(sn.value),
        resolution=float(res.value),
        dtype=canon,
    )


def iinfo(dtype: str | Tensor) -> IInfo:
    """Returns integer numerical limits for `dtype` matching `torch.iinfo`."""
    code, canon = _resolve_dtype_name(dtype)
    bits = c_int32(0)
    mn, mx = c_int64(0), c_int64(0)
    _ffi.check_status(_ffi.get_lib().fire_iinfo(code, byref(bits), byref(mn), byref(mx)))
    return IInfo(bits=int(bits.value), min=int(mn.value), max=int(mx.value), dtype=canon)


def scaled_mm(
    mat_a: Tensor,
    mat_b: Tensor,
    scale_a: Tensor | float = 1.0,
    scale_b: Tensor | float = 1.0,
    bias: Tensor | None = None,
    out_dtype: str | None = None,
    use_fast_accum: bool = False,
) -> Tensor:
    """Performs FP8 scaled matrix multiplication `scale_a * mat_a @ (scale_b * mat_b) + bias`."""
    sa = scale_a if isinstance(scale_a, Tensor) else tensor(float(scale_a), dtype="f32", device=mat_a.device)
    sb = scale_b if isinstance(scale_b, Tensor) else tensor(float(scale_b), dtype="f32", device=mat_a.device)
    bh = 0 if bias is None else bias.handle
    target_dt = out_dtype if out_dtype is not None else (bias.dtype if bias is not None else "f32")
    dt_code = _ffi.parse_dtype(target_dt)
    return Tensor._from_handle(
        _ffi.get_lib().fire_scaled_mm(
            mat_a.handle, mat_b.handle, sa.handle, sb.handle, bh, dt_code, int(bool(use_fast_accum))
        )
    )


_scaled_mm = scaled_mm


def _optional_tensor(handle: int) -> Tensor | None:
    if handle == 0:
        _, msg = _ffi.last_error()
        if msg:
            _ffi.raise_last_error()
        return None
    return Tensor(int(handle))


class Float8Linear(Module):
    """Dynamic tensorwise FP8 training linear layer matching `nanochat/fp8.py`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_float8_linear_new(
                self.in_features,
                self.out_features,
                int(bool(bias)),
                int(seed) & 0xFFFFFFFFFFFFFFFF,
                _ffi.parse_device(device),
            )
        )
        self._bind_params()

    def _bind_params(self) -> None:
        lib = _ffi.get_lib()
        w = Tensor._from_handle(lib.fire_float8_linear_weight(self._handle))
        b = _optional_tensor(int(lib.fire_float8_linear_bias(self._handle)))
        self.register_parameter("weight", w)
        self.register_parameter("bias", b)
        self._cached_w_handle = w.handle
        self._cached_b_handle = 0 if b is None else b.handle

    def _sync_native_handle(self) -> None:
        """Lazily rebuilds native `Float8Linear` if `weight`/`bias` changed (e.g. via `.to()`)."""
        w = getattr(self, "weight", None)
        if not isinstance(w, Tensor):
            raise _ffi.FireError("Float8Linear.weight must be a Tensor", code="INVALID_ARGUMENT")
        b = getattr(self, "bias", None)
        if b is not None and not isinstance(b, Tensor):
            raise _ffi.FireError("Float8Linear.bias must be a Tensor or None", code="INVALID_ARGUMENT")
        w_h = w.handle
        b_h = 0 if b is None else b.handle
        if (
            self._handle
            and w_h == getattr(self, "_cached_w_handle", 0)
            and b_h == getattr(self, "_cached_b_handle", -1)
        ):
            return
        lib = _ffi.get_lib()
        new_h = _ffi.check_handle(lib.fire_float8_linear_from_linear(w_h, b_h))
        old_h = self._handle
        self._handle = new_h
        self._cached_w_handle = w_h
        self._cached_b_handle = b_h
        w_shape = w.shape
        if len(w_shape) >= 2:
            self.out_features, self.in_features = int(w_shape[0]), int(w_shape[1])
        if old_h:
            lib.fire_float8_linear_free(old_h)

    @classmethod
    def from_tensors(cls, weight: Tensor, bias: Tensor | None = None) -> Float8Linear:
        bh = 0 if bias is None else bias.handle
        handle = _ffi.check_handle(_ffi.get_lib().fire_float8_linear_from_linear(weight.handle, bh))
        obj = cls.__new__(cls)
        obj._handle = handle
        w_shape = weight.shape
        obj.out_features = int(w_shape[0]) if len(w_shape) >= 2 else 0
        obj.in_features = int(w_shape[1]) if len(w_shape) >= 2 else 0
        obj._bind_params()
        return obj

    @classmethod
    def from_linear(cls, linear: Linear) -> Float8Linear:
        """Creates a `Float8Linear` sharing `linear`'s weight and bias tensors."""
        return cls.from_tensors(linear.weight, linear.bias)

    from_float = from_linear

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_float8_linear_free(h)
            except Exception:
                pass

    def forward(self, x: Tensor) -> Tensor:
        self._sync_native_handle()
        return Tensor._from_handle(_ffi.get_lib().fire_float8_linear_forward(self._handle, x.handle))


class Float8LinearConfig:
    """Minimal FP8 training configuration matching `nanochat/fp8.py` / `torchao`."""

    recipe_name: str = "tensorwise"

    @staticmethod
    def from_recipe_name(recipe_name: str) -> Float8LinearConfig:
        if recipe_name != "tensorwise":
            raise ValueError(f"Only 'tensorwise' FP8 recipe is supported, got '{recipe_name}'")
        return Float8LinearConfig()


def convert_to_float8_training(
    module: Module,
    *,
    config: Float8LinearConfig | None = None,
    module_filter_fn: Callable[[Module, str], bool] | None = None,
) -> Module:
    """Recursively replaces `nn.Linear` layers with `Float8Linear` in post-order."""
    _ = config

    def _should_convert(child: Module, fqn: str) -> bool:
        return (
            isinstance(child, Linear)
            and not isinstance(child, Float8Linear)
            and (module_filter_fn is None or bool(module_filter_fn(child, fqn)))
        )

    def _walk(mod: Module, prefix: str = "") -> None:
        mod_list = getattr(mod, "_modules_list", None)
        if isinstance(mod_list, list):
            for idx, child in enumerate(mod_list):
                fqn = f"{prefix}.{idx}" if prefix else str(idx)
                _walk(child, fqn)
                if _should_convert(child, fqn):
                    mod_list[idx] = Float8Linear.from_linear(child)
        mod_map = getattr(mod, "_modules_map", None)
        if isinstance(mod_map, dict):
            for key, child in list(mod_map.items()):
                fqn = f"{prefix}.{key}" if prefix else str(key)
                _walk(child, fqn)
                if _should_convert(child, fqn):
                    mod_map[key] = Float8Linear.from_linear(child)
        for name, value in list(getattr(mod, "__dict__", {}).items()):
            if name.startswith("_") or not isinstance(value, Module):
                continue
            fqn = f"{prefix}.{name}" if prefix else name
            _walk(value, fqn)
            if _should_convert(value, fqn):
                setattr(mod, name, Float8Linear.from_linear(value))

    _walk(module)
    return module


__all__ = [
    "float8_e4m3fn", "float8_e5m2",
    "FInfo", "IInfo", "finfo", "iinfo",
    "scaled_mm", "_scaled_mm",
    "Float8Linear", "Float8LinearConfig", "convert_to_float8_training",
]
