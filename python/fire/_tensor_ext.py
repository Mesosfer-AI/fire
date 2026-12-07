"""Wave 7 High-Priority `Tensor` mixin methods (keeps `tensor.py` compact and < 450 lines)."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Any, Callable, Sequence

from . import _ffi

if TYPE_CHECKING:
    from .autograd_fn import RemovableHandle
    from .tensor import Tensor


class TensorHpMixin:
    """Slot-free mixin adding Wave 7 High-Priority methods to `fire.Tensor`."""

    __slots__ = ()

    # DLPack, NumPy, and raw data pointer interop
    def data_ptr(self) -> int:
        from . import dlpack

        return dlpack.tensor_data_ptr(self)  # type: ignore[arg-type]

    def numpy(self) -> Any:
        from . import dlpack

        return dlpack.tensor_to_numpy(self)  # type: ignore[arg-type]

    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        from . import dlpack

        return dlpack.tensor_dlpack(
            self, stream=stream, max_version=max_version, dl_device=dl_device, copy=copy  # type: ignore[arg-type]
        )

    def __dlpack_device__(self) -> tuple[int, int]:
        from . import dlpack

        return dlpack.tensor_dlpack_device(self)  # type: ignore[arg-type]

    # Autograd hooks & extended backward
    def register_hook(self, hook: Callable[[Tensor], Tensor | None]) -> RemovableHandle:
        from . import autograd_fn

        return autograd_fn.register_hook(self, hook)  # type: ignore[arg-type]

    def backward(
        self,
        gradient: Tensor | None = None,
        retain_graph: bool | None = None,
        create_graph: bool = False,
    ) -> None:
        from . import autograd_fn

        autograd_fn.tensor_backward(
            self, gradient=gradient, retain_graph=retain_graph, create_graph=create_graph  # type: ignore[arg-type]
        )

    # PyTorch shape & dtype convenience helpers
    def size(self, dim: int | None = None) -> tuple[int, ...] | int:
        sh: tuple[int, ...] = self.shape  # type: ignore[attr-defined]
        return sh if dim is None else sh[int(dim)]

    def t(self) -> Tensor:
        return self.transpose(0, 1) if self.ndim == 2 else self  # type: ignore[attr-defined,return-value]

    def float(self) -> Tensor: return self.to(dtype="f32")  # type: ignore[attr-defined,return-value]
    def double(self) -> Tensor: return self.to(dtype="f64")  # type: ignore[attr-defined,return-value]
    def half(self) -> Tensor: return self.to(dtype="f16")  # type: ignore[attr-defined,return-value]
    def bfloat16(self) -> Tensor: return self.to(dtype="bf16")  # type: ignore[attr-defined,return-value]
    def int(self) -> Tensor: return self.to(dtype="i32")  # type: ignore[attr-defined,return-value]
    def long(self) -> Tensor: return self.to(dtype="i64")  # type: ignore[attr-defined,return-value]
    def bool(self) -> Tensor: return self.to(dtype="bool")  # type: ignore[attr-defined,return-value]
    def cpu(self) -> Tensor: return self.to(device="cpu")  # type: ignore[attr-defined,return-value]
    def clamp_min(self, min_val: float) -> Tensor: return self.clamp(min=min_val)  # type: ignore[attr-defined,return-value]
    def clamp_max(self, max_val: float) -> Tensor: return self.clamp(max=max_val)  # type: ignore[attr-defined,return-value]

    # Extended unary math methods
    def asin(self) -> Tensor:
        from . import ops_ext
        return ops_ext.asin(self)  # type: ignore[arg-type]

    def acos(self) -> Tensor:
        from . import ops_ext
        return ops_ext.acos(self)  # type: ignore[arg-type]

    def atan(self) -> Tensor:
        from . import ops_ext
        return ops_ext.atan(self)  # type: ignore[arg-type]

    arcsin, arccos, arctan = asin, acos, atan

    def sinh(self) -> Tensor:
        from . import ops_ext
        return ops_ext.sinh(self)  # type: ignore[arg-type]

    def cosh(self) -> Tensor:
        from . import ops_ext
        return ops_ext.cosh(self)  # type: ignore[arg-type]

    def erf(self) -> Tensor:
        from . import ops_ext
        return ops_ext.erf(self)  # type: ignore[arg-type]

    def erfc(self) -> Tensor:
        from . import ops_ext
        return ops_ext.erfc(self)  # type: ignore[arg-type]

    def expm1(self) -> Tensor:
        from . import ops_ext
        return ops_ext.expm1(self)  # type: ignore[arg-type]

    def log1p(self) -> Tensor:
        from . import ops_ext
        return ops_ext.log1p(self)  # type: ignore[arg-type]

    def floor(self) -> Tensor:
        from . import ops_ext
        return ops_ext.floor(self)  # type: ignore[arg-type]

    def ceil(self) -> Tensor:
        from . import ops_ext
        return ops_ext.ceil(self)  # type: ignore[arg-type]

    def round(self) -> Tensor:
        from . import ops_ext
        return ops_ext.round(self)  # type: ignore[arg-type]

    def trunc(self) -> Tensor:
        from . import ops_ext
        return ops_ext.trunc(self)  # type: ignore[arg-type]

    def sign(self) -> Tensor:
        from . import ops_ext
        return ops_ext.sign(self)  # type: ignore[arg-type]

    # Binary & ternary math methods
    def atan2(self, other: Tensor) -> Tensor:
        from . import ops_ext
        return ops_ext.atan2(self, other)  # type: ignore[arg-type]

    arctan2 = atan2

    def fmod(self, other: Tensor | float | int) -> Tensor:
        from . import ops_ext
        return ops_ext.fmod(self, other)  # type: ignore[arg-type]

    def remainder(self, other: Tensor | float | int) -> Tensor:
        from . import ops_ext
        return ops_ext.remainder(self, other)  # type: ignore[arg-type]

    def lerp(self, end: Tensor, weight: Tensor | float | int) -> Tensor:
        from . import ops_ext
        return ops_ext.lerp(self, end, weight)  # type: ignore[arg-type]

    def lerp_(self, end: Tensor, weight: Tensor | float | int) -> Tensor:
        from .tensor import Tensor as TensorCls

        lib = _ffi.get_lib()
        if isinstance(weight, TensorCls):
            _ffi.check_status(lib.fire_tensor_lerp_tensor_(self._handle, end._handle, weight._handle))  # type: ignore[attr-defined]
        else:
            _ffi.check_status(lib.fire_tensor_lerp_scalar_(self._handle, end._handle, float(weight)))  # type: ignore[attr-defined]
        return self  # type: ignore[return-value]

    def nan_to_num(
        self, nan: float | None = 0.0, posinf: float | None = None, neginf: float | None = None
    ) -> Tensor:
        from . import ops_ext
        return ops_ext.nan_to_num(self, nan=nan, posinf=posinf, neginf=neginf)  # type: ignore[arg-type]

    # Scans, transforms, views, and set ops
    def cumsum(self, dim: int) -> Tensor:
        from . import ops_ext
        return ops_ext.cumsum(self, dim)  # type: ignore[arg-type]

    def cumprod(self, dim: int) -> Tensor:
        from . import ops_ext
        return ops_ext.cumprod(self, dim)  # type: ignore[arg-type]

    def roll(self, shifts: int | Sequence[int], dims: int | Sequence[int] | None = None) -> Tensor:
        from . import ops_ext
        return ops_ext.roll(self, shifts, dims=dims)  # type: ignore[arg-type]

    def flip(self, dims: int | Sequence[int]) -> Tensor:
        from . import ops_ext
        return ops_ext.flip(self, dims)  # type: ignore[arg-type]

    def repeat(self, *sizes: Any) -> Tensor:
        from . import ops_ext
        return ops_ext.repeat(self, *sizes)  # type: ignore[arg-type]

    def tile(self, *dims: Any) -> Tensor:
        from . import ops_ext
        d = dims[0] if len(dims) == 1 and isinstance(dims[0], (list, tuple)) else dims
        return ops_ext.tile(self, d)  # type: ignore[arg-type]

    def unbind(self, dim: int = 0) -> tuple[Tensor, ...]:
        from . import ops_ext
        return ops_ext.unbind(self, dim=dim)  # type: ignore[arg-type]

    def movedim(self, source: int | Sequence[int], destination: int | Sequence[int]) -> Tensor:
        from . import ops_ext
        return ops_ext.movedim(self, source, destination)  # type: ignore[arg-type]

    moveaxis = movedim

    def diag(self, diagonal: int = 0) -> Tensor:
        from . import ops_ext
        return ops_ext.diag(self, diagonal=diagonal)  # type: ignore[arg-type]

    def diagonal(self, offset: int = 0, dim1: int = 0, dim2: int = 1) -> Tensor:
        from . import ops_ext
        return ops_ext.diagonal(self, offset=offset, dim1=dim1, dim2=dim2)  # type: ignore[arg-type]

    def trace(self) -> Tensor:
        from . import ops_ext
        return ops_ext.trace(self)  # type: ignore[arg-type]

    def nonzero(self, *, as_tuple: bool = False) -> Tensor | tuple[Tensor, ...]:
        from . import ops_ext
        return ops_ext.nonzero(self, as_tuple=as_tuple)  # type: ignore[arg-type]

    def unique(
        self, sorted: bool = True, return_inverse: bool = False, return_counts: bool = False
    ) -> Tensor | tuple[Tensor, ...]:
        from . import ops_ext
        return ops_ext.unique(self, sorted=sorted, return_inverse=return_inverse, return_counts=return_counts)  # type: ignore[arg-type]

    def bincount(self, weights: Tensor | None = None, minlength: int = 0) -> Tensor:
        from . import ops_ext
        return ops_ext.bincount(self, weights=weights, minlength=minlength)  # type: ignore[arg-type]

    # Scatter & advanced indexing methods (out-of-place & in-place)
    def scatter(self, dim: int, index: Tensor, src: Tensor | float | int) -> Tensor:
        from . import ops_ext
        return ops_ext.scatter(self, dim, index, src)  # type: ignore[arg-type]

    def scatter_(self, dim: int, index: Tensor, src: Tensor | float | int) -> Tensor:
        from .tensor import Tensor as TensorCls

        lib = _ffi.get_lib()
        if isinstance(src, TensorCls):
            _ffi.check_status(lib.fire_tensor_scatter_(self._handle, int(dim), index._handle, src._handle))  # type: ignore[attr-defined]
        else:
            _ffi.check_status(lib.fire_tensor_scatter_scalar_(self._handle, int(dim), index._handle, float(src)))  # type: ignore[attr-defined]
        return self  # type: ignore[return-value]

    def scatter_add_(self, dim: int, index: Tensor, src: Tensor) -> Tensor:
        _ffi.check_status(
            _ffi.get_lib().fire_tensor_scatter_add_(self._handle, int(dim), index._handle, src._handle)  # type: ignore[attr-defined]
        )
        return self  # type: ignore[return-value]

    def take_along_dim(self, indices: Tensor, dim: int | None = None) -> Tensor:
        from . import ops_ext
        return ops_ext.take_along_dim(self, indices, dim=dim)  # type: ignore[arg-type]

    def index_add(self, dim: int, index: Tensor, source: Tensor, *, alpha: float = 1.0) -> Tensor:
        from . import ops_ext
        return ops_ext.index_add(self, dim, index, source, alpha=alpha)  # type: ignore[arg-type]

    def index_add_(self, dim: int, index: Tensor, source: Tensor, *, alpha: float = 1.0) -> Tensor:
        _ffi.check_status(
            _ffi.get_lib().fire_tensor_index_add_(self._handle, int(dim), index._handle, source._handle, float(alpha))  # type: ignore[attr-defined]
        )
        return self  # type: ignore[return-value]

    def index_copy(self, dim: int, index: Tensor, source: Tensor) -> Tensor:
        from . import ops_ext
        return ops_ext.index_copy(self, dim, index, source)  # type: ignore[arg-type]

    def index_copy_(self, dim: int, index: Tensor, source: Tensor) -> Tensor:
        _ffi.check_status(
            _ffi.get_lib().fire_tensor_index_copy_(self._handle, int(dim), index._handle, source._handle)  # type: ignore[attr-defined]
        )
        return self  # type: ignore[return-value]

    def index_fill(self, dim: int, index: Tensor, value: float | int) -> Tensor:
        from . import ops_ext
        return ops_ext.index_fill(self, dim, index, value)  # type: ignore[arg-type]

    def index_fill_(self, dim: int, index: Tensor, value: float | int) -> Tensor:
        _ffi.check_status(
            _ffi.get_lib().fire_tensor_index_fill_(self._handle, int(dim), index._handle, float(value))  # type: ignore[attr-defined]
        )
        return self  # type: ignore[return-value]

    def index_put(self, indices: Sequence[Tensor], values: Tensor, accumulate: bool = False) -> Tensor:
        from . import ops_ext
        return ops_ext.index_put(self, indices, values, accumulate=accumulate)  # type: ignore[arg-type]

    def index_put_(self, indices: Sequence[Tensor], values: Tensor, accumulate: bool = False) -> Tensor:
        arr, n = _ffi.handle_array([idx.handle for idx in indices])
        _ffi.check_status(
            _ffi.get_lib().fire_tensor_adv_index_put_(self._handle, arr, n, values._handle, int(bool(accumulate)))  # type: ignore[attr-defined]
        )
        return self  # type: ignore[return-value]

    # Wave 8 complex tensor methods & properties
    def is_complex(self) -> bool:
        return self.dtype in _ffi.COMPLEX_DTYPES  # type: ignore[attr-defined]

    @property
    def real(self) -> Tensor:
        from . import fft
        return fft.real(self)  # type: ignore[arg-type]

    @property
    def imag(self) -> Tensor:
        from . import fft
        return fft.imag(self)  # type: ignore[arg-type]

    def conj(self) -> Tensor:
        from . import fft
        return fft.conj(self)  # type: ignore[arg-type]

    def angle(self) -> Tensor:
        from . import fft
        return fft.angle(self)  # type: ignore[arg-type]

    def view_as_real(self) -> Tensor:
        from . import fft
        return fft.view_as_real(self)  # type: ignore[arg-type]

    def view_as_complex(self) -> Tensor:
        from . import fft
        return fft.view_as_complex(self)  # type: ignore[arg-type]

    def cfloat(self) -> Tensor: return self.to(dtype="c64")  # type: ignore[attr-defined,return-value]
    def cdouble(self) -> Tensor: return self.to(dtype="c128")  # type: ignore[attr-defined,return-value]


_COMPLEX_INTEROP_INSTALLED: bool = False


def _flatten_complex(data: Any) -> tuple[list[int], list[Any]]:
    if isinstance(data, (int, float, bool, complex)):
        return ([], [data])
    if not isinstance(data, (list, tuple)):
        raise _ffi.FireError(f"Unsupported tensor data type: {type(data).__name__}", code="INVALID_ARGUMENT")
    if len(data) == 0:
        return ([0], [])
    sub_shape, first_flat = _flatten_complex(data[0])
    flat = list(first_flat)
    for item in data[1:]:
        s, f = _flatten_complex(item)
        if s != sub_shape:
            raise _ffi.FireError("Ragged nested sequence cannot form a tensor", code="SHAPE_MISMATCH")
        flat.extend(f)
    return ([len(data), *sub_shape], flat)


def install_wave8_tensor_interop() -> None:
    """Extends `factories` & `Tensor` with Complex64/Complex128 and padded-mode interop."""
    global _COMPLEX_INTEROP_INSTALLED
    if _COMPLEX_INTEROP_INSTALLED:
        return
    _COMPLEX_INTEROP_INSTALLED = True

    from . import factories, functional, tensor as tensor_mod
    from .tensor import Tensor

    orig_flat = factories.tensor_flat_values
    orig_pairs = factories._torch_dtype_pairs
    orig_tensor = factories.tensor

    def _flat_values_with_complex(t: Tensor) -> list[Any]:
        dt = t.dtype
        if dt in _ffi.COMPLEX_DTYPES:
            n = t.numel
            if n == 0:
                return []
            raw = factories.tensor_to_bytes(t)
            fmt = "f" if dt == "c64" else "d"
            vals = struct.unpack(f"<{2 * n}{fmt}", raw)
            return [complex(vals[2 * i], vals[2 * i + 1]) for i in range(n)]
        return orig_flat(t)

    def _torch_pairs_with_complex(torch_mod: Any) -> tuple[tuple[str, Any], ...]:
        pairs = list(orig_pairs(torch_mod))
        if hasattr(torch_mod, "complex64"):
            pairs.append(("c64", torch_mod.complex64))
        if hasattr(torch_mod, "complex128"):
            pairs.append(("c128", torch_mod.complex128))
        return tuple(pairs)

    def _tensor_with_complex(
        data: Any,
        *,
        dtype: str | None = None,
        device: str = "cpu",
        requires_grad: bool = False,
    ) -> Tensor:
        if (
            not isinstance(data, Tensor)
            and not (type(data).__module__.startswith("torch") and hasattr(data, "detach"))
            and not type(data).__module__.startswith("numpy")
        ):
            if dtype is not None:
                from . import types_surface

                target_dt = str(types_surface.normalize_dtype(dtype))
            else:
                target_dt = None
            shape, flat = _flatten_complex(data)
            has_complex = any(isinstance(v, complex) for v in flat)
            if has_complex or target_dt in _ffi.COMPLEX_DTYPES:
                canon_dt = target_dt if target_dt in _ffi.COMPLEX_DTYPES else "c64"
                fmt = "f" if canon_dt == "c64" else "d"
                packed: list[float] = []
                for v in flat:
                    cv = complex(v)
                    packed.append(float(cv.real))
                    packed.append(float(cv.imag))
                raw = struct.pack(f"<{len(packed)}{fmt}", *packed) if packed else b""
                return factories.from_bytes(raw, shape, dtype=canon_dt, device=device, requires_grad=requires_grad)
        return orig_tensor(data, dtype=dtype, device=device, requires_grad=requires_grad)

    def _tensor_pad_with_mode(
        self: Tensor, pad: Sequence[int], mode: str = "constant", value: float = 0.0
    ) -> Tensor:
        return functional.pad(self, pad, mode=mode, value=value)

    factories.tensor_flat_values = _flat_values_with_complex  # type: ignore[assignment]
    factories._torch_dtype_pairs = _torch_pairs_with_complex  # type: ignore[assignment]
    factories.tensor = _tensor_with_complex  # type: ignore[assignment]
    tensor_mod.tensor = _tensor_with_complex  # type: ignore[assignment]
    Tensor.pad = _tensor_pad_with_mode  # type: ignore[method-assign]


__all__ = ["TensorHpMixin", "install_wave8_tensor_interop"]
