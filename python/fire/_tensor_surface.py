"""Wave 12 PyTorch surface `Tensor` properties, metadata, and out-of-place method attachment."""

from __future__ import annotations

from ctypes import c_size_t
import operator
from typing import Any

from . import _ffi, _ffi_surface, factories, memory, ops, ops_algebra_surface, ops_math_surface, types_surface

_DTYPE_TYPE_NAMES: dict[str, str] = {
    "f32": "FloatTensor", "f64": "DoubleTensor", "f16": "HalfTensor", "bf16": "BFloat16Tensor",
    "i32": "IntTensor", "i64": "LongTensor", "i16": "ShortTensor", "i8": "CharTensor", "u8": "ByteTensor",
    "bool": "BoolTensor", "c64": "ComplexFloatTensor", "c128": "ComplexDoubleTensor",
    "f8e4m3fn": "Float8E4M3FNTensor", "f8e5m2": "Float8E5M2Tensor",
}
_TYPE_NAME_TO_DTYPE: dict[str, str] = {v.lower(): k for k, v in _DTYPE_TYPE_NAMES.items()}
_TYPE_DEVICE_PREFIXES: frozenset[str] = frozenset({"cpu", "cuda", "igpu", "rocm", "meta"})
_PY_SCALAR_TYPES: tuple[type, ...] = (float, int, bool, complex)
_UNSET: Any = object()


class _CallableInt(int):
    """`int` subclass that is also callable (`x.numel == n` and `x.numel() == n`)."""

    __slots__ = ()

    def __call__(self) -> int:
        return int(self)


class _GradFnProxy:
    """Lightweight truthy proxy representing a native Rust autograd `GradNode`."""

    __slots__ = ("_name",)

    def __init__(self, name: str = "FireGradFn") -> None:
        self._name = name

    def name(self) -> str:
        return self._name

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"<{self._name} object>"


def _lib() -> Any:
    lib = _ffi.get_lib()
    if getattr(lib.fire_tensor_is_leaf, "argtypes", None) is None:
        _ffi_surface.configure_surface_signatures(lib)
    return lib


def _is_scalar(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _index_dim(val: Any) -> int:
    if isinstance(val, bool):
        raise _ffi.FireError("size must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    return operator.index(val)


def _parse_new_shape(args: tuple[Any, ...], size: Any) -> list[int]:
    if size is not None:
        if args:
            raise _ffi.FireError("Duplicate 'size' argument", code="INVALID_ARGUMENT")
        if isinstance(size, bool):
            raise _ffi.FireError("size must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
        if isinstance(size, int) or hasattr(size, "__index__"):
            return [_index_dim(size)]
        return [_index_dim(d) for d in size]
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return [_index_dim(d) for d in args[0]]
    return [_index_dim(d) for d in args]


def _resolve_type_spec(spec: Any) -> tuple[str | None, str | None]:
    """Resolves `Tensor.type(spec)` into `(target_device, target_dtype)`."""
    if isinstance(spec, types_surface.dtype):
        return (None, str(spec))
    if isinstance(spec, str):
        raw = spec.strip()
        if raw.lower().endswith("tensor"):
            parts = [p.lower() for p in raw.split(".")]
            dt = _TYPE_NAME_TO_DTYPE.get(parts[-1])
            if dt is None:
                raise _ffi.FireError(f"Unknown tensor type '{spec}'", code="DTYPE_MISMATCH")
            if len(parts) == 1:
                return (None, dt)
            if len(parts) == 2 and parts[0] in ("fire", "torch"):
                return ("cpu", dt)
            if len(parts) == 2 and parts[0] in _TYPE_DEVICE_PREFIXES:
                return (parts[0], dt)
            if len(parts) == 3 and parts[0] in ("fire", "torch") and parts[1] in _TYPE_DEVICE_PREFIXES:
                return (parts[1], dt)
            raise _ffi.FireError(f"Unknown tensor type '{spec}'", code="INVALID_ARGUMENT")
    return (None, str(types_surface.normalize_dtype(spec)))


def attach_surface_methods(Tensor: Any) -> None:
    """Dynamically upgrades `Tensor` core properties and attaches Wave 12 surface methods."""
    if getattr(Tensor, "_wave12_surface_attached", False):
        return
    Tensor._wave12_surface_attached = True

    normalize_dtype = types_surface.normalize_dtype
    normalize_device = types_surface.normalize_device
    Size = types_surface.Size

    # 1. Core Upgraded Properties & Metadata
    def _prop_dtype(self: Any) -> Any:
        code = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_dtype(self._handle))
        raw = _ffi.CODE_TO_DTYPE.get(code)
        return normalize_dtype(raw) if raw is not None else f"unknown({code})"

    def _prop_device(self: Any) -> Any:
        code = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_device(self._handle))
        raw = _ffi.CODE_TO_DEVICE.get(code)
        return normalize_device(raw) if raw is not None else f"unknown({code})"

    def _prop_shape(self: Any) -> Any:
        lib = _ffi.get_lib()
        rank = _ffi.check_nonneg(lib.fire_tensor_rank(self._handle))
        if rank == 0:
            return Size(())
        buf = (c_size_t * rank)()
        n = _ffi.check_nonneg(lib.fire_tensor_shape(self._handle, buf, rank))
        return Size(int(buf[i]) for i in range(n))

    def _prop_numel(self: Any) -> _CallableInt:
        return _CallableInt(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_numel(self._handle)))

    def _size(self: Any, dim: int | None = None) -> Any:
        sh = self.shape
        if dim is None:
            return sh
        if isinstance(dim, bool):
            raise _ffi.FireError("size(): dim must be an int, not bool", code="INVALID_ARGUMENT")
        return int(sh[operator.index(dim)])

    def _prop_H(self: Any) -> Any:
        if self.ndim != 2:
            raise _ffi.FireError(f"Tensor.H is only supported on 2-D tensors, got {self.ndim}-D", code="INVALID_ARGUMENT")
        return self.conj().transpose(-2, -1) if self.is_complex() else self.transpose(-2, -1)

    def _prop_mH(self: Any) -> Any:
        if self.ndim < 2:
            raise _ffi.FireError(f"Tensor.mH requires at least 2 dimensions, got {self.ndim}-D", code="INVALID_ARGUMENT")
        return self.conj().transpose(-2, -1) if self.is_complex() else self.transpose(-2, -1)

    def _prop_is_leaf(self: Any) -> bool:
        return bool(_ffi.check_nonneg(_lib().fire_tensor_is_leaf(self._handle)))

    def _prop_grad_fn(self: Any) -> _GradFnProxy | None:
        return _GradFnProxy("FireGradFn") if _ffi.check_nonneg(_lib().fire_tensor_has_grad_fn(self._handle)) else None

    def _set_data(self: Any, new_data: Any) -> None:
        if not isinstance(new_data, Tensor):
            raise _ffi.FireError(f"Tensor.data must be assigned a Tensor, got {type(new_data).__name__}", code="INVALID_ARGUMENT")
        with memory.no_grad():
            self.copy_(new_data.detach())

    # 2. Out-of-Place Arithmetic & Reduction Wrappers
    def _add(self: Any, other: Any, *, alpha: float | int = 1) -> Any:
        if not _is_scalar(alpha):
            raise _ffi.FireError(f"add(): alpha must be a real number, got {alpha!r}", code="INVALID_ARGUMENT")
        if not isinstance(other, Tensor) and not _is_scalar(other) and not isinstance(other, bool):
            raise _ffi.FireError(f"Unsupported add operand type: {type(other).__name__}", code="INVALID_ARGUMENT")
        rhs = other if alpha == 1 else (ops_math_surface.multiply(other, alpha) if isinstance(other, Tensor) else other * alpha)
        if isinstance(rhs, Tensor) and str(self.dtype) == str(rhs.dtype):
            return ops_math_surface._exec_arith(ops.add, self, rhs)
        a, b = ops_math_surface._pair_tensors(self, rhs)
        return ops_math_surface._exec_arith(ops.add, a, b)

    def _aminmax(self: Any, dim: int | None = None, keepdim: bool = False) -> Any:
        return ops_math_surface.aminmax(self, dim=dim, keepdim=keepdim)

    # 3. Factory, Shape, Dtype, Device & Enhanced `to()` Methods
    def _make_new_factory(name: str, factory_fn: Any) -> Any:
        def _new(
            self: Any, *args: Any, size: Any = None, dtype: Any = None, device: Any = None, requires_grad: bool = False
        ) -> Any:
            dt = str(self.dtype if dtype is None else normalize_dtype(dtype))
            dev = str(self.device if device is None else normalize_device(device))
            return factory_fn(_parse_new_shape(args, size), dtype=dt, device=dev, requires_grad=requires_grad)

        _new.__name__ = name
        _new.__qualname__ = f"Tensor.{name}"
        return _new

    def _new_full(
        self: Any, size: Any, fill_value: Any, *, dtype: Any = None, device: Any = None, requires_grad: bool = False
    ) -> Any:
        dt = str(self.dtype if dtype is None else normalize_dtype(dtype))
        dev = str(self.device if device is None else normalize_device(device))
        return factories.full(_parse_new_shape((), size), fill_value, dtype=dt, device=dev, requires_grad=requires_grad)

    def _new_tensor(
        self: Any, data: Any, *, dtype: Any = None, device: Any = None, requires_grad: bool = False
    ) -> Any:
        dt = str(self.dtype if dtype is None else normalize_dtype(dtype))
        dev = str(self.device if device is None else normalize_device(device))
        return ops_math_surface.asarray(data, dtype=dt, device=dev, copy=True, requires_grad=requires_grad)

    def _type(self: Any, dtype: Any = None, non_blocking: bool = False) -> Any:
        _ = non_blocking
        if dtype is None:
            dev_type = self.device.type
            prefix = "fire" if dev_type == "cpu" else f"fire.{dev_type}"
            return f"{prefix}.{_DTYPE_TYPE_NAMES.get(str(self.dtype), 'Tensor')}"
        target_dev, target_dt = _resolve_type_spec(dtype)
        return self.to(device=target_dev, dtype=target_dt)

    def _type_as(self: Any, other: Any) -> Any:
        if str(self.dtype) == str(other.dtype) and str(self.device) == str(other.device):
            return self
        return self.to(device=other.device, dtype=other.dtype)

    def _cuda(self: Any, device: Any = None, non_blocking: bool = False) -> Any:
        _ = non_blocking
        if device is None:
            target = "cuda:0"
        elif isinstance(device, int) and not isinstance(device, bool):
            target = str(normalize_device(device))
        else:
            dev_obj = normalize_device(device)
            if dev_obj.type != "cuda":
                raise _ffi.FireError(f"cuda() expects a CUDA device, got '{device}'", code="INVALID_ARGUMENT")
            target = str(dev_obj)
        return self.to(device=target)

    def _to(
        self: Any,
        *args: Any,
        device: Any = None,
        dtype: Any = None,
        non_blocking: Any = _UNSET,
        copy: Any = _UNSET,
        memory_format: Any = None,
    ) -> Any:
        _ = memory_format
        if len(args) > 4:
            raise TypeError(f"to() takes at most 4 positional arguments, got {len(args)}")
        target_dev, target_dt = device, dtype
        nb_val, cp_val = non_blocking, copy

        def _take_nb_copy(nb_idx: int, cp_idx: int) -> None:
            nonlocal nb_val, cp_val
            if len(args) > nb_idx:
                if nb_val is not _UNSET:
                    raise TypeError("to() got multiple values for argument 'non_blocking'")
                nb_val = args[nb_idx]
            if len(args) > cp_idx:
                if cp_val is not _UNSET:
                    raise TypeError("to() got multiple values for argument 'copy'")
                cp_val = args[cp_idx]

        if args:
            a0 = args[0]
            if isinstance(a0, Tensor):
                if len(args) > 3:
                    raise TypeError(f"to() with Tensor argument takes at most 3 positional arguments, got {len(args)}")
                if target_dev is not None or target_dt is not None:
                    raise _ffi.FireError("Cannot combine tensor argument with device/dtype in to()", code="INVALID_ARGUMENT")
                target_dev, target_dt = a0.device, a0.dtype
                _take_nb_copy(1, 2)
            else:
                kind: str | None = None
                if a0 is None:
                    kind = "device"
                elif (
                    isinstance(a0, types_surface.dtype)
                    or (isinstance(a0, type) and a0 in _PY_SCALAR_TYPES)
                    or (type(a0).__module__ == "torch" and type(a0).__name__ == "dtype")
                ):
                    kind = "dtype"
                elif (
                    isinstance(a0, types_surface.device)
                    or (isinstance(a0, int) and not isinstance(a0, bool))
                    or isinstance(getattr(a0, "type", None), str)
                ):
                    kind = "device"
                elif isinstance(a0, str):
                    try:
                        normalize_device(a0)
                        kind = "device"
                    except _ffi.FireError:
                        try:
                            normalize_dtype(a0)
                            kind = "dtype"
                        except _ffi.FireError:
                            raise _ffi.FireError(f"Unknown device or dtype '{a0}'", code="INVALID_ARGUMENT") from None
                else:
                    raise _ffi.FireError(f"Unknown device or dtype '{a0}'", code="INVALID_ARGUMENT")

                if kind == "dtype":
                    if len(args) > 3:
                        raise TypeError(f"to() with dtype argument takes at most 3 positional arguments, got {len(args)}")
                    if target_dt is not None:
                        raise _ffi.FireError("Duplicate dtype argument in to()", code="INVALID_ARGUMENT")
                    target_dt = a0
                    _take_nb_copy(1, 2)
                else:
                    if a0 is not None:
                        if target_dev is not None:
                            raise _ffi.FireError("Duplicate device argument in to()", code="INVALID_ARGUMENT")
                        target_dev = a0
                    if len(args) >= 2 and args[1] is not None:
                        if target_dt is not None:
                            raise _ffi.FireError("Duplicate dtype argument in to()", code="INVALID_ARGUMENT")
                        target_dt = args[1]
                    _take_nb_copy(2, 3)

        _ = False if nb_val is _UNSET else bool(nb_val)
        eff_copy = False if cp_val is _UNSET else bool(cp_val)
        dev_str = None if target_dev is None else str(normalize_device(target_dev))
        dt_str = None if target_dt is None else str(normalize_dtype(target_dt))
        out = factories.tensor_to_impl(self, None, device=dev_str, dtype=dt_str)
        return out.clone() if (eff_copy and out.storage_id == self.storage_id) else out

    def _cast(dt: str) -> Any:
        def _fn(self: Any) -> Any:
            return self.to(dtype=dt)
        return _fn

    for name, prop in {
        "dtype": property(_prop_dtype),
        "device": property(_prop_device),
        "shape": property(_prop_shape),
        "numel": property(_prop_numel),
        "itemsize": property(lambda self: int(self.dtype.itemsize)),
        "nbytes": property(lambda self: int(self.numel) * int(self.dtype.itemsize)),
        "H": property(_prop_H),
        "mH": property(_prop_mH),
        "is_cuda": property(lambda self: self.device.type == "cuda"),
        "is_cpu": property(lambda self: self.device.type == "cpu"),
        "is_meta": property(lambda self: self.device.type == "meta"),
        "is_igpu": property(lambda self: self.device.type == "igpu"),
        "is_leaf": property(_prop_is_leaf),
        "grad_fn": property(_prop_grad_fn),
        "data": property(lambda self: self.detach(), _set_data),
    }.items():
        setattr(Tensor, name, prop)

    for name, fn in {
        "size": _size,
        "dim": lambda self: int(self.ndim),
        "ndimension": lambda self: int(self.ndim),
        "nelement": lambda self: int(self.numel),
        "element_size": lambda self: int(self.dtype.itemsize),
        "is_floating_point": lambda self: bool(self.dtype.is_floating_point),
        "is_complex": lambda self: bool(self.dtype.is_complex),
        "is_signed": lambda self: bool(self.dtype.is_signed),
        "abs": ops.abs, "add": _add, "sub": ops_math_surface.subtract,
        "mul": ops_math_surface.multiply, "div": ops_math_surface.divide,
        "floor_divide": ops_math_surface.floor_divide, "true_divide": ops_math_surface.true_divide,
        "neg": ops.neg, "negative": ops_math_surface.negative, "positive": ops_math_surface.positive,
        "eq": ops.eq, "ne": ops.ne, "lt": ops.lt, "le": ops.le, "gt": ops.gt, "ge": ops.ge,
        "clip": ops_math_surface.clip, "clamp_min": ops_math_surface.clamp_min, "clamp_max": ops_math_surface.clamp_max,
        "acosh": ops_math_surface.acosh, "arccosh": ops_math_surface.arccosh,
        "asinh": ops_math_surface.asinh, "arcsinh": ops_math_surface.arcsinh,
        "atanh": ops_math_surface.atanh, "arctanh": ops_math_surface.arctanh,
        "logsumexp": ops_math_surface.logsumexp, "amax": ops_math_surface.amax,
        "amin": ops_math_surface.amin, "aminmax": _aminmax, "prod": ops_math_surface.prod,
        "count_nonzero": ops_math_surface.count_nonzero, "argwhere": ops_math_surface.argwhere,
        "fliplr": ops_math_surface.fliplr, "flipud": ops_math_surface.flipud,
        "broadcast_to": ops_math_surface.broadcast_to,
        "addcmul": ops_algebra_surface.addcmul, "addcdiv": ops_algebra_surface.addcdiv,
        "addmv": ops_algebra_surface.addmv, "addbmm": ops_algebra_surface.addbmm,
        "cross": ops_algebra_surface.cross, "cholesky_inverse": ops_algebra_surface.cholesky_inverse,
        "index_put": ops_algebra_surface.index_put,
        "new_zeros": _make_new_factory("new_zeros", factories.zeros),
        "new_ones": _make_new_factory("new_ones", factories.ones),
        "new_empty": _make_new_factory("new_empty", factories.empty),
        "new_full": _new_full, "new_tensor": _new_tensor,
        "expand_as": lambda self, other: self.expand(other.shape),
        "reshape_as": lambda self, other: self.reshape(other.shape),
        "view_as": lambda self, other: self.view(other.shape),
        "type": _type, "type_as": _type_as, "cuda": _cuda, "cpu": lambda self: self.to(device="cpu"), "to": _to,
        "float": _cast("f32"), "double": _cast("f64"), "half": _cast("f16"), "bfloat16": _cast("bf16"),
        "long": _cast("i64"), "int": _cast("i32"), "byte": _cast("u8"), "char": _cast("i8"), "bool": _cast("bool"),
    }.items():
        setattr(Tensor, name, fn)


__all__ = ["attach_surface_methods"]
