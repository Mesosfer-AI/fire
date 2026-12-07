"""Wave 14 top-level PyTorch surface: `memory_format`, storages, dtype promotion, FFI ops & aliases."""

from __future__ import annotations

import builtins, math, operator
from typing import Any, Callable, Sequence

from . import (
    _ffi, factories, fft, linalg, memory, ops, ops_ext, ops_longtail, ops_math_surface,
    ops_stats_scatter, serialization_state, types_surface,
)
from .tensor import Tensor

_SPLITMIX_INC, _U64_MASK = 0x9E3779B97F4A7C15, 0xFFFFFFFFFFFFFFFF
_DETERMINISTIC_ALGORITHMS, _DETERMINISTIC_WARN_ONLY = False, False
_PRINT_OPTIONS: dict[str, Any] = {"precision": 4, "threshold": 1000, "edgeitems": 3, "linewidth": 80, "sci_mode": None}
_PRINT_PROFILES: dict[str, dict[str, Any]] = {
    "default": dict(_PRINT_OPTIONS),
    "short": {"precision": 2, "threshold": 1000, "edgeitems": 2, "linewidth": 80, "sci_mode": None},
    "full": {"precision": 4, "threshold": math.inf, "edgeitems": 3, "linewidth": 80, "sci_mode": None},
}


def _require_tensor(val: Any, op: str, arg: str = "input") -> Tensor:
    if not isinstance(val, Tensor):
        raise TypeError(f"{op}(): argument '{arg}' must be Tensor, not {type(val).__name__}")
    return val

def _check_int(val: Any, name: str) -> int:
    if isinstance(val, builtins.bool):
        raise _ffi.FireError(f"'{name}' must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        return builtins.int(operator.index(val))
    except TypeError as exc:
        raise _ffi.FireError(f"'{name}' must be an int, got {val!r}", code="INVALID_ARGUMENT") from exc

def _check_real(val: Any, name: str) -> float:
    if isinstance(val, builtins.bool) or not isinstance(val, (builtins.int, builtins.float)):
        raise _ffi.FireError(f"'{name}' must be a real number, got {val!r}", code="INVALID_ARGUMENT")
    return builtins.float(val)

def _check_int_seq(seq: Any, name: str, *, nonneg: bool = False) -> list[int]:
    if isinstance(seq, (str, bytes, bytearray)) or not isinstance(seq, Sequence):
        raise _ffi.FireError(f"'{name}' must be a sequence of ints, got {type(seq).__name__}", code="INVALID_ARGUMENT")
    vals = [_check_int(v, name) for v in seq]
    return [_ffi.check_size_t(v, name) for v in vals] if nonneg else vals

def _call_seeded(generator: Any, fn: Callable[[int, int], int], *, use_gen: bool = True) -> Tensor:
    if not use_gen or generator is None:
        return Tensor._from_handle(fn(0, 0))
    if not (hasattr(generator, "get_state") and hasattr(generator, "set_state")):
        raise _ffi.FireError(f"Expected fire.Generator or None, got {type(generator).__name__}", code="INVALID_ARGUMENT")
    nxt = (builtins.int(generator.get_state()) + _SPLITMIX_INC) & _U64_MASK
    z = ((nxt ^ (nxt >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    out = Tensor._from_handle(fn(1, (z ^ (z >> 31)) & _U64_MASK))
    generator.set_state(nxt)
    return out

def _run_act(input: Tensor, op: str, inplace: bool, fn: Callable[[], Tensor]) -> Tensor:
    if not inplace:
        return fn()
    if memory.is_grad_enabled() and input.is_leaf and input.requires_grad:
        raise _ffi.FireError(f"a leaf Variable that requires grad is being used in an in-place operation ({op})", code="INVALID_ARGUMENT")
    with memory.no_grad():
        out = fn()
    input.copy_(out)
    return input


# 1. MemoryFormat Descriptor & Singletons
class memory_format:
    """PyTorch-compatible tensor memory layout format descriptor (`torch.memory_format`)."""
    __slots__ = ("_code", "_name")
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("cannot create 'fire.memory_format' instances directly")
    @classmethod
    def _make(cls, code: int, name: str) -> memory_format:
        obj = super().__new__(cls)
        obj._code, obj._name = code, name
        return obj
    @property
    def code(self) -> int: return self._code
    @property
    def name(self) -> str: return self._name
    def __int__(self) -> int: return self._code
    def __eq__(self, other: Any) -> bool: return self._code == other._code if isinstance(other, memory_format) else NotImplemented
    def __hash__(self) -> int: return hash((memory_format, self._code))
    def __str__(self) -> str: return self._name
    def __repr__(self) -> str: return f"fire.{self._name}"
    def __reduce__(self) -> tuple[Any, tuple[int]]: return (decode_memory_format, (self._code,))

contiguous_format = memory_format._make(0, "contiguous_format")
preserve_format = memory_format._make(1, "preserve_format")
channels_last = memory_format._make(2, "channels_last")
channels_last_3d = memory_format._make(3, "channels_last_3d")
_CODE_TO_MF: dict[int, memory_format] = {0: contiguous_format, 1: preserve_format, 2: channels_last, 3: channels_last_3d}
_NAME_TO_MF: dict[str, int] = {
    "contiguous_format": 0, "contiguous": 0, "nchw": 0, "ncdhw": 0,
    "preserve_format": 1, "preserve": 1,
    "channels_last": 2, "channelslast": 2, "nhwc": 2,
    "channels_last_3d": 3, "channelslast3d": 3, "ndhwc": 3,
}

def decode_memory_format(code: int) -> memory_format:
    fmt = _CODE_TO_MF.get(code)
    if fmt is None:
        raise _ffi.FireError(f"Unknown memory_format code: {code} (expected 0..=3)", code="INVALID_ARGUMENT")
    return fmt

def encode_memory_format(fmt: Any) -> int:
    """Encodes a `memory_format`, string name, `torch.memory_format`, or int code into `0..=3`."""
    if isinstance(fmt, memory_format): return fmt._code
    if isinstance(fmt, builtins.bool): raise _ffi.FireError("memory_format cannot be a bool", code="INVALID_ARGUMENT")
    if isinstance(fmt, builtins.int):
        if fmt in _CODE_TO_MF: return builtins.int(fmt)
        raise _ffi.FireError(f"Unknown memory_format code: {fmt} (expected 0..=3)", code="INVALID_ARGUMENT")
    if isinstance(fmt, str) or (type(fmt).__module__ == "torch" and type(fmt).__name__ == "memory_format"):
        key = str(fmt).strip().lower()
        key = key[5:] if key.startswith("fire.") else (key[6:] if key.startswith("torch.") else key)
        if key in _NAME_TO_MF: return _NAME_TO_MF[key]
        raise _ffi.FireError(f"Unknown memory_format '{fmt}'", code="INVALID_ARGUMENT")
    raise _ffi.FireError(f"Expected memory_format, str, or int, got {type(fmt).__name__}", code="INVALID_ARGUMENT")


# 2. UntypedStorage & TypedStorage (Backed by `fire_w14_tensor_untyped_storage_info_json`)
class _StorageBase:
    __slots__ = ("_tensor",)
    def _info(self) -> dict[str, Any]:
        return _ffi.take_json_string(_ffi.get_lib().fire_w14_tensor_untyped_storage_info_json(self._tensor.handle))
    def nbytes(self) -> int: return builtins.int(self._info()["nbytes"])
    @property
    def device(self) -> types_surface.device: return types_surface.normalize_device(self._info()["device"])
    @property
    def is_cuda(self) -> bool: return builtins.bool(self.device.type == "cuda")
    def data_ptr(self) -> int: return builtins.int(self._info()["data_ptr"])
    def is_pinned(self) -> bool: return builtins.bool(self._info()["is_pinned"])
    def is_shared(self) -> bool: return builtins.bool(self._info()["is_shared"])
    def storage_offset(self) -> int: return builtins.int(self._info()["storage_offset"])
    def __len__(self) -> int: return self.size()  # type: ignore[attr-defined]

class UntypedStorage(_StorageBase):
    """Untyped raw byte buffer handle mirroring `torch.UntypedStorage`."""
    __slots__ = ()
    def __init__(self, size: int | Tensor = 0, *, device: Any = None, _tensor: Tensor | None = None) -> None:
        if _tensor is not None: self._tensor = _tensor
        elif isinstance(size, Tensor): self._tensor = size
        else:
            dev = None if device is None else str(types_surface.normalize_device(device))
            self._tensor = factories.zeros((_ffi.check_size_t(_check_int(size, "size"), "size"),), dtype="u8", device=dev)
    @classmethod
    def _from_tensor(cls, t: Tensor) -> UntypedStorage:
        obj = super().__new__(cls); obj._tensor = t; return obj
    @property
    def dtype(self) -> types_surface.dtype: return types_surface.uint8
    def size(self) -> int: return self.nbytes()
    def element_size(self) -> int: return 1
    def clone(self) -> UntypedStorage: return UntypedStorage._from_tensor(self._tensor.detach().clone())
    def tolist(self) -> list[int]: return list(factories.tensor_to_bytes(self._tensor))
    def resize_(self, size: int) -> UntypedStorage:
        sz, es, cur = _ffi.check_size_t(_check_int(size, "size"), "size"), builtins.int(self._tensor.element_size()), self.nbytes()
        if es <= 0 or sz % es != 0: raise _ffi.FireError(f"UntypedStorage.resize_: size {sz} not divisible by element_size {es}", code="INVALID_ARGUMENT")
        if sz == cur: return self
        if sz > cur: self._tensor.resize_(sz // es); return self
        new_t = factories.zeros((sz // es,), dtype=str(self._tensor.dtype), device=str(self._tensor.device))
        if sz > 0 and str(self._tensor.device) != "meta":
            raw = factories.tensor_to_bytes(self._tensor)[:sz]
            if len(raw) == sz: new_t.copy_(factories.from_bytes(raw, (sz // es,), dtype=str(self._tensor.dtype), device=str(self._tensor.device)))
        self._tensor.set_(new_t); return self
    def __repr__(self) -> str:
        info = self._info()
        return f"fire.UntypedStorage(nbytes={info['nbytes']}, device='{info['device']}')"

class TypedStorage(_StorageBase):
    """Typed storage view over a backing Fire tensor mirroring `torch.TypedStorage`."""
    __slots__ = ("_dtype",)
    def __init__(self, size: int | Tensor = 0, *, dtype: Any = None, device: Any = None) -> None:
        if isinstance(size, Tensor):
            self._tensor, self._dtype = size, types_surface.normalize_dtype(size.dtype if dtype is None else dtype)
        else:
            dt = types_surface.normalize_dtype(factories._default_dtype() if dtype is None else dtype)
            dev = None if device is None else str(types_surface.normalize_device(device))
            self._tensor, self._dtype = factories.empty((_ffi.check_size_t(_check_int(size, "size"), "size"),), dtype=str(dt), device=dev), dt
    @classmethod
    def _from_tensor(cls, t: Tensor, dtype: Any = None) -> TypedStorage:
        obj = super().__new__(cls); obj._tensor, obj._dtype = t, types_surface.normalize_dtype(t.dtype if dtype is None else dtype); return obj
    @property
    def dtype(self) -> types_surface.dtype: return self._dtype
    def element_size(self) -> int: return builtins.int(self._dtype.itemsize)
    def untyped(self) -> UntypedStorage: return UntypedStorage._from_tensor(self._tensor)
    def size(self) -> int:
        es = builtins.int(self._dtype.itemsize)
        return self.nbytes() // es if es > 0 else 0
    def __repr__(self) -> str:
        info, es = self._info(), builtins.int(self._dtype.itemsize)
        return f"fire.TypedStorage(size={builtins.int(info['nbytes']) // es if es > 0 else 0}, dtype={self._dtype!r}, device='{info['device']}')"


# 3. Constants & 4. Dtype Promotion / Scalar Factory
pi, e, inf, nan, newaxis = math.pi, math.e, math.inf, math.nan, None
_DTYPE_CAT: dict[str, int] = {
    "bool": 0, "u8": 1, "i8": 1, "i16": 1, "i32": 1, "i64": 1, "u16": 1, "u32": 1, "u64": 1,
    "f8e4m3fn": 2, "f8e5m2": 2, "f16": 2, "bf16": 2, "f32": 2, "f64": 2, "c64": 3, "c128": 3,
}

def _default_float_dtype() -> types_surface.dtype:
    dt = types_surface.normalize_dtype(factories._default_dtype())
    return dt if dt.is_floating_point else types_surface.float32

def can_cast(from_: Any, to: Any) -> bool:
    """Returns True if casting `from_` to `to` is allowed under PyTorch type promotion rules."""
    return _DTYPE_CAT[str(types_surface.normalize_dtype(from_))] <= _DTYPE_CAT[str(types_surface.normalize_dtype(to))]

def _classify_rt(arg: Any) -> tuple[types_surface.dtype, int]:
    if isinstance(arg, Tensor): return (types_surface.normalize_dtype(arg.dtype), 1 if arg.ndim == 0 else 2)
    if isinstance(arg, types_surface.dtype): return (arg, 2)
    if isinstance(arg, builtins.bool): return (types_surface.bool_, 0)
    if isinstance(arg, builtins.int): return (types_surface.int64, 0)
    if isinstance(arg, builtins.float): return (_default_float_dtype(), 0)
    if isinstance(arg, builtins.complex):
        return (types_surface.complex128 if _default_float_dtype() == types_surface.float64 else types_surface.complex64, 0)
    if isinstance(arg, str) or (type(arg).__module__ == "torch" and type(arg).__name__ == "dtype"):
        return (types_surface.normalize_dtype(arg), 2)
    raise TypeError(f"result_type(): expected Tensor, dtype, or Python scalar, got {type(arg).__name__}")

def result_type(tensor1: Any, tensor2: Any) -> types_surface.dtype:
    """Returns the resulting `dtype` of arithmetic between tensors, dtypes, or Python scalars."""
    dt1, t1 = _classify_rt(tensor1)
    dt2, t2 = _classify_rt(tensor2)
    if t1 == t2: return types_surface.promote_types(dt1, dt2)
    hi_dt, lo_dt = (dt1, dt2) if t1 > t2 else (dt2, dt1)
    hi_c, lo_c = _DTYPE_CAT[str(hi_dt)], _DTYPE_CAT[str(lo_dt)]
    if hi_c >= lo_c: return hi_dt
    if lo_c == 3 and hi_c == 2:
        return types_surface.complex128 if hi_dt == types_surface.float64 else types_surface.complex64
    return lo_dt

def scalar_tensor(s: Any, *, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor:
    """Creates a 0-D tensor holding scalar `s`, defaulting to the global default dtype."""
    if not isinstance(s, (builtins.bool, builtins.int, builtins.float, builtins.complex)):
        raise TypeError(f"scalar_tensor(): expected a Python scalar, got {type(s).__name__}")
    if dtype is None:
        dt = ("c128" if _default_float_dtype() == types_surface.float64 else "c64") if isinstance(s, builtins.complex) else factories._default_dtype()
    else:
        dt = str(types_surface.normalize_dtype(dtype))
    dev = None if device is None else str(types_surface.normalize_device(device))
    return factories.tensor(s, dtype=dt, device=dev, requires_grad=requires_grad)


# 5. Storage-Mutation Top-Level Ops (`fire_w14_*`)
def _empty_layout(op: str, size: Sequence[int], arg2: Sequence[int], name2: str, ffi_name: str, dtype: Any, device: Any, requires_grad: bool) -> Tensor:
    sz, s2 = _check_int_seq(size, "size", nonneg=True), _check_int_seq(arg2, name2, nonneg=True)
    if len(sz) != len(s2):
        raise _ffi.FireError(f"{op}(): size and {name2} must have equal length", code="INVALID_ARGUMENT")
    sh_arr, ndim = _ffi.shape_array(sz)
    s2_arr, _ = _ffi.shape_array(s2)
    dt = factories._default_dtype() if dtype is None else str(types_surface.normalize_dtype(dtype))
    dev = factories._default_device() if device is None else str(types_surface.normalize_device(device))
    return factories._finish(getattr(_ffi.get_lib(), ffi_name)(sh_arr, s2_arr, ndim, _ffi.parse_dtype(dt), _ffi.parse_device(dev)), requires_grad)

def empty_strided(size: Sequence[int], stride: Sequence[int], *, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor:
    return _empty_layout("empty_strided", size, stride, "stride", "fire_w14_empty_strided", dtype, device, requires_grad)

def empty_permuted(size: Sequence[int], physical_layout: Sequence[int], *, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor:
    return _empty_layout("empty_permuted", size, physical_layout, "physical_layout", "fire_w14_empty_permuted", dtype, device, requires_grad)

def as_strided_scatter(input: Tensor, src: Tensor, size: Sequence[int], stride: Sequence[int], storage_offset: int | None = None) -> Tensor:
    _require_tensor(input, "as_strided_scatter", "input"); _require_tensor(src, "as_strided_scatter", "src")
    sz, st = _check_int_seq(size, "size", nonneg=True), _check_int_seq(stride, "stride", nonneg=True)
    if len(sz) != len(st):
        raise _ffi.FireError("as_strided_scatter(): size and stride must have equal length", code="INVALID_ARGUMENT")
    sh_arr, ndim = _ffi.shape_array(sz)
    st_arr, _ = _ffi.shape_array(st)
    off = builtins.int(input.storage_offset) if storage_offset is None else _ffi.check_size_t(_check_int(storage_offset, "storage_offset"), "storage_offset")
    return Tensor._from_handle(_ffi.get_lib().fire_w14_tensor_as_strided_scatter(input.handle, src.handle, sh_arr, st_arr, ndim, off))


# 6. Runtime Determinism, Print Options & Inspection Utilities
def use_deterministic_algorithms(mode: bool, *, warn_only: bool = False) -> None:
    global _DETERMINISTIC_ALGORITHMS, _DETERMINISTIC_WARN_ONLY
    _DETERMINISTIC_ALGORITHMS, _DETERMINISTIC_WARN_ONLY = builtins.bool(mode), builtins.bool(warn_only)

def are_deterministic_algorithms_enabled() -> bool: return _DETERMINISTIC_ALGORITHMS
def is_deterministic_algorithms_warn_only_enabled() -> bool: return _DETERMINISTIC_WARN_ONLY

def set_printoptions(precision: int | None = None, threshold: int | float | None = None, edgeitems: int | None = None, linewidth: int | None = None, profile: str | None = None, sci_mode: bool | None = None) -> None:
    if profile is not None:
        key = str(profile).strip().lower()
        if key not in _PRINT_PROFILES:
            raise ValueError(f"Unknown printoptions profile '{profile}' (expected 'default', 'short', or 'full')")
        _PRINT_OPTIONS.update(_PRINT_PROFILES[key])
    if precision is not None: _PRINT_OPTIONS["precision"] = _ffi.check_size_t(_check_int(precision, "precision"), "precision")
    if threshold is not None:
        _PRINT_OPTIONS["threshold"] = math.inf if (isinstance(threshold, builtins.float) and math.isinf(threshold) and threshold > 0) else _ffi.check_size_t(_check_int(threshold, "threshold"), "threshold")
    if edgeitems is not None: _PRINT_OPTIONS["edgeitems"] = _ffi.check_size_t(_check_int(edgeitems, "edgeitems"), "edgeitems")
    if linewidth is not None: _PRINT_OPTIONS["linewidth"] = _ffi.check_size_t(_check_int(linewidth, "linewidth"), "linewidth")
    if sci_mode is not None: _PRINT_OPTIONS["sci_mode"] = builtins.bool(sci_mode)

def numel(input: Tensor) -> int: return builtins.int(_require_tensor(input, "numel").numel)
def is_storage(obj: Any) -> bool: return isinstance(obj, (UntypedStorage, TypedStorage))

def typename(obj: Any) -> str:
    if isinstance(obj, Tensor): return str(obj.type())
    cls = builtins.type(obj)
    return cls.__name__ if cls.__module__ == "builtins" else f"{cls.__module__}.{cls.__qualname__}"


# 7. Wave 14 FFI Ops, Differentiable Norms / Chain Matmul & Top-Level Aliases
def conv_tbc(input: Tensor, weight: Tensor, bias: Tensor, pad: int = 0) -> Tensor:
    _require_tensor(input, "conv_tbc", "input"); _require_tensor(weight, "conv_tbc", "weight"); _require_tensor(bias, "conv_tbc", "bias")
    return Tensor._from_handle(_ffi.get_lib().fire_w14_conv_tbc(input.handle, weight.handle, bias.handle, _ffi.check_size_t(_check_int(pad, "pad"), "pad")))

def rrelu(input: Tensor, lower: float = 1.0 / 8.0, upper: float = 1.0 / 3.0, training: bool = False, inplace: bool = False, *, generator: Any = None) -> Tensor:
    _require_tensor(input, "rrelu")
    lo, hi, tr = _check_real(lower, "lower"), _check_real(upper, "upper"), builtins.bool(training)
    return _run_act(input, "rrelu_", inplace, lambda: _call_seeded(generator, lambda hs, sd: _ffi.get_lib().fire_w14_rrelu(input.handle, lo, hi, builtins.int(tr), hs, sd), use_gen=tr))

def threshold(input: Tensor, threshold: float, value: float, inplace: bool = False) -> Tensor:
    _require_tensor(input, "threshold")
    th, val = _check_real(threshold, "threshold"), _check_real(value, "value")
    return _run_act(input, "threshold_", inplace, lambda: Tensor._from_handle(_ffi.get_lib().fire_w14_threshold(input.handle, th, val)))

def binomial(count: Tensor, probs: Tensor, generator: Any = None) -> Tensor:
    _require_tensor(count, "binomial", "count"); _require_tensor(probs, "binomial", "probs")
    return _call_seeded(generator, lambda hs, sd: _ffi.get_lib().fire_w14_binomial(count.handle, probs.handle, hs, sd))

def poisson(input: Tensor, generator: Any = None) -> Tensor:
    _require_tensor(input, "poisson")
    return _call_seeded(generator, lambda hs, sd: _ffi.get_lib().fire_w14_poisson(input.handle, hs, sd))

def frobenius_norm(input: Tensor, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> Tensor:
    _require_tensor(input, "frobenius_norm")
    eff_dim = None if (dim is None or (isinstance(dim, Sequence) and not isinstance(dim, (str, bytes, bytearray)) and len(dim) == 0)) else dim
    if input.ndim == 0:
        if eff_dim is not None:
            ds = [eff_dim] if isinstance(eff_dim, builtins.int) and not isinstance(eff_dim, builtins.bool) else list(eff_dim)
            if len(ds) > 1 or (len(ds) == 1 and _check_int(ds[0], "dim") not in (-1, 0)):
                raise _ffi.FireError(f"frobenius_norm(): invalid dim {dim} for 0-D tensor", code="INVALID_ARGUMENT")
        return ops.abs(input)
    return ops.vector_norm(ops.abs(input) if input.is_complex() else input, ord=2.0, dim=eff_dim, keepdim=keepdim)

def nuclear_norm(input: Tensor, dim: Sequence[int] | None = None, keepdim: bool = False) -> Tensor:
    _require_tensor(input, "nuclear_norm")
    if dim is not None and (isinstance(dim, (str, bytes, bytearray)) or not isinstance(dim, Sequence) or len(dim) != 2):
        raise _ffi.FireError("nuclear_norm(): dim must be a 2-element sequence of ints", code="INVALID_ARGUMENT")
    return linalg.matrix_norm(input, ord="nuc", dim=(-2, -1) if dim is None else dim, keepdim=keepdim)

def chain_matmul(*matrices: Tensor) -> Tensor:
    if not matrices:
        raise _ffi.FireError("chain_matmul(): expected at least 1 matrix", code="INVALID_ARGUMENT")
    for idx, m in enumerate(matrices):
        _require_tensor(m, "chain_matmul", f"matrices[{idx}]")
        if m.ndim != 2:
            raise _ffi.FireError(f"chain_matmul(): expected 2-D matrices, got {m.ndim}-D at index {idx}", code="SHAPE_MISMATCH")
    return matrices[0] if len(matrices) == 1 else linalg.multi_dot(matrices)

def dist(input: Tensor, other: Tensor, p: float | int = 2) -> Tensor:
    _require_tensor(input, "dist", "input"); _require_tensor(other, "dist", "other")
    p_val = _check_real(p, "p")
    if math.isnan(p_val):
        raise _ffi.FireError("dist(): p cannot be NaN", code="INVALID_ARGUMENT")
    return linalg.norm((input - other).reshape(-1), ord=p_val)

def adjoint(input: Tensor) -> Tensor: return _require_tensor(input, "adjoint").mH
def conj_physical(input: Tensor) -> Tensor: return fft.conj(_require_tensor(input, "conj_physical")) if input.is_complex() else input.clone()
def clip_(input: Tensor, min: float | int | Tensor | None = None, max: float | int | Tensor | None = None) -> Tensor: return _require_tensor(input, "clip_").clamp_(min=min, max=max)
def fix_(input: Tensor) -> Tensor: return _require_tensor(input, "fix_").trunc_()
def swapaxes(input: Tensor, axis0: int, axis1: int) -> Tensor: return _require_tensor(input, "swapaxes").transpose(_check_int(axis0, "axis0"), _check_int(axis1, "axis1"))
def swapdims(input: Tensor, dim0: int, dim1: int) -> Tensor: return _require_tensor(input, "swapdims").transpose(_check_int(dim0, "dim0"), _check_int(dim1, "dim1"))
def permute(input: Tensor, dims: Sequence[int]) -> Tensor: return _require_tensor(input, "permute").permute(*_check_int_seq(dims, "dims"))
def reshape(input: Tensor, shape: Sequence[int]) -> Tensor: return _require_tensor(input, "reshape").reshape(_check_int_seq(shape, "shape"))
def unsqueeze(input: Tensor, dim: int) -> Tensor: return _require_tensor(input, "unsqueeze").unsqueeze(_check_int(dim, "dim"))
def flatten(input: Tensor, start_dim: int = 0, end_dim: int = -1) -> Tensor: return _require_tensor(input, "flatten").flatten(_check_int(start_dim, "start_dim"), _check_int(end_dim, "end_dim"))
def transpose(input: Tensor, dim0: int, dim1: int) -> Tensor: return _require_tensor(input, "transpose").transpose(_check_int(dim0, "dim0"), _check_int(dim1, "dim1"))
def narrow(input: Tensor, dim: int, start: int, length: int) -> Tensor: return _require_tensor(input, "narrow").narrow(_check_int(dim, "dim"), _check_int(start, "start"), _check_int(length, "length"))
def select(input: Tensor, dim: int, index: int) -> Tensor: return _require_tensor(input, "select").select(_check_int(dim, "dim"), _check_int(index, "index"))

def squeeze(input: Tensor, dim: int | Sequence[int] | None = None) -> Tensor:
    _require_tensor(input, "squeeze")
    if dim is None: return input.squeeze()
    if isinstance(dim, builtins.bool): raise _ffi.FireError("squeeze(): dim must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    if isinstance(dim, builtins.int) or hasattr(dim, "__index__"): return input.squeeze(_check_int(dim, "dim"))
    dims, rank = _check_int_seq(dim, "dim"), input.ndim
    if rank == 0:
        if len(dims) > 1 or any(d not in (-1, 0) for d in dims):
            raise _ffi.FireError(f"squeeze(): invalid dim {dim} for 0-D tensor", code="INVALID_ARGUMENT")
        return input
    seen: set[int] = set()
    for d in dims:
        ax = d + rank if d < 0 else d
        if ax < 0 or ax >= rank: raise _ffi.FireError(f"squeeze(): dim {d} out of range for rank {rank}", code="INVALID_ARGUMENT")
        if ax in seen: raise _ffi.FireError(f"squeeze(): duplicate dim {d}", code="INVALID_ARGUMENT")
        seen.add(ax)
    cur = input
    for ax in sorted(seen, reverse=True):
        if cur.shape[ax] == 1: cur = cur.squeeze(ax)
    return cur

def t(input: Tensor) -> Tensor:
    _require_tensor(input, "t")
    if input.ndim > 2:
        raise _ffi.FireError(f"t() expects a tensor with <= 2 dimensions, but self is {input.ndim}D", code="INVALID_ARGUMENT")
    return input.transpose(0, 1) if input.ndim == 2 else input

fix, absolute = ops_ext.trunc, ops.abs
is_floating_point, is_complex, is_nonzero, is_tensor = ops_math_surface.is_floating_point, ops_math_surface.is_complex, ops_math_surface.is_nonzero, ops_math_surface.is_tensor
clamp_min, clamp_max, clip, frac, positive = ops_math_surface.clamp_min, ops_math_surface.clamp_max, ops_math_surface.clip, ops_stats_scatter.frac, ops_math_surface.positive
arcsinh, arccosh, arctanh = ops_math_surface.arcsinh, ops_math_surface.arccosh, ops_math_surface.arctanh
divide, multiply, subtract, true_divide, floor_divide = ops_math_surface.divide, ops_math_surface.multiply, ops_math_surface.subtract, ops_math_surface.true_divide, ops_math_surface.floor_divide
greater, greater_equal, less, less_equal, not_equal, equal = ops_math_surface.greater, ops_math_surface.greater_equal, ops_math_surface.less, ops_math_surface.less_equal, ops_math_surface.not_equal, serialization_state.equal
concat, concatenate, unflatten = ops_math_surface.concat, ops_math_surface.concatenate, ops_longtail.unflatten
slice_scatter, select_scatter, diagonal_scatter = ops_stats_scatter.slice_scatter, ops_stats_scatter.select_scatter, ops_stats_scatter.diagonal_scatter

_EXPORT_NAMES: tuple[str, ...] = (
    "memory_format", "contiguous_format", "preserve_format", "channels_last", "channels_last_3d",
    "UntypedStorage", "TypedStorage", "pi", "e", "inf", "nan", "newaxis",
    "can_cast", "result_type", "scalar_tensor", "empty_strided", "empty_permuted", "as_strided_scatter",
    "use_deterministic_algorithms", "are_deterministic_algorithms_enabled", "is_deterministic_algorithms_warn_only_enabled",
    "set_printoptions", "is_floating_point", "is_complex", "is_nonzero", "numel", "typename", "is_tensor", "is_storage",
    "conv_tbc", "rrelu", "threshold", "binomial", "poisson",
    "frobenius_norm", "nuclear_norm", "chain_matmul", "dist", "adjoint", "conj_physical",
    "clamp_min", "clamp_max", "clip", "clip_", "fix", "fix_", "frac", "positive", "absolute",
    "arcsinh", "arccosh", "arctanh", "divide", "multiply", "subtract", "true_divide", "floor_divide",
    "greater", "greater_equal", "less", "less_equal", "not_equal", "equal", "concat", "concatenate",
    "swapaxes", "swapdims", "permute", "reshape", "squeeze", "unsqueeze", "flatten", "unflatten",
    "transpose", "t", "narrow", "select", "slice_scatter", "select_scatter", "diagonal_scatter",
)


def attach_top_level_wave14(fire_mod: Any) -> None:
    """Binds all Wave 14 top-level exports onto `fire_mod` and updates `fire_mod.__all__`."""
    g, all_list = globals(), getattr(fire_mod, "__all__", None)
    for name in _EXPORT_NAMES:
        setattr(fire_mod, name, g[name])
        if isinstance(all_list, list) and name not in all_list:
            all_list.append(name)


__all__ = [*_EXPORT_NAMES, "encode_memory_format", "decode_memory_format", "attach_top_level_wave14"]
