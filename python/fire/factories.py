"""Tensor factories, stateful RNG `Generator`, and raw-byte/PyTorch interop."""

from __future__ import annotations

import ctypes
from ctypes import c_char_p, c_float, c_int32, c_uint8, c_void_p
import struct
from typing import TYPE_CHECKING, Any, Sequence

from . import _ffi

if TYPE_CHECKING:
    from .tensor import Tensor

_STRUCT_PACK: dict[str, tuple[str, Any]] = {"f64": ("d", float), "i64": ("q", int), "i8": ("b", int)}
_STRUCT_UNPACK: dict[str, str] = {"f32": "f", "f64": "d", "i32": "i", "i64": "q", "i8": "b"}


def _tensor_cls() -> type[Tensor]:
    from .tensor import Tensor
    return Tensor


def _default_dtype() -> str: return _ffi.CODE_TO_DTYPE[_ffi.check_nonneg(_ffi.get_lib().fire_get_default_dtype())]
def _default_device() -> str: return _ffi.CODE_TO_DEVICE[_ffi.check_nonneg(_ffi.get_lib().fire_get_default_device())]
def _finish(handle: int, requires_grad: bool = False) -> Tensor:
    out = _tensor_cls()._from_handle(handle)
    if requires_grad:
        out.requires_grad_(True)
    return out


def _check_u64_result(val: int) -> int:
    ival = int(val)
    if ival == 0:
        _, msg = _ffi.last_error()
        if msg:
            _ffi.raise_last_error()
    return ival


def _infer_shape_and_flatten(data: Any) -> tuple[list[int], list[Any]]:
    if isinstance(data, (int, float, bool)):
        return ([], [data])
    if not isinstance(data, (list, tuple)):
        raise _ffi.FireError(f"Unsupported tensor data type: {type(data).__name__}", code="INVALID_ARGUMENT")
    if len(data) == 0:
        return ([0], [])
    sub_shape, first_flat = _infer_shape_and_flatten(data[0])
    flat = list(first_flat)
    for item in data[1:]:
        s, f = _infer_shape_and_flatten(item)
        if s != sub_shape:
            raise _ffi.FireError("Ragged nested sequence cannot form a tensor", code="SHAPE_MISMATCH")
        flat.extend(f)
    return ([len(data), *sub_shape], flat)


def unflatten(flat: list[Any], shape: tuple[int, ...]) -> Any:
    """Reshapes a flat Python list into nested Python lists matching `shape`."""
    if not shape:
        return flat[0] if flat else []
    if len(shape) == 1:
        return list(flat)
    stride = 1
    for d in shape[1:]:
        stride *= d
    return [unflatten(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


class Generator:
    """Stateful deterministic PRNG handle matching PyTorch's `torch.Generator`."""

    __slots__ = ("_handle",)

    def __init__(self, seed: int = 0) -> None:
        self._handle = _ffi.check_handle(_ffi.get_lib().fire_generator_new(int(seed) & 0xFFFFFFFFFFFFFFFF))

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_generator_free(h)
            except Exception:
                pass

    @property
    def handle(self) -> int: return self._handle

    def manual_seed(self, seed: int) -> Generator:
        _ffi.check_status(_ffi.get_lib().fire_generator_manual_seed(self._handle, int(seed) & 0xFFFFFFFFFFFFFFFF))
        return self

    def initial_seed(self) -> int: return _check_u64_result(_ffi.get_lib().fire_generator_initial_seed(self._handle))
    def get_state(self) -> int: return _check_u64_result(_ffi.get_lib().fire_generator_get_state(self._handle))

    def set_state(self, state: int) -> Generator:
        _ffi.check_status(_ffi.get_lib().fire_generator_set_state(self._handle, int(state) & 0xFFFFFFFFFFFFFFFF))
        return self

    def __repr__(self) -> str: return f"fire.Generator(handle={self._handle})"


def tensor_to_bytes(t: Tensor) -> bytes:
    """Returns contiguous row-major raw little-endian bytes for `t`."""
    dt = t.dtype
    elem_size = _ffi.DTYPE_BYTE_SIZE.get(dt)
    if elem_size is None:
        raise _ffi.FireError(f"Unsupported dtype for to_bytes: {dt}", code="DTYPE_MISMATCH")
    nbytes = t.numel * elem_size
    if nbytes == 0:
        return b""
    buf = bytearray(nbytes)
    raw_arr = (c_uint8 * nbytes).from_buffer(buf)
    written = _ffi.check_nonneg(
        _ffi.get_lib().fire_tensor_copy_to_bytes(t.handle, c_void_p(ctypes.addressof(raw_arr)), nbytes)
    )
    return bytes(buf[:written])


def tensor_flat_values(t: Tensor) -> list[Any]:
    """Extracts all elements of `t` into a flat Python list preserving exact dtype values."""
    n = t.numel
    if n == 0:
        return []
    dt = t.dtype
    if dt in ("f16", "bf16", "f8e4m3fn", "f8e5m2"):
        buf_f = (c_float * n)()
        written = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_copy_to_f32(t.handle, buf_f, n))
        return [float(buf_f[i]) for i in range(written)]
    raw = tensor_to_bytes(t)
    fmt = _STRUCT_UNPACK.get(dt)
    if fmt is not None:
        return list(struct.unpack(f"<{n}{fmt}", raw))
    if dt == "u8":
        return list(raw)
    if dt == "bool":
        return [b != 0 for b in raw]
    buf_f = (c_float * n)()
    written = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_copy_to_f32(t.handle, buf_f, n))
    return [float(buf_f[i]) for i in range(written)]


def tensor_to_impl(
    t: Tensor,
    device_or_dtype: str | None = None,
    *,
    device: str | None = None,
    dtype: str | None = None,
) -> Tensor:
    """Transfers `t` to `device`, casts to `dtype`, or both (avoiding GPU fallback on CPU transfer)."""
    target_device = device
    target_dtype = dtype
    if device_or_dtype is not None:
        key = str(device_or_dtype).strip().lower()
        if key in _ffi.DEVICE_TO_CODE:
            if target_device is not None:
                raise _ffi.FireError("Duplicate device argument in to()", code="INVALID_ARGUMENT")
            target_device = key
        elif key in _ffi.DTYPE_TO_CODE:
            if target_dtype is not None:
                raise _ffi.FireError("Duplicate dtype argument in to()", code="INVALID_ARGUMENT")
            target_dtype = key
        else:
            raise _ffi.FireError(f"Unknown device or dtype '{device_or_dtype}'", code="INVALID_ARGUMENT")
    tensor_cls = _tensor_cls()
    out = t
    if target_device is not None and target_dtype is not None and target_device.strip().lower() == "cpu":
        out = tensor_cls._from_handle(_ffi.get_lib().fire_tensor_to_device(out.handle, _ffi.parse_device(target_device)))
        return tensor_cls._from_handle(_ffi.get_lib().fire_tensor_to_dtype(out.handle, _ffi.parse_dtype(target_dtype)))
    if target_dtype is not None:
        out = tensor_cls._from_handle(_ffi.get_lib().fire_tensor_to_dtype(out.handle, _ffi.parse_dtype(target_dtype)))
    if target_device is not None:
        out = tensor_cls._from_handle(_ffi.get_lib().fire_tensor_to_device(out.handle, _ffi.parse_device(target_device)))
    return out


def from_bytes(
    data: bytes | bytearray | memoryview,
    shape: Sequence[int],
    *,
    dtype: str | None = None,
    device: str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Creates a `fire.Tensor` from raw little-endian bytes for `dtype` on `device`."""
    raw = data if isinstance(data, bytes) else bytes(data)
    sh_arr, rank = _ffi.shape_array(shape)
    ptr = ctypes.cast(c_char_p(raw), c_void_p) if raw else None
    dt = _default_dtype() if dtype is None else dtype
    dev = _default_device() if device is None else device
    handle = _ffi.get_lib().fire_tensor_from_bytes(
        ptr, len(raw), sh_arr, rank, _ffi.parse_dtype(dt), _ffi.parse_device(dev)
    )
    return _finish(handle, requires_grad)


def tensor(
    data: Any,
    *,
    dtype: str | None = None,
    device: str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Creates a detached leaf `fire.Tensor` copy from sequences, scalars, `fire.Tensor`, or `torch.Tensor`."""
    tensor_cls = _tensor_cls()
    dev = _default_device() if device is None else device
    if isinstance(data, tensor_cls):
        out = data.detach().clone()
        target_dev = dev if out.device != dev else None
        if target_dev is not None or dtype is not None:
            out = out.to(device=target_dev, dtype=dtype)
        return out.requires_grad_(True) if requires_grad else out
    if type(data).__module__.startswith("torch") and hasattr(data, "detach"):
        out = from_torch(data, device=dev, requires_grad=False)
        if dtype is not None:
            out = out.to(dtype=dtype)
        return out.requires_grad_(True) if requires_grad else out

    shape, flat = _infer_shape_and_flatten(data)
    dev_code = _ffi.parse_device(dev)
    sh_arr, rank = _ffi.shape_array(shape)
    if dtype is None:
        if flat and all(isinstance(v, bool) for v in flat):
            dt = "bool"
        elif flat and all(isinstance(v, int) for v in flat):
            dt = "i64"
        else:
            dt = _default_dtype()
    else:
        dt = dtype.strip().lower()
    dt_code = _ffi.parse_dtype(dt)
    canon_dt = _ffi.CODE_TO_DTYPE[dt_code]

    if canon_dt == "f32":
        buf_f = (c_float * len(flat))(*[float(v) for v in flat]) if flat else None
        return _finish(_ffi.get_lib().fire_tensor_from_f32(buf_f, len(flat), sh_arr, rank, dev_code), requires_grad)
    if canon_dt == "i32":
        buf_i = (c_int32 * len(flat))(*[int(v) for v in flat]) if flat else None
        return _finish(_ffi.get_lib().fire_tensor_from_i32(buf_i, len(flat), sh_arr, rank, dev_code), requires_grad)
    pack_spec = _STRUCT_PACK.get(canon_dt)
    if pack_spec is not None:
        fmt, conv = pack_spec
        raw = struct.pack(f"<{len(flat)}{fmt}", *[conv(v) for v in flat]) if flat else b""
        return from_bytes(raw, shape, dtype=canon_dt, device=dev, requires_grad=requires_grad)
    if canon_dt == "u8":
        return from_bytes(bytes(int(v) & 0xFF for v in flat), shape, dtype="u8", device=dev, requires_grad=requires_grad)
    if canon_dt == "bool":
        return from_bytes(bytes(1 if v else 0 for v in flat), shape, dtype="bool", device=dev, requires_grad=requires_grad)
    buf_f = (c_float * len(flat))(*[float(v) for v in flat]) if flat else None
    out = tensor_cls._from_handle(_ffi.get_lib().fire_tensor_from_f32(buf_f, len(flat), sh_arr, rank, dev_code)).to(dtype=canon_dt)
    return out.requires_grad_(True) if requires_grad else out


def empty(shape: Sequence[int], *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    dt, dev = (_default_dtype() if dtype is None else dtype), (_default_device() if device is None else device)
    return _finish(_ffi.get_lib().fire_tensor_empty(sh_arr, rank, _ffi.parse_dtype(dt), _ffi.parse_device(dev)), requires_grad)

def empty_like(t: Tensor, *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    dt_code = _ffi.parse_dtype(t.dtype if dtype is None else dtype)
    dev_code = _ffi.parse_device(t.device if device is None else device)
    return _finish(_ffi.get_lib().fire_tensor_empty_like(t.handle, dt_code, dev_code), requires_grad)

def zeros(shape: Sequence[int], *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    dt, dev = (_default_dtype() if dtype is None else dtype), (_default_device() if device is None else device)
    return _finish(_ffi.get_lib().fire_tensor_zeros(sh_arr, rank, _ffi.parse_dtype(dt), _ffi.parse_device(dev)), requires_grad)

def zeros_like(t: Tensor, *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    return zeros(t.shape, dtype=dtype or t.dtype, device=device or t.device, requires_grad=requires_grad)

def ones(shape: Sequence[int], *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    dt, dev = (_default_dtype() if dtype is None else dtype), (_default_device() if device is None else device)
    return _finish(_ffi.get_lib().fire_tensor_ones(sh_arr, rank, _ffi.parse_dtype(dt), _ffi.parse_device(dev)), requires_grad)

def ones_like(t: Tensor, *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    return ones(t.shape, dtype=dtype or t.dtype, device=device or t.device, requires_grad=requires_grad)

def full(shape: Sequence[int], fill_value: float | int | bool, *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    dt, dev = (_default_dtype() if dtype is None else dtype), (_default_device() if device is None else device)
    dt_code, dev_code = _ffi.parse_dtype(dt), _ffi.parse_device(dev)
    if _ffi.is_exact_int(fill_value) and _ffi.CODE_TO_DTYPE[dt_code] in _ffi.INT_DTYPES:
        handle = _ffi.get_lib().fire_tensor_full_i64(sh_arr, rank, fill_value, dt_code, dev_code)
    else:
        handle = _ffi.get_lib().fire_tensor_full_dtype(sh_arr, rank, float(fill_value), dt_code, dev_code)
    return _finish(handle, requires_grad)

def full_like(t: Tensor, fill_value: float | int | bool, *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    return full(t.shape, fill_value, dtype=dtype or t.dtype, device=device or t.device, requires_grad=requires_grad)

def arange(start: float | int, end: float | int | None = None, step: float | int = 1, *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    s_val, e_val = (0, start) if end is None else (start, end)
    all_ints = _ffi.is_exact_int(s_val) and _ffi.is_exact_int(e_val) and _ffi.is_exact_int(step)
    dt_code = _ffi.parse_dtype(("i64" if all_ints else _default_dtype()) if dtype is None else dtype)
    dev_code = _ffi.parse_device(_default_device() if device is None else device)
    if all_ints and _ffi.CODE_TO_DTYPE[dt_code] in _ffi.INT_DTYPES:
        handle = _ffi.get_lib().fire_tensor_arange_i64(s_val, e_val, step, dt_code, dev_code)
    else:
        handle = _ffi.get_lib().fire_tensor_arange(float(s_val), float(e_val), float(step), dt_code, dev_code)
    return _finish(handle, requires_grad)

def linspace(start: float | int, end: float | int, steps: int, *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    n = int(steps)
    if n < 0:
        raise _ffi.FireError(f"linspace steps must be non-negative, got {n}", code="INVALID_ARGUMENT")
    dt, dev = (_default_dtype() if dtype is None else dtype), (_default_device() if device is None else device)
    handle = _ffi.get_lib().fire_tensor_linspace(float(start), float(end), n, _ffi.parse_dtype(dt), _ffi.parse_device(dev))
    return _finish(handle, requires_grad)

def rand(shape: Sequence[int], *, generator: Generator | None = None, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    gh = 0 if generator is None else generator.handle
    dt, dev = (_default_dtype() if dtype is None else dtype), (_default_device() if device is None else device)
    out = _tensor_cls()._from_handle(_ffi.get_lib().fire_tensor_rand_gen(sh_arr, rank, gh, _ffi.parse_device(dev)))
    canon = _ffi.CODE_TO_DTYPE[_ffi.parse_dtype(dt)]
    if canon != "f32":
        out = out.to(dtype=canon)
    return out.requires_grad_(True) if requires_grad else out

def randn(shape: Sequence[int], *, seed: int | None = None, generator: Generator | None = None, dtype: str | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    dt, dev = (_default_dtype() if dtype is None else dtype), (_default_device() if device is None else device)
    dev_code = _ffi.parse_device(dev)
    if seed is not None and generator is not None:
        raise _ffi.FireError("Cannot specify both seed and generator in randn()", code="INVALID_ARGUMENT")
    if seed is None:
        gh = 0 if generator is None else generator.handle
        handle = _ffi.get_lib().fire_tensor_randn_gen(sh_arr, rank, gh, dev_code)
    else:
        handle = _ffi.get_lib().fire_tensor_randn(sh_arr, rank, int(seed) & 0xFFFFFFFFFFFFFFFF, dev_code)
    out = _tensor_cls()._from_handle(handle)
    canon = _ffi.CODE_TO_DTYPE[_ffi.parse_dtype(dt)]
    if canon != "f32":
        out = out.to(dtype=canon)
    return out.requires_grad_(True) if requires_grad else out

def randint(low: int, high: int | Sequence[int] | None = None, size: Sequence[int] | None = None, *, dtype: str = "i64", generator: Generator | None = None, device: str | None = None) -> Tensor:
    if isinstance(high, (list, tuple)):
        lo, hi, shape = 0, int(low), high
    elif high is None:
        if size is None:
            raise _ffi.FireError("randint requires shape/size", code="INVALID_ARGUMENT")
        lo, hi, shape = 0, int(low), size
    else:
        if size is None:
            raise _ffi.FireError("randint requires shape/size", code="INVALID_ARGUMENT")
        lo, hi, shape = int(low), int(high), size
    sh_arr, rank = _ffi.shape_array(shape)
    gh = 0 if generator is None else generator.handle
    dev = _default_device() if device is None else device
    return _finish(_ffi.get_lib().fire_tensor_randint_gen(sh_arr, rank, lo, hi, _ffi.parse_dtype(dtype), gh, _ffi.parse_device(dev)))

def bernoulli(shape: Sequence[int], p: float = 0.5, *, dtype: str | None = None, generator: Generator | None = None, device: str | None = None) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    gh = 0 if generator is None else generator.handle
    dt, dev = (_default_dtype() if dtype is None else dtype), (_default_device() if device is None else device)
    return _finish(_ffi.get_lib().fire_tensor_bernoulli_gen(sh_arr, rank, float(p), _ffi.parse_dtype(dt), gh, _ffi.parse_device(dev)))


def _torch_dtype_pairs(torch_mod: Any) -> tuple[tuple[str, Any], ...]:
    pairs: list[tuple[str, Any]] = [
        ("f32", torch_mod.float32), ("f64", torch_mod.float64), ("f16", torch_mod.float16),
        ("bf16", torch_mod.bfloat16), ("i32", torch_mod.int32), ("i64", torch_mod.int64),
        ("i8", torch_mod.int8), ("u8", torch_mod.uint8), ("bool", torch_mod.bool),
    ]
    if hasattr(torch_mod, "float8_e4m3fn"):
        pairs.append(("f8e4m3fn", torch_mod.float8_e4m3fn))
    if hasattr(torch_mod, "float8_e5m2"):
        pairs.append(("f8e5m2", torch_mod.float8_e5m2))
    return tuple(pairs)


def from_torch(t: Any, *, device: str = "cpu", requires_grad: bool | None = None) -> Tensor:
    """Converts a `torch.Tensor` into a `fire.Tensor` via raw contiguous bytes preserving exact dtype."""
    import torch

    torch_to_fire = {td: name for name, td in _torch_dtype_pairs(torch)}
    cpu_t = t.detach().cpu().contiguous()
    dt_name = torch_to_fire.get(cpu_t.dtype)
    if dt_name is None:
        raise _ffi.FireError(f"Unsupported torch dtype: {cpu_t.dtype}", code="DTYPE_MISMATCH")
    nbytes = int(cpu_t.numel()) * int(cpu_t.element_size())
    raw = ctypes.string_at(int(cpu_t.data_ptr()), nbytes) if nbytes > 0 else b""
    req = bool(t.requires_grad) if requires_grad is None else bool(requires_grad)
    return from_bytes(raw, list(cpu_t.shape), dtype=dt_name, device=device, requires_grad=req)


def to_torch_impl(t: Tensor) -> Any:
    """Converts a `fire.Tensor` to a CPU `torch.Tensor` via raw bytes preserving exact dtype."""
    import torch

    fire_to_torch = dict(_torch_dtype_pairs(torch))
    dt_name = t.dtype
    dt = fire_to_torch.get(dt_name)
    if dt is None:
        raise _ffi.FireError(f"Unsupported dtype for to_torch: {dt_name}", code="DTYPE_MISMATCH")
    shape = t.shape
    nbytes = t.numel * _ffi.DTYPE_BYTE_SIZE[dt_name]
    if nbytes == 0:
        return torch.empty(shape, dtype=dt)
    buf = bytearray(nbytes)
    raw_arr = (c_uint8 * nbytes).from_buffer(buf)
    _ffi.check_nonneg(
        _ffi.get_lib().fire_tensor_copy_to_bytes(t.handle, c_void_p(ctypes.addressof(raw_arr)), nbytes)
    )
    return torch.frombuffer(buf, dtype=dt).reshape(shape)


def finfo(dtype: str | Tensor) -> Any:
    from . import fp8
    return fp8.finfo(dtype)
def iinfo(dtype: str | Tensor) -> Any:
    from . import fp8
    return fp8.iinfo(dtype)
def from_numpy(ndarray: Any) -> Tensor:
    from . import dlpack
    return dlpack.from_numpy(ndarray)
def from_dlpack(ext_tensor: Any) -> Tensor:
    from . import dlpack
    return dlpack.from_dlpack(ext_tensor)
