"""PyTorch-compatible `dtype`, `device`, and `Size` value types for Fire.

`dtype` and `device` subclass `str` and `Size` subclasses `tuple`, preserving full backwards
compatibility with Fire's canonical string/tuple conventions (`x.dtype == "f32"`,
`x.device == "cpu"`, `x.shape == (2, 3)`, matching hashes) while exposing PyTorch attributes
and aliases (`fire.float32`, `fire.device("cuda", 0)`, `fire.Size([2, 3]).numel()`).
"""

from __future__ import annotations

import builtins
import math
import operator
from typing import Any, Iterable, overload

from . import _ffi

# Canonical Fire dtype metadata: canonical_str -> (torch_name, is_floating_point, is_complex, is_signed, itemsize)
_DTYPE_META: dict[str, tuple[str, bool, bool, bool, int]] = {
    "f32": ("float32", True, False, True, 4),
    "f64": ("float64", True, False, True, 8),
    "f16": ("float16", True, False, True, 2),
    "bf16": ("bfloat16", True, False, True, 2),
    "i64": ("int64", False, False, True, 8),
    "i32": ("int32", False, False, True, 4),
    "i8": ("int8", False, False, True, 1),
    "u8": ("uint8", False, False, False, 1),
    "bool": ("bool", False, False, False, 1),
    "c64": ("complex64", False, True, True, 8),
    "c128": ("complex128", False, True, True, 16),
    "f8e4m3fn": ("float8_e4m3fn", True, False, True, 1),
    "f8e5m2": ("float8_e5m2", True, False, True, 1),
}


class dtype(str):
    """PyTorch-compatible dtype descriptor subclassing Fire's canonical dtype `str`."""

    __slots__ = ()

    @classmethod
    def _make_canonical(cls, canonical: str) -> dtype:
        return super().__new__(cls, canonical)

    def __new__(cls, value: Any) -> dtype:
        return normalize_dtype(value)

    @property
    def _torch_name(self) -> str:
        return _DTYPE_META[str(self)][0]

    @property
    def name(self) -> str:
        """PyTorch-style dtype name (e.g. `'float32'`, `'bfloat16'`, `'int64'`)."""
        return _DTYPE_META[str(self)][0]

    @property
    def is_floating_point(self) -> bool:
        """True for real floating-point dtypes (`float32`, `float64`, `float16`, `bfloat16`, FP8)."""
        return _DTYPE_META[str(self)][1]

    @property
    def is_complex(self) -> bool:
        """True for complex floating-point dtypes (`complex64`, `complex128`)."""
        return _DTYPE_META[str(self)][2]

    @property
    def is_signed(self) -> bool:
        """True for signed numeric dtypes (all floats, complex, and signed ints; False for `uint8`/`bool`)."""
        return _DTYPE_META[str(self)][3]

    @property
    def itemsize(self) -> int:
        """Element size in bytes."""
        return _DTYPE_META[str(self)][4]

    def __repr__(self) -> str:
        return f"fire.{self._torch_name}"

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (normalize_dtype, (str(self),))


# Canonical singleton instances
float32: dtype = dtype._make_canonical("f32")
float64: dtype = dtype._make_canonical("f64")
float16: dtype = dtype._make_canonical("f16")
bfloat16: dtype = dtype._make_canonical("bf16")
int64: dtype = dtype._make_canonical("i64")
int32: dtype = dtype._make_canonical("i32")
int8: dtype = dtype._make_canonical("i8")
uint8: dtype = dtype._make_canonical("u8")
bool_: dtype = dtype._make_canonical("bool")
complex64: dtype = dtype._make_canonical("c64")
complex128: dtype = dtype._make_canonical("c128")
float8_e4m3fn: dtype = dtype._make_canonical("f8e4m3fn")
float8_e5m2: dtype = dtype._make_canonical("f8e5m2")

# PyTorch aliases (trailing underscores avoid shadowing Python builtins inside this module)
float_: dtype = float32
double: dtype = float64
half: dtype = float16
long: dtype = int64
int_: dtype = int32
cfloat: dtype = complex64
cdouble: dtype = complex128

CANONICAL_DTYPES: dict[str, dtype] = {
    "f32": float32,
    "f64": float64,
    "f16": float16,
    "bf16": bfloat16,
    "i64": int64,
    "i32": int32,
    "i8": int8,
    "u8": uint8,
    "bool": bool_,
    "c64": complex64,
    "c128": complex128,
    "f8e4m3fn": float8_e4m3fn,
    "f8e5m2": float8_e5m2,
}

# Re-export table for `fire.__init__` (includes builtin-named PyTorch aliases `float`, `int`, `bool`)
DTYPE_EXPORTS: dict[str, dtype] = {
    "float32": float32,
    "float": float32,
    "float64": float64,
    "double": float64,
    "float16": float16,
    "half": float16,
    "bfloat16": bfloat16,
    "int64": int64,
    "long": int64,
    "int32": int32,
    "int": int32,
    "int8": int8,
    "uint8": uint8,
    "bool": bool_,
    "complex64": complex64,
    "cfloat": complex64,
    "complex128": complex128,
    "cdouble": complex128,
    "float8_e4m3fn": float8_e4m3fn,
    "float8_e5m2": float8_e5m2,
}

_DTYPE_ALIASES: dict[str, dtype] = {
    **CANONICAL_DTYPES,
    **DTYPE_EXPORTS,
    "f8e4m3": float8_e4m3fn,
    "f8_e4m3": float8_e4m3fn,
    "f8_e4m3fn": float8_e4m3fn,
    "f8_e5m2": float8_e5m2,
}

_PYTHON_TYPE_TO_DTYPE: dict[builtins.type, dtype] = {
    builtins.float: float32,
    builtins.int: int64,
    builtins.bool: bool_,
    builtins.complex: complex64,
}


def normalize_dtype(dt: Any) -> dtype:
    """Normalizes a Fire `dtype`, canonical/PyTorch string, or Python numeric type to a `dtype`."""
    if isinstance(dt, dtype):
        return dt
    if isinstance(dt, builtins.type) and dt in _PYTHON_TYPE_TO_DTYPE:
        return _PYTHON_TYPE_TO_DTYPE[dt]
    if isinstance(dt, str):
        key = dt.strip().lower()
        if key.startswith("fire."):
            key = key[5:]
        elif key.startswith("torch."):
            key = key[6:]
        resolved = _DTYPE_ALIASES.get(key)
        if resolved is not None:
            return resolved
        raise _ffi.FireError(f"Unknown dtype '{dt}'", code="DTYPE_MISMATCH")
    if builtins.type(dt).__module__ == "torch" and builtins.type(dt).__name__ == "dtype":
        return normalize_dtype(str(dt))
    raise _ffi.FireError(f"Unknown dtype '{dt!r}'", code="DTYPE_MISMATCH")


_DEVICE_TYPE_ALIASES: dict[str, str] = {
    "cpu": "cpu",
    "igpu": "igpu",
    "gpu": "igpu",
    "opencl": "igpu",
    "meta": "meta",
    "cuda": "cuda",
    "rocm": "rocm",
    "hip": "rocm",
}
_INDEXED_DEVICE_TYPES: frozenset[str] = frozenset({"cuda", "rocm"})


def _parse_device_index(val: Any) -> int:
    if isinstance(val, builtins.bool) or not isinstance(val, builtins.int):
        raise _ffi.FireError(f"Device index must be an int, got {val!r}", code="INVALID_ARGUMENT")
    if val < 0:
        raise _ffi.FireError(f"Device index must be non-negative, got {val}", code="INVALID_ARGUMENT")
    return builtins.int(val)


def _canonicalize_device(dev_type: Any, index: int | None) -> str:
    if isinstance(dev_type, device):
        if index is None:
            return str(dev_type)
        if dev_type.index is not None:
            raise _ffi.FireError(
                f"Device '{dev_type}' already includes an index; cannot also pass index={index}",
                code="INVALID_ARGUMENT",
            )
        return _canonicalize_device(dev_type.type, index)

    if isinstance(dev_type, builtins.int) and not isinstance(dev_type, builtins.bool):
        if index is not None:
            raise _ffi.FireError(
                "Cannot pass both an integer CUDA ordinal and an explicit index",
                code="INVALID_ARGUMENT",
            )
        return f"cuda:{_parse_device_index(dev_type)}"

    if not isinstance(dev_type, str):
        duck_type = getattr(dev_type, "type", None)
        if isinstance(duck_type, str):
            duck_idx = getattr(dev_type, "index", None)
            if index is not None and duck_idx is not None:
                raise _ffi.FireError(
                    f"Device '{dev_type}' already includes an index; cannot also pass index={index}",
                    code="INVALID_ARGUMENT",
                )
            return _canonicalize_device(duck_type, duck_idx if index is None else index)
        raise _ffi.FireError(f"Unknown device '{dev_type!r}'", code="INVALID_ARGUMENT")

    raw = dev_type.strip().lower()
    if not raw:
        raise _ffi.FireError("Device specification cannot be empty", code="INVALID_ARGUMENT")

    parsed_idx: int | None = None
    if ":" in raw:
        if index is not None:
            raise _ffi.FireError(
                f"Device '{dev_type}' must not include an index when index={index} is passed explicitly",
                code="INVALID_ARGUMENT",
            )
        parts = raw.split(":")
        if len(parts) != 2 or not parts[1].isascii() or not parts[1].isdigit():
            raise _ffi.FireError(f"Invalid device specification '{dev_type}'", code="INVALID_ARGUMENT")
        raw, parsed_idx = parts[0], builtins.int(parts[1])
    elif index is not None:
        parsed_idx = _parse_device_index(index)

    canon_type = _DEVICE_TYPE_ALIASES.get(raw)
    if canon_type is None:
        raise _ffi.FireError(f"Unknown device '{dev_type}'", code="INVALID_ARGUMENT")

    if canon_type in _INDEXED_DEVICE_TYPES:
        return canon_type if parsed_idx is None else f"{canon_type}:{parsed_idx}"
    if parsed_idx is not None and parsed_idx != 0:
        raise _ffi.FireError(
            f"Device '{canon_type}' does not support ordinal {parsed_idx}",
            code="INVALID_ARGUMENT",
        )
    return canon_type


class device(str):
    """PyTorch-compatible device descriptor subclassing Fire's canonical device `str`."""

    __slots__ = ()

    def __new__(cls, type: str | int | device, index: int | None = None) -> device:
        return super().__new__(cls, _canonicalize_device(type, index))

    @property
    def type(self) -> str:
        """Canonical backend type (`'cpu'`, `'igpu'`, `'meta'`, `'cuda'`, `'rocm'`)."""
        return str.split(self, ":", 1)[0]

    @property
    def index(self) -> int | None:  # type: ignore[override]
        """Device ordinal for indexed accelerators (e.g. `0` for `'cuda:0'`), else `None`."""
        parts = str.split(self, ":", 1)
        return builtins.int(parts[1]) if len(parts) == 2 else None

    def __repr__(self) -> str:
        idx = self.index
        if idx is None:
            return f"device(type='{self.type}')"
        return f"device(type='{self.type}', index={idx})"

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (device, (str(self),))


def normalize_device(dev: Any) -> device:
    """Normalizes a device string, CUDA ordinal `int`, or `device` instance to a `device`."""
    if isinstance(dev, device):
        return dev
    return device(dev)


class Size(tuple):
    """PyTorch-compatible tensor shape tuple subclass with `.numel()` and `fire.Size([...])` repr."""

    __slots__ = ()

    def __new__(cls, iterable: Iterable[int] = ()) -> Size:
        dims: list[int] = []
        for dim in iterable:
            if isinstance(dim, builtins.bool):
                raise TypeError(f"Size dimension must be an integer, got bool ({dim!r})")
            dims.append(builtins.int(operator.index(dim)))
        return super().__new__(cls, dims)

    def numel(self) -> int:
        """Returns the total number of elements (`1` for a 0-D empty `Size()`)."""
        return math.prod(self)

    @overload
    def __getitem__(self, key: int) -> int: ...

    @overload
    def __getitem__(self, key: slice) -> Size: ...

    def __getitem__(self, key: int | slice) -> int | Size:
        res = super().__getitem__(key)
        return Size(res) if isinstance(key, slice) else res

    def __add__(self, other: Any) -> Size:
        if isinstance(other, tuple):
            return Size(super().__add__(other))
        return NotImplemented

    def __radd__(self, other: Any) -> Size:
        if isinstance(other, tuple):
            return Size(tuple.__add__(other, self))
        return NotImplemented

    def __mul__(self, count: Any) -> Size:
        if isinstance(count, builtins.int) and not isinstance(count, builtins.bool):
            return Size(super().__mul__(count))
        return NotImplemented

    def __rmul__(self, count: Any) -> Size:
        return self.__mul__(count)

    def __repr__(self) -> str:
        return f"fire.Size({list(self)})"

    def __reduce__(self) -> tuple[Any, tuple[tuple[int, ...]]]:
        return (Size, (tuple(self),))


__all__ = [
    "dtype", "device", "Size",
    "normalize_dtype", "normalize_device",
    "CANONICAL_DTYPES", "DTYPE_EXPORTS",
    "float32", "float_", "float64", "double", "float16", "half", "bfloat16",
    "int64", "long", "int32", "int_", "int8", "uint8", "bool_",
    "complex64", "cfloat", "complex128", "cdouble",
    "float8_e4m3fn", "float8_e5m2",
]
