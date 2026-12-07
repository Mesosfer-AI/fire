"""PyTorch-compatible numerical assertion and test tensor utilities (`fire.testing`)."""

from __future__ import annotations

import cmath
from collections.abc import Mapping, Sequence
import ctypes
from ctypes import c_uint8, c_void_p
import math
import random
import struct
import sys
from typing import Any, Callable

from . import _ffi, factories, fft, types_surface
from .tensor import Tensor

_DTYPE_TOLERANCES: dict[str, tuple[float, float]] = {
    "f16": (1e-3, 1e-5), "bf16": (1.6e-2, 1e-5), "f32": (1.3e-6, 1e-5), "f64": (1e-7, 1e-7),
    "c64": (1.3e-6, 1e-5), "c128": (1e-7, 1e-7), "f8e4m3fn": (1e-1, 1e-2), "f8e5m2": (1e-1, 1e-2),
    "i64": (0.0, 0.0), "i32": (0.0, 0.0), "i16": (0.0, 0.0), "i8": (0.0, 0.0),
    "u64": (0.0, 0.0), "u32": (0.0, 0.0), "u16": (0.0, 0.0), "u8": (0.0, 0.0), "bool": (0.0, 0.0),
}
_INT_BOUNDS: dict[str, tuple[int, int, str]] = {
    "i8": (-128, 127, "b"), "u8": (0, 255, "B"),
    "i16": (-32768, 32767, "h"), "u16": (0, 65535, "H"),
    "i32": (-(1 << 31), (1 << 31) - 1, "i"), "u32": (0, (1 << 32) - 1, "I"),
    "i64": (-(1 << 63), (1 << 63) - 1, "q"), "u64": (0, (1 << 64) - 1, "Q"),
}
_BYTE_SIZES: dict[str, int] = {
    "f32": 4, "f64": 8, "f16": 2, "bf16": 2, "f8e4m3fn": 1, "f8e5m2": 1,
    "c64": 8, "c128": 16, "bool": 1,
    "i8": 1, "u8": 1, "i16": 2, "u16": 2, "i32": 4, "u32": 4, "i64": 8, "u64": 8,
}
_COMPLEX_DTYPES: frozenset[str] = frozenset({"c64", "c128"})
_FLOAT_DTYPES: frozenset[str] = frozenset({"f16", "bf16", "f32", "f64", "f8e4m3fn", "f8e5m2"})


def _fail(default_msg: str, msg: str | Callable[[str], str] | None) -> None:
    raise AssertionError(msg(default_msg) if callable(msg) else (default_msg if msg is None else str(msg)))


def _validate_tolerances(rtol: float | None, atol: float | None) -> tuple[float, float] | None:
    if (rtol is None) != (atol is None):
        raise ValueError("Both 'rtol' and 'atol' must be specified or omitted together.")
    if rtol is None:
        return None
    if isinstance(rtol, bool) or isinstance(atol, bool) or not isinstance(rtol, (int, float)) or not isinstance(atol, (int, float)):
        raise ValueError(f"'rtol' and 'atol' must be real numbers, got rtol={rtol!r}, atol={atol!r}")
    rf, af = float(rtol), float(atol)
    if not math.isfinite(rf) or not math.isfinite(af) or rf < 0.0 or af < 0.0:
        raise ValueError(f"'rtol' and 'atol' must be finite and non-negative, got rtol={rtol!r}, atol={atol!r}")
    return (rf, af)


def _resolve_tolerances(dt_a: str, dt_e: str, explicit: tuple[float, float] | None) -> tuple[float, float]:
    if explicit is not None:
        return explicit
    ra, aa = _DTYPE_TOLERANCES.get(dt_a, (1.3e-6, 1e-5))
    re, ae = _DTYPE_TOLERANCES.get(dt_e, (1.3e-6, 1e-5))
    return (max(ra, re), max(aa, ae))


def _unravel_index(flat_idx: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    coords = [0] * len(shape)
    rem = flat_idx
    for ax in range(len(shape) - 1, -1, -1):
        coords[ax], rem = rem % shape[ax], rem // shape[ax]
    return tuple(coords)


def _copy_raw_bytes(t: Tensor, dt: str) -> bytes:
    n = t.numel
    if n == 0:
        return b""
    cpu_t = t if str(t.device) == "cpu" else t.to("cpu")
    nbytes = n * _BYTE_SIZES[dt]
    buf = bytearray(nbytes)
    arr = (c_uint8 * nbytes).from_buffer(buf)
    written = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_copy_to_bytes(cpu_t.handle, c_void_p(ctypes.addressof(arr)), nbytes))
    return bytes(buf[:written])


def _extract_flat(t: Tensor) -> list[Any]:
    n = t.numel
    if n == 0:
        return []
    dt = str(t.dtype)
    if dt in ("f16", "bf16", "f8e4m3fn", "f8e5m2"):
        return factories.tensor_flat_values(t if str(t.device) == "cpu" else t.to("cpu"))
    raw = _copy_raw_bytes(t, dt)
    if dt in ("f32", "f64"):
        return list(struct.unpack(f"<{n}{'f' if dt == 'f32' else 'd'}", raw))
    if dt in ("c64", "c128"):
        vals = struct.unpack(f"<{2 * n}{'f' if dt == 'c64' else 'd'}", raw)
        return [complex(vals[2 * i], vals[2 * i + 1]) for i in range(n)]
    if dt == "bool":
        return [b != 0 for b in raw]
    if dt in _INT_BOUNDS:
        return list(struct.unpack(f"<{n}{_INT_BOUNDS[dt][2]}", raw))
    return factories.tensor_flat_values(t)


def _compare_values(
    vals_a: list[Any], vals_e: list[Any], shape: tuple[int, ...],
    rtol: float, atol: float, equal_nan: bool, is_complex: bool, exact_int: bool,
    msg: str | Callable[[str], str] | None,
) -> None:
    total, mismatches = len(vals_a), 0
    max_abs, max_abs_idx, max_rel, max_rel_idx = -1.0, 0, -1.0, 0
    for idx, (a, e) in enumerate(zip(vals_a, vals_e)):
        if is_complex:
            ca, ce = complex(a), complex(e)
            if cmath.isnan(ca) or cmath.isnan(ce):
                if equal_nan and cmath.isnan(ca) and cmath.isnan(ce):
                    continue
                mismatches += 1; abs_d = rel_d = float("nan")
            elif cmath.isinf(ca) or cmath.isinf(ce):
                if ca.real == ce.real and ca.imag == ce.imag:
                    continue
                mismatches += 1; abs_d = rel_d = float("inf")
            else:
                abs_d, e_mag = abs(ca - ce), abs(ce)
                if abs_d <= atol + rtol * e_mag:
                    continue
                mismatches += 1; rel_d = abs_d / e_mag if e_mag > 0.0 else float("inf")
        elif exact_int and rtol == 0.0 and atol == 0.0:
            if a == e:
                continue
            mismatches += 1
            abs_d = float(abs(int(a) - int(e)))
            rel_d = abs_d / float(abs(int(e))) if int(e) != 0 else float("inf")
        else:
            af, ef = float(a), float(e)
            if math.isnan(af) or math.isnan(ef):
                if equal_nan and math.isnan(af) and math.isnan(ef):
                    continue
                mismatches += 1; abs_d = rel_d = float("nan")
            elif math.isinf(af) or math.isinf(ef):
                if af == ef:
                    continue
                mismatches += 1; abs_d = rel_d = float("inf")
            else:
                abs_d = abs(af - ef)
                if abs_d <= atol + rtol * abs(ef):
                    continue
                mismatches += 1; rel_d = abs_d / abs(ef) if ef != 0.0 else float("inf")
        if math.isnan(abs_d) or abs_d > max_abs:
            max_abs, max_abs_idx = abs_d, idx
        if math.isnan(rel_d) or rel_d > max_rel:
            max_rel, max_rel_idx = rel_d, idx
    if mismatches > 0:
        detail = (
            f"Tensor-likes are not close!\n\n"
            f"Mismatched elements: {mismatches} / {total} ({100.0 * mismatches / total:.1f}%)\n"
            f"Greatest absolute difference: {max_abs} at index {_unravel_index(max_abs_idx, shape)} (up to {atol} allowed)\n"
            f"Greatest relative difference: {max_rel} at index {_unravel_index(max_rel_idx, shape)} (up to {rtol} allowed)"
        )
        _fail(detail, msg)


def assert_close(
    actual: Any, expected: Any, *, allow_subclasses: bool = True,
    rtol: float | None = None, atol: float | None = None, equal_nan: bool = False,
    check_device: bool = True, check_dtype: bool = True, check_layout: bool = True,
    check_stride: bool = False, msg: str | Callable[[str], str] | None = None,
) -> None:
    """Asserts that `actual` and `expected` are close matching `torch.testing.assert_close`."""
    explicit_tol = _validate_tolerances(rtol, atol)
    if not allow_subclasses and type(actual) is not type(expected):
        _fail(f"Type mismatch: {type(actual).__name__} != {type(expected).__name__}", msg)

    if isinstance(actual, Tensor) and isinstance(expected, Tensor):
        if actual.shape != expected.shape:
            _fail(f"The shapes of the tensors do not match: {actual.shape} != {expected.shape}", msg)
        if check_device and str(actual.device) != str(expected.device):
            _fail(f"The device of the tensors do not match: {actual.device} != {expected.device}", msg)
        dt_a, dt_e = str(actual.dtype), str(expected.dtype)
        if check_dtype and dt_a != dt_e:
            _fail(f"The dtype of the tensors do not match: {dt_a} != {dt_e}", msg)
        if check_layout and getattr(actual, "layout", "strided") != getattr(expected, "layout", "strided"):
            _fail("The layout of the tensors do not match", msg)
        if check_stride and actual.strides != expected.strides:
            _fail(f"The strides of the tensors do not match: {actual.strides} != {expected.strides}", msg)
        if actual.numel == 0:
            return
        eff_rtol, eff_atol = _resolve_tolerances(dt_a, dt_e, explicit_tol)
        is_c = dt_a in _COMPLEX_DTYPES or dt_e in _COMPLEX_DTYPES
        exact_int = (dt_a in _INT_BOUNDS or dt_a == "bool") and (dt_e in _INT_BOUNDS or dt_e == "bool")
        _compare_values(
            _extract_flat(actual), _extract_flat(expected), actual.shape,
            eff_rtol, eff_atol, bool(equal_nan), is_c, exact_int, msg,
        )
        return

    if isinstance(actual, (int, float, bool, complex)) and isinstance(expected, (int, float, bool, complex)):
        is_c = isinstance(actual, complex) or isinstance(expected, complex)
        exact_int = isinstance(actual, (int, bool)) and isinstance(expected, (int, bool))
        eff_rtol, eff_atol = explicit_tol if explicit_tol is not None else ((0.0, 0.0) if exact_int else (1.3e-6, 1e-5))
        _compare_values([actual], [expected], (), eff_rtol, eff_atol, bool(equal_nan), is_c, exact_int, msg)
        return

    kw = dict(allow_subclasses=allow_subclasses, rtol=rtol, atol=atol, equal_nan=equal_nan,
              check_device=check_device, check_dtype=check_dtype, check_layout=check_layout, check_stride=check_stride, msg=msg)
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        if set(actual.keys()) != set(expected.keys()):
            _fail(f"Mapping keys do not match: {set(actual.keys())} != {set(expected.keys())}", msg)
        for k in actual:
            assert_close(actual[k], expected[k], **kw)
        return
    if isinstance(actual, Sequence) and isinstance(expected, Sequence) and not isinstance(actual, (str, bytes)):
        if len(actual) != len(expected):
            _fail(f"Sequence lengths do not match: {len(actual)} != {len(expected)}", msg)
        for a_item, e_item in zip(actual, expected):
            assert_close(a_item, e_item, **kw)
        return
    _fail(f"Unsupported comparison types: {type(actual).__name__} vs {type(expected).__name__}", msg)


def make_tensor(
    shape: int | Sequence[int], *, dtype: Any, device: Any = "cpu",
    low: float | int | None = None, high: float | int | None = None,
    requires_grad: bool = False, noncontiguous: bool = False,
) -> Tensor:
    """Creates a random test `Tensor` with given `shape`, `dtype`, `device`, bounds, and layout."""
    if isinstance(shape, int) and not isinstance(shape, bool):
        dims = (int(shape),)
    elif isinstance(shape, Sequence) and not isinstance(shape, (str, bytes, bytearray)):
        dims = tuple(int(d) for d in shape)
    else:
        raise ValueError(f"make_tensor shape must be an int or sequence of ints, got {shape!r}")
    if any(d < 0 for d in dims):
        raise ValueError(f"make_tensor shape dimensions must be non-negative, got {dims}")

    canon_dt = str(types_surface.normalize_dtype(dtype))
    canon_dev = str(types_surface.normalize_device(device))
    make_noncontig = bool(noncontiguous) and len(dims) >= 1 and math.prod(dims) > 1
    alloc_dims = (*dims[:-1], dims[-1] * 2) if make_noncontig else dims
    numel = math.prod(alloc_dims)

    if canon_dt == "bool":
        out = factories.from_bytes(bytes(random.randint(0, 1) for _ in range(numel)), alloc_dims, dtype="bool", device=canon_dev)
    elif canon_dt in _INT_BOUNDS:
        lo_lim, hi_lim, fmt = _INT_BOUNDS[canon_dt]
        lo_i = (0 if lo_lim == 0 else -9) if low is None else (low if (isinstance(low, int) and not isinstance(low, bool)) else int(math.ceil(float(low))))
        hi_i = 10 if high is None else (high if (isinstance(high, int) and not isinstance(high, bool)) else int(math.floor(float(high))))
        lo, hi = max(lo_lim, lo_i), min(hi_lim + 1, hi_i)
        if lo >= hi:
            raise ValueError(f"make_tensor requires low < high for '{canon_dt}', got [{lo}, {hi})")
        raw = struct.pack(f"<{numel}{fmt}", *(random.randrange(lo, hi) for _ in range(numel))) if numel > 0 else b""
        out = factories.from_bytes(raw, alloc_dims, dtype=canon_dt, device=canon_dev)
    elif canon_dt in _COMPLEX_DTYPES:
        lo_f, hi_f = (-9.0 if low is None else float(low)), (9.0 if high is None else float(high))
        if lo_f > hi_f:
            raise ValueError(f"make_tensor requires low <= high, got [{lo_f}, {hi_f}]")
        re_dt, fmt = ("f32", "f") if canon_dt == "c64" else ("f64", "d")
        re_raw = struct.pack(f"<{numel}{fmt}", *(random.uniform(lo_f, hi_f) for _ in range(numel))) if numel > 0 else b""
        im_raw = struct.pack(f"<{numel}{fmt}", *(random.uniform(lo_f, hi_f) for _ in range(numel))) if numel > 0 else b""
        out = fft.complex(
            factories.from_bytes(re_raw, alloc_dims, dtype=re_dt, device=canon_dev),
            factories.from_bytes(im_raw, alloc_dims, dtype=re_dt, device=canon_dev),
        )
    elif canon_dt in _FLOAT_DTYPES:
        lo_f = (-3.0 if canon_dt.startswith("f8") else -9.0) if low is None else float(low)
        hi_f = (3.0 if canon_dt.startswith("f8") else 9.0) if high is None else float(high)
        if lo_f > hi_f:
            raise ValueError(f"make_tensor requires low <= high, got [{lo_f}, {hi_f}]")
        fmt = "d" if canon_dt == "f64" else "f"
        raw = struct.pack(f"<{numel}{fmt}", *(random.uniform(lo_f, hi_f) for _ in range(numel))) if numel > 0 else b""
        out = factories.from_bytes(raw, alloc_dims, dtype="f64" if canon_dt == "f64" else "f32", device=canon_dev)
        if canon_dt not in ("f32", "f64"):
            out = out.to(dtype=canon_dt)
    else:
        raise _ffi.FireError(f"Unsupported dtype '{dtype}' in make_tensor", code="DTYPE_MISMATCH")

    if make_noncontig:
        out = out.slice(-1, 0, dims[-1] * 2, 2).detach()
    if requires_grad:
        out.requires_grad_(True)
    return out


sys.modules["fire.testing"] = sys.modules[__name__]

__all__ = ["assert_close", "make_tensor"]
