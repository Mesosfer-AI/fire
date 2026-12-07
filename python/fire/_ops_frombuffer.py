"""Zero-copy Python buffer-protocol import (`fire.frombuffer`)."""

from __future__ import annotations

import ctypes
from ctypes import POINTER, PYFUNCTYPE, Structure, byref, c_char_p, c_int, c_ssize_t, c_void_p, py_object
import operator
from typing import Any

from . import _ffi, dlpack, factories, types_surface
from .tensor import Tensor


class _PyBuffer(Structure):
    _fields_ = [
        ("buf", c_void_p),
        ("obj", c_void_p),
        ("len", c_ssize_t),
        ("itemsize", c_ssize_t),
        ("readonly", c_int),
        ("ndim", c_int),
        ("format", c_char_p),
        ("shape", POINTER(c_ssize_t)),
        ("strides", POINTER(c_ssize_t)),
        ("suboffsets", POINTER(c_ssize_t)),
        ("internal", c_void_p),
    ]


_PyObject_GetBuffer = PYFUNCTYPE(c_int, py_object, POINTER(_PyBuffer), c_int)(
    ("PyObject_GetBuffer", ctypes.pythonapi)
)
_PyBuffer_Release = PYFUNCTYPE(None, POINTER(_PyBuffer))(
    ("PyBuffer_Release", ctypes.pythonapi)
)


def _check_i64(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise _ffi.FireError(f"'{name}' must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        iv = operator.index(val)
    except TypeError as exc:
        raise _ffi.FireError(f"'{name}' must be an int, got {val!r}", code="INVALID_ARGUMENT") from exc
    if iv < _ffi._I64_MIN or iv > _ffi._I64_MAX:
        raise _ffi.FireError(f"'{name}' ({iv}) overflows signed 64-bit int", code="INVALID_ARGUMENT")
    return iv


def _canon_dtype(dtype: Any) -> str:
    try:
        return str(types_surface.normalize_dtype(dtype))
    except _ffi.FireError:
        if hasattr(dtype, "name") and isinstance(dtype.name, str):
            return str(types_surface.normalize_dtype(dtype.name))
        if isinstance(dtype, type) and hasattr(dtype, "__name__"):
            return str(types_surface.normalize_dtype(dtype.__name__))
        raise


def _memoryview_address(mv: memoryview) -> int:
    view = _PyBuffer()
    if _PyObject_GetBuffer(mv, byref(view), 0) != 0:
        raise BufferError("frombuffer(): failed to acquire raw buffer pointer")
    try:
        return int(view.buf or 0)
    finally:
        _PyBuffer_Release(byref(view))


def frombuffer(
    buffer: Any, *, dtype: Any, count: int = -1, offset: int = 0, requires_grad: bool = False
) -> Tensor:
    """Creates a zero-copy 1-D CPU `Tensor` sharing memory with a Python buffer-protocol object (`torch.frombuffer`)."""
    canon_dt = _canon_dtype(dtype)
    elem_size = types_surface.normalize_dtype(canon_dt).itemsize
    cnt, off = _check_i64(count, "count"), _check_i64(offset, "offset")
    if off < 0:
        raise ValueError(f"frombuffer(): offset must be non-negative, got {off}")
    try:
        raw_mv = memoryview(buffer)
    except TypeError as exc:
        raise TypeError(f"frombuffer(): buffer must support the buffer protocol, got {type(buffer).__name__}") from exc
    byte_mv: memoryview | None = None
    sub_mv: memoryview | None = None
    try:
        if not raw_mv.c_contiguous:
            raise ValueError("frombuffer(): buffer must be C-contiguous")
        total = raw_mv.nbytes
        if cnt == 0:
            if off > total:
                raise ValueError(f"frombuffer(): offset ({off}) exceeds buffer size ({total})")
            return factories.empty((0,), dtype=canon_dt, device="cpu", requires_grad=requires_grad)
        if total == 0:
            if off > 0 or cnt > 0:
                raise ValueError(f"frombuffer(): buffer is empty (offset={off}, count={cnt})")
            return factories.empty((0,), dtype=canon_dt, device="cpu", requires_grad=requires_grad)
        try:
            byte_mv = raw_mv.cast("B", shape=[total])
        except TypeError as exc:
            raise ValueError("frombuffer(): buffer must be C-contiguous") from exc
        if off >= total:
            raise ValueError(f"frombuffer(): offset ({off}) must be less than buffer size ({total})")
        avail = total - off
        if cnt < 0:
            if avail % elem_size != 0:
                raise ValueError(f"frombuffer(): buffer length ({avail} bytes) not a multiple of element size ({elem_size})")
            n_elems = avail // elem_size
        else:
            if cnt * elem_size > avail:
                raise ValueError(f"frombuffer(): requested {cnt} elements ({cnt * elem_size} bytes) exceeds available {avail} bytes")
            n_elems = cnt
        byte_len = n_elems * elem_size
        sub_mv = byte_mv[off : off + byte_len]
    finally:
        if byte_mv is not None:
            byte_mv.release()
        raw_mv.release()

    if n_elems == 0:
        sub_mv.release()
        return factories.empty((0,), dtype=canon_dt, device="cpu", requires_grad=requires_grad)

    try:
        ptr = _memoryview_address(sub_mv)
        read_only = int(bool(sub_mv.readonly))
        sh_arr, rank = _ffi.shape_array((n_elems,))
        dt_code = _ffi.parse_dtype(canon_dt)
        lib = _ffi.get_lib()
    except BaseException:
        sub_mv.release()
        raise

    token = next(dlpack._EXTERNAL_TOKEN)
    dlpack._PY_INCREF(sub_mv)
    dlpack._EXTERNAL_PTRS[token] = id(sub_mv)
    try:
        handle = lib.fire_tensor_from_external_cpu_ro(
            c_void_p(ptr), byte_len, sh_arr, None, rank, dt_code, read_only, c_void_p(token), dlpack._EXTERNAL_DELETER_PTR
        )
    except BaseException:
        obj_ptr = dlpack._EXTERNAL_PTRS.pop(token, 0)
        if obj_ptr:
            dlpack._PY_DECREF_PTR(obj_ptr)
        sub_mv.release()
        raise
    if handle == 0:
        obj_ptr = dlpack._EXTERNAL_PTRS.pop(token, 0)
        if obj_ptr:
            dlpack._PY_DECREF_PTR(obj_ptr)
        sub_mv.release()
        _ffi.raise_last_error("fire_tensor_from_external_cpu_ro failed")
    out = Tensor(int(handle))
    if requires_grad:
        out.requires_grad_(True)
    return out


__all__ = ["frombuffer"]
