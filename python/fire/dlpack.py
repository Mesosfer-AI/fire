"""Zero-copy DLPack (v0.8 & v1.0+) PyCapsule and NumPy CPU interoperability."""

from __future__ import annotations

import ctypes
from ctypes import (
    CFUNCTYPE, POINTER, PYFUNCTYPE, Structure, byref,
    c_char_p, c_int, c_int32, c_int64, c_size_t, c_uint8, c_uint16, c_uint32, c_uint64, c_void_p, py_object,
)
import itertools
import sys
from typing import TYPE_CHECKING, Any

from . import _ffi, types_surface

if TYPE_CHECKING:
    from .tensor import Tensor

# Module-level capsule names (must outlive every PyCapsule referencing their raw C buffer).
_DLPACK_NAME: bytes = b"dltensor"
_USED_DLPACK_NAME: bytes = b"used_dltensor"
_DLPACK_VER_NAME: bytes = b"dltensor_versioned"
_USED_DLPACK_VER_NAME: bytes = b"used_dltensor_versioned"
_DLPACK_FLAG_BITMASK_READ_ONLY: int = 1 << 0
_DLPACK_FLAG_BITMASK_IS_COPIED: int = 1 << 1


class DLPackVersion(Structure):
    _fields_ = [("major", c_uint32), ("minor", c_uint32)]


class DLDevice(Structure):
    _fields_ = [("device_type", c_int32), ("device_id", c_int32)]


class DLDataType(Structure):
    _fields_ = [("code", c_uint8), ("bits", c_uint8), ("lanes", c_uint16)]


class DLTensor(Structure):
    _fields_ = [
        ("data", c_void_p),
        ("device", DLDevice),
        ("ndim", c_int32),
        ("dtype", DLDataType),
        ("shape", POINTER(c_int64)),
        ("strides", POINTER(c_int64)),
        ("byte_offset", c_uint64),
    ]


class DLManagedTensor(Structure):
    _fields_ = [
        ("dl_tensor", DLTensor),
        ("manager_ctx", c_void_p),
        ("deleter", c_void_p),
    ]


class DLManagedTensorVersioned(Structure):
    _fields_ = [
        ("version", DLPackVersion),
        ("manager_ctx", c_void_p),
        ("deleter", c_void_p),
        ("flags", c_uint64),
        ("dl_tensor", DLTensor),
    ]


# Isolated CPython C-API bindings (avoid mutating global ctypes.pythonapi argtypes).
_PyCapsule_New = PYFUNCTYPE(py_object, c_void_p, c_char_p, c_void_p)(("PyCapsule_New", ctypes.pythonapi))
_PyCapsule_IsValid = PYFUNCTYPE(c_int, py_object, c_char_p)(("PyCapsule_IsValid", ctypes.pythonapi))
_PyCapsule_GetPointer = PYFUNCTYPE(c_void_p, py_object, c_char_p)(("PyCapsule_GetPointer", ctypes.pythonapi))
_PyCapsule_SetName = PYFUNCTYPE(c_int, py_object, c_char_p)(("PyCapsule_SetName", ctypes.pythonapi))
_PyCapsule_SetDestructor = PYFUNCTYPE(c_int, py_object, c_void_p)(
    ("PyCapsule_SetDestructor", ctypes.pythonapi)
)

# Raw pointer capsule helpers safe inside capsule_dealloc (where ob_refcnt is already 0).
_PyCapsule_IsValid_raw = PYFUNCTYPE(c_int, c_void_p, c_char_p)(("PyCapsule_IsValid", ctypes.pythonapi))
_PyCapsule_GetPointer_raw = PYFUNCTYPE(c_void_p, c_void_p, c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi)
)
_PY_INCREF = PYFUNCTYPE(None, py_object)(("Py_IncRef", ctypes.pythonapi))
_PY_DECREF_PTR = PYFUNCTYPE(None, c_void_p)(("Py_DecRef", ctypes.pythonapi))

_DL_DELETER_FN = CFUNCTYPE(None, c_void_p)
_CAPSULE_DTOR_TYPE = CFUNCTYPE(None, c_void_p)


def _legacy_capsule_dtor(cap_ptr: int) -> None:
    if not cap_ptr or sys is None or sys.is_finalizing():
        return
    try:
        if not _PyCapsule_IsValid_raw(cap_ptr, _DLPACK_NAME):
            return
        ptr = _PyCapsule_GetPointer_raw(cap_ptr, _DLPACK_NAME)
        if not ptr:
            return
        deleter_addr = ctypes.cast(ptr, POINTER(DLManagedTensor)).contents.deleter
        if deleter_addr:
            _DL_DELETER_FN(deleter_addr)(ptr)
    except Exception:
        pass


def _versioned_capsule_dtor(cap_ptr: int) -> None:
    if not cap_ptr or sys is None or sys.is_finalizing():
        return
    try:
        if not _PyCapsule_IsValid_raw(cap_ptr, _DLPACK_VER_NAME):
            return
        ptr = _PyCapsule_GetPointer_raw(cap_ptr, _DLPACK_VER_NAME)
        if not ptr:
            return
        deleter_addr = ctypes.cast(ptr, POINTER(DLManagedTensorVersioned)).contents.deleter
        if deleter_addr:
            _DL_DELETER_FN(deleter_addr)(ptr)
    except Exception:
        pass


_LEGACY_CAPSULE_DTOR = _CAPSULE_DTOR_TYPE(_legacy_capsule_dtor)
_VERSIONED_CAPSULE_DTOR = _CAPSULE_DTOR_TYPE(_versioned_capsule_dtor)
_LEGACY_CAPSULE_DTOR_PTR = ctypes.cast(_LEGACY_CAPSULE_DTOR, c_void_p)
_VERSIONED_CAPSULE_DTOR_PTR = ctypes.cast(_VERSIONED_CAPSULE_DTOR, c_void_p)

_EXTERNAL_TOKEN = itertools.count(1)
_EXTERNAL_PTRS: dict[int, int] = {}


def _external_cpu_deleter(token: int) -> None:
    if _EXTERNAL_PTRS is None or sys.is_finalizing():
        return
    obj_ptr = _EXTERNAL_PTRS.pop(int(token), 0)
    if obj_ptr:
        _PY_DECREF_PTR(obj_ptr)


_EXTERNAL_DELETER_CB = _DL_DELETER_FN(_external_cpu_deleter)
_EXTERNAL_DELETER_PTR = ctypes.cast(_EXTERNAL_DELETER_CB, c_void_p)

K_DL_COMPLEX: int = 5
_NATIVE_ENDIAN: str = "<" if sys.byteorder == "little" else ">"
_FIRE_TO_NUMPY_TYPESTR: dict[str, str] = {
    "f32": f"{_NATIVE_ENDIAN}f4", "f64": f"{_NATIVE_ENDIAN}f8", "f16": f"{_NATIVE_ENDIAN}f2",
    "i32": f"{_NATIVE_ENDIAN}i4", "i64": f"{_NATIVE_ENDIAN}i8", "i16": f"{_NATIVE_ENDIAN}i2",
    "i8": "|i1", "u8": "|u1", "u16": f"{_NATIVE_ENDIAN}u2", "u32": f"{_NATIVE_ENDIAN}u4",
    "u64": f"{_NATIVE_ENDIAN}u8", "bool": "|b1",
    "c64": f"{_NATIVE_ENDIAN}c8", "c128": f"{_NATIVE_ENDIAN}c16",
}
_NUMPY_KIND_BITS_TO_FIRE: dict[tuple[str, int], str] = {
    ("f", 4): "f32", ("f", 8): "f64", ("f", 2): "f16",
    ("i", 4): "i32", ("i", 8): "i64", ("i", 2): "i16", ("i", 1): "i8",
    ("u", 1): "u8", ("u", 2): "u16", ("u", 4): "u32", ("u", 8): "u64", ("b", 1): "bool",
    ("c", 8): "c64", ("c", 16): "c128",
}


def _parse_device_ordinal(dev: str) -> int:
    if ":" not in dev:
        return 0
    return int(dev.split(":", 1)[1])


def tensor_dlpack_device(t: Tensor) -> tuple[int, int]:
    """Returns `(kDLDeviceType, device_id)` matching the Python Array API DLPack spec."""
    dev = t.device.strip().lower()
    if dev == "cpu":
        return (1, 0)
    if dev in ("igpu", "opencl", "gpu"):
        return (4, 0)
    if dev.startswith("cuda"):
        return (2, _parse_device_ordinal(dev))
    if dev.startswith("rocm"):
        return (10, _parse_device_ordinal(dev))
    raise _ffi.FireError(f"Device '{t.device}' is not supported by DLPack", code="INVALID_ARGUMENT")


def _dl_device_to_fire(dl_device: tuple[int, int]) -> str:
    dev_type, dev_id = int(dl_device[0]), int(dl_device[1])
    if dev_type == 1:
        return "cpu"
    if dev_type == 4:
        return "igpu"
    if dev_type == 2:
        return f"cuda:{dev_id}" if dev_id else "cuda"
    if dev_type == 10:
        return f"rocm:{dev_id}" if dev_id else "rocm"
    raise _ffi.FireError(f"Unsupported DLPack device tuple {dl_device}", code="INVALID_ARGUMENT")


def to_dlpack(t: Tensor) -> Any:
    """Exports `t` as a zero-copy DLPack v0.8 `PyCapsule` named `b'dltensor'`."""
    ptr = _ffi.get_lib().fire_tensor_to_dlpack(t.handle)
    if not ptr:
        _ffi.raise_last_error("fire_tensor_to_dlpack failed")
    try:
        return _PyCapsule_New(c_void_p(ptr), _DLPACK_NAME, _LEGACY_CAPSULE_DTOR_PTR)
    except BaseException:
        deleter_addr = ctypes.cast(ptr, POINTER(DLManagedTensor)).contents.deleter
        if deleter_addr:
            _DL_DELETER_FN(deleter_addr)(ptr)
        raise


def to_dlpack_versioned(t: Tensor, *, is_copied: bool = False) -> Any:
    """Exports `t` as a zero-copy DLPack v1.0+ `PyCapsule` named `b'dltensor_versioned'`."""
    ptr = _ffi.get_lib().fire_tensor_to_dlpack_versioned(t.handle)
    if not ptr:
        _ffi.raise_last_error("fire_tensor_to_dlpack_versioned failed")
    if is_copied:
        ctypes.cast(ptr, POINTER(DLManagedTensorVersioned)).contents.flags |= _DLPACK_FLAG_BITMASK_IS_COPIED
    try:
        return _PyCapsule_New(c_void_p(ptr), _DLPACK_VER_NAME, _VERSIONED_CAPSULE_DTOR_PTR)
    except BaseException:
        deleter_addr = ctypes.cast(ptr, POINTER(DLManagedTensorVersioned)).contents.deleter
        if deleter_addr:
            _DL_DELETER_FN(deleter_addr)(ptr)
        raise


def tensor_dlpack(
    t: Tensor,
    *,
    stream: Any = None,
    max_version: tuple[int, int] | None = None,
    dl_device: tuple[int, int] | None = None,
    copy: bool | None = None,
) -> Any:
    """Implements `Tensor.__dlpack__` for DLPack v0.8 and v1.0+ producers."""
    _ = stream
    src = t
    was_copied = False
    if dl_device is not None and tuple(dl_device) != tensor_dlpack_device(t):
        if copy is False:
            raise BufferError(f"Cannot export DLPack tensor on {dl_device} without copy")
        src = t.to(device=_dl_device_to_fire(dl_device))
        was_copied = True
    elif copy is True:
        src = t.clone()
        was_copied = True
    if max_version is not None and int(max_version[0]) >= 1:
        return to_dlpack_versioned(src, is_copied=was_copied)
    return to_dlpack(src)


def from_dlpack(ext_tensor: Any) -> Tensor:
    """Imports a zero-copy `fire.Tensor` from a DLPack `PyCapsule` or `__dlpack__()` provider."""
    from .tensor import Tensor

    cap = ext_tensor
    if not _PyCapsule_IsValid(cap, _DLPACK_VER_NAME) and not _PyCapsule_IsValid(cap, _DLPACK_NAME):
        dlpack_fn = getattr(ext_tensor, "__dlpack__", None)
        if dlpack_fn is None:
            raise _ffi.FireError(
                f"from_dlpack expects a DLPack PyCapsule or object implementing __dlpack__, got {type(ext_tensor).__name__}",
                code="INVALID_ARGUMENT",
            )
        try:
            cap = dlpack_fn(max_version=(1, 0))
        except TypeError:
            cap = dlpack_fn()

    if _PyCapsule_IsValid(cap, _DLPACK_VER_NAME):
        name, used_name, is_versioned = _DLPACK_VER_NAME, _USED_DLPACK_VER_NAME, 1
    elif _PyCapsule_IsValid(cap, _DLPACK_NAME):
        name, used_name, is_versioned = _DLPACK_NAME, _USED_DLPACK_NAME, 0
    else:
        raise _ffi.FireError("Invalid or already-consumed DLPack PyCapsule", code="INVALID_ARGUMENT")

    ptr = _PyCapsule_GetPointer(cap, name)
    if not ptr:
        raise _ffi.FireError("Null DLPack managed tensor pointer", code="INVALID_ARGUMENT")
    handle = _ffi.check_handle(_ffi.get_lib().fire_tensor_from_dlpack(c_void_p(ptr), is_versioned))
    _PyCapsule_SetName(cap, used_name)
    return Tensor(handle)


_DATA_PTR_CACHE: tuple[Any, Any] = (None, None)


def tensor_data_ptr(t: Tensor) -> int:
    """Returns the raw memory address of element 0 of `t` (matching `torch.Tensor.data_ptr()`)."""
    global _DATA_PTR_CACHE
    lib = _ffi.get_lib()
    cached_lib, fn = _DATA_PTR_CACHE
    if cached_lib is not lib:
        fn = lib.fire_tensor_data_ptr
        _DATA_PTR_CACHE = (lib, fn)
    out = c_size_t(0)
    _ffi.check_status(fn(t.handle, byref(out)))
    return int(out.value)


class _NumpyArrayViewHolder:
    """Keeps the backing `fire.Tensor` alive while a zero-copy `numpy.ndarray` view exists."""

    __slots__ = ("_tensor", "__array_interface__")

    def __init__(
        self,
        t: Tensor,
        typestr: str,
        ptr: int,
        shape: tuple[int, ...],
        byte_strides: tuple[int, ...] | None,
        read_only: bool = False,
    ) -> None:
        self._tensor = t
        self.__array_interface__ = {
            "shape": shape,
            "typestr": typestr,
            "data": (ptr, read_only),
            "strides": byte_strides,
            "version": 3,
        }


def tensor_to_numpy(t: Tensor) -> Any:
    """Returns a zero-copy `numpy.ndarray` view over a CPU `fire.Tensor` (preserving read-only status)."""
    import numpy as np

    if t.device != "cpu":
        raise _ffi.FireError(
            f"Can't convert {t.device} tensor to numpy. Use tensor.to('cpu').numpy() first.",
            code="INVALID_ARGUMENT",
        )
    if t.requires_grad:
        raise _ffi.FireError(
            "Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.",
            code="INVALID_ARGUMENT",
        )
    dt = str(types_surface.normalize_dtype(t.dtype))
    typestr = _FIRE_TO_NUMPY_TYPESTR.get(dt)
    if typestr is None:
        raise _ffi.FireError(f"Unsupported dtype '{dt}' for numpy()", code="DTYPE_MISMATCH")
    read_only = bool(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_is_read_only(t.handle)))
    shape = t.shape
    if t.numel == 0:
        arr = np.empty(shape, dtype=np.dtype(typestr))
        if read_only:
            arr.flags.writeable = False
        return arr
    ptr = tensor_data_ptr(t)
    elem_size = _ffi.DTYPE_BYTE_SIZE[dt]
    byte_strides = tuple(s * elem_size for s in t.strides) if shape else None
    holder = _NumpyArrayViewHolder(t, typestr, ptr, shape, byte_strides, read_only=read_only)
    return np.asarray(holder)


def from_numpy(ndarray: Any) -> Tensor:
    """Creates a zero-copy CPU `fire.Tensor` sharing memory with a NumPy `ndarray`."""
    from .tensor import Tensor, empty

    iface = getattr(ndarray, "__array_interface__", None)
    if iface is None or not hasattr(ndarray, "dtype"):
        raise _ffi.FireError(
            f"from_numpy expects a numpy.ndarray, got {type(ndarray).__name__}",
            code="INVALID_ARGUMENT",
        )
    np_dt = ndarray.dtype
    if np_dt.byteorder not in ("=", "|", "<" if sys.byteorder == "little" else ">"):
        raise _ffi.FireError(f"Non-native byte order not supported: {np_dt}", code="DTYPE_MISMATCH")
    fire_dt = _NUMPY_KIND_BITS_TO_FIRE.get((np_dt.kind, np_dt.itemsize))
    if fire_dt is None:
        raise _ffi.FireError(f"Unsupported NumPy dtype '{np_dt}' for from_numpy", code="DTYPE_MISMATCH")

    shape = tuple(int(d) for d in ndarray.shape)
    itemsize = int(np_dt.itemsize)
    raw_strides = tuple(int(s) for s in ndarray.strides)
    if any(s < 0 for s in raw_strides):
        raise _ffi.FireError(
            "At least one stride in the given numpy array is negative, which is not supported",
            code="INVALID_ARGUMENT",
        )
    if any(s % itemsize != 0 for s in raw_strides):
        raise _ffi.FireError(
            f"NumPy array strides {raw_strides} are not multiples of element size {itemsize}",
            code="INVALID_ARGUMENT",
        )
    elem_strides = [s // itemsize for s in raw_strides]
    if int(ndarray.size) == 0:
        return empty(shape, dtype=fire_dt, device="cpu")

    ptr = int(iface["data"][0])
    read_only = int(bool(iface["data"][1]) or (not bool(ndarray.flags.writeable)))
    max_elem = sum((d - 1) * st for d, st in zip(shape, elem_strides)) if shape else 0
    byte_len = (max_elem + 1) * itemsize
    sh_arr, rank = _ffi.shape_array(shape)
    st_arr, _ = _ffi.signed_shape_array(elem_strides) if shape else (None, 0)
    dt_code = _ffi.parse_dtype(fire_dt)

    token = next(_EXTERNAL_TOKEN)
    _PY_INCREF(ndarray)
    _EXTERNAL_PTRS[token] = id(ndarray)
    handle = _ffi.get_lib().fire_tensor_from_external_cpu_ro(
        c_void_p(ptr), byte_len, sh_arr, st_arr, rank, dt_code, read_only, c_void_p(token), _EXTERNAL_DELETER_PTR
    )
    if handle == 0:
        obj_ptr = _EXTERNAL_PTRS.pop(token, 0)
        if obj_ptr:
            _PY_DECREF_PTR(obj_ptr)
        _ffi.raise_last_error("fire_tensor_from_external_cpu_ro failed")
    return Tensor(int(handle))


__all__ = [
    "K_DL_COMPLEX", "DLPackVersion", "DLDevice", "DLDataType", "DLTensor",
    "DLManagedTensor", "DLManagedTensorVersioned",
    "to_dlpack", "to_dlpack_versioned", "from_dlpack",
    "tensor_dlpack", "tensor_dlpack_device", "tensor_data_ptr",
    "tensor_to_numpy", "from_numpy",
]
