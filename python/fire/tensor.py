"""Python `Tensor` wrapper over native Fire Rust tensor handles."""

from __future__ import annotations

from ctypes import c_float, c_int32, c_size_t
from typing import Any, Iterable, Sequence

from . import _ffi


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


def _unflatten(flat: list[Any], shape: tuple[int, ...]) -> Any:
    if not shape:
        return flat[0] if flat else []
    if len(shape) == 1:
        return list(flat)
    stride = 1
    for d in shape[1:]:
        stride *= d
    return [_unflatten(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _normalize_shape_args(shape: tuple[Any, ...]) -> list[int]:
    if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
        return [int(d) for d in shape[0]]
    return [int(d) for d in shape]


class Tensor:
    """N-dimensional tensor backed by Fire's Rust storage, view algebra, and autograd engine."""

    __slots__ = ("_handle",)

    def __init__(self, _handle: int) -> None:
        self._handle = int(_handle)

    @classmethod
    def _from_handle(cls, handle: int) -> Tensor:
        return cls(_ffi.check_handle(handle))

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_tensor_free(h)
            except Exception:
                pass

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def ndim(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_rank(self._handle))

    @property
    def shape(self) -> tuple[int, ...]:
        rank = self.ndim
        if rank == 0:
            return ()
        buf = (c_size_t * rank)()
        n = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_shape(self._handle, buf, rank))
        return tuple(int(buf[i]) for i in range(n))

    @property
    def strides(self) -> tuple[int, ...]:
        rank = self.ndim
        if rank == 0:
            return ()
        buf = (c_size_t * rank)()
        n = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_strides(self._handle, buf, rank))
        return tuple(int(buf[i]) for i in range(n))

    @property
    def numel(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_numel(self._handle))

    @property
    def storage_offset(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_storage_offset(self._handle))

    @property
    def storage_id(self) -> int:
        return _ffi.check_handle(_ffi.get_lib().fire_tensor_storage_id(self._handle))

    @property
    def storage_numel(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_storage_numel(self._handle))

    @property
    def storage_version(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_storage_version(self._handle))

    @property
    def is_view(self) -> bool:
        return bool(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_is_view(self._handle)))

    @property
    def is_contiguous(self) -> bool:
        return bool(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_is_contiguous(self._handle)))

    @property
    def dtype(self) -> str:
        code = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_dtype(self._handle))
        return _ffi.CODE_TO_DTYPE.get(code, f"unknown({code})")

    @property
    def device(self) -> str:
        code = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_device(self._handle))
        return _ffi.CODE_TO_DEVICE.get(code, f"unknown({code})")

    @property
    def requires_grad(self) -> bool:
        return bool(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_requires_grad(self._handle)))

    def requires_grad_(self, req: bool = True) -> Tensor:
        _ffi.check_status(_ffi.get_lib().fire_tensor_set_requires_grad(self._handle, int(bool(req))))
        return self

    def detach(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_detach(self._handle))

    def clone(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_clone(self._handle))

    def to(self, device: str) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_to_device(self._handle, _ffi.parse_device(device)))

    def contiguous(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_contiguous(self._handle))

    def view(self, *shape: Any) -> Tensor:
        arr, rank = _ffi.shape_array(_normalize_shape_args(shape))
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_view(self._handle, arr, rank))

    def reshape(self, *shape: Any) -> Tensor:
        arr, rank = _ffi.shape_array(_normalize_shape_args(shape))
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_reshape(self._handle, arr, rank))

    def transpose(self, dim0: int, dim1: int) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_transpose(self._handle, int(dim0), int(dim1)))

    @property
    def T(self) -> Tensor:
        return self.transpose(-2, -1)

    def narrow(self, dim: int, start: int, length: int) -> Tensor:
        if start < 0 or length < 0:
            raise _ffi.FireError("narrow start and length must be non-negative", code="OUT_OF_BOUNDS")
        return Tensor._from_handle(
            _ffi.get_lib().fire_tensor_narrow(self._handle, int(dim), int(start), int(length))
        )

    def expand(self, *shape: Any) -> Tensor:
        arr, rank = _ffi.shape_array(_normalize_shape_args(shape))
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_expand(self._handle, arr, rank))

    def add_(self, other: Tensor, alpha: float = 1.0) -> Tensor:
        """In-place `self += alpha * other`, incrementing storage version."""
        _ffi.check_status(_ffi.get_lib().fire_tensor_add_scaled_inplace(self._handle, other._handle, float(alpha)))
        return self

    def backward(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_tensor_backward(self._handle))

    @property
    def grad(self) -> Tensor | None:
        h = int(_ffi.get_lib().fire_tensor_grad(self._handle))
        if h == 0:
            _, msg = _ffi.last_error()
            if msg:
                _ffi.raise_last_error()
            return None
        return Tensor(h)

    @grad.setter
    def grad(self, value: Tensor | None) -> None:
        gh = 0 if value is None else value._handle
        _ffi.check_status(_ffi.get_lib().fire_tensor_set_grad(self._handle, gh))

    def zero_grad(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_tensor_zero_grad(self._handle))

    def _flat_values(self) -> list[float] | list[int]:
        n = self.numel
        if self.dtype == "i32":
            if n == 0:
                return []
            buf = (c_int32 * n)()
            written = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_copy_to_i32(self._handle, buf, n))
            return [int(buf[i]) for i in range(written)]
        if n == 0:
            return []
        buf_f = (c_float * n)()
        written = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_copy_to_f32(self._handle, buf_f, n))
        return [float(buf_f[i]) for i in range(written)]

    def tolist(self) -> Any:
        return _unflatten(self._flat_values(), self.shape)

    def item(self) -> float | int:
        if self.numel != 1:
            raise _ffi.FireError(f"item() requires 1 element, got {self.numel}", code="INVALID_ARGUMENT")
        return self._flat_values()[0]

    def to_torch(self) -> Any:
        """Converts this Fire tensor to a CPU `torch.Tensor` with exact raw values."""
        import torch

        vals = self._flat_values()
        dt = torch.int32 if self.dtype == "i32" else torch.float32
        return torch.tensor(vals, dtype=dt).reshape(self.shape)

    # Python arithmetic operators
    def __add__(self, other: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_op_binary(0, self._handle, other._handle))

    def __sub__(self, other: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_op_binary(1, self._handle, other._handle))

    def __mul__(self, other: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_op_binary(2, self._handle, other._handle))

    def __truediv__(self, other: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_op_binary(3, self._handle, other._handle))

    def __matmul__(self, other: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_op_matmul(self._handle, other._handle))

    def __neg__(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_op_unary(0, self._handle))

    def __repr__(self) -> str:
        return (
            f"fire.Tensor(shape={self.shape}, dtype='{self.dtype}', device='{self.device}', "
            f"requires_grad={self.requires_grad})"
        )


def tensor(
    data: Any,
    *,
    dtype: str | None = None,
    device: str = "cpu",
    requires_grad: bool = False,
) -> Tensor:
    """Creates a `fire.Tensor` from nested Python sequences, scalars, or a `torch.Tensor`."""
    if isinstance(data, Tensor):
        out = data.to(device) if data.device != device else data.clone()
        return out.requires_grad_(True) if requires_grad else out
    if type(data).__module__.startswith("torch") and hasattr(data, "detach"):
        out = from_torch(data, device=device)
        return out.requires_grad_(True) if requires_grad else out

    shape, flat = _infer_shape_and_flatten(data)
    dev_code = _ffi.parse_device(device)
    sh_arr, rank = _ffi.shape_array(shape)
    dt = (dtype or "f32").strip().lower()
    if dt in ("i32", "int32", "int"):
        buf = (c_int32 * len(flat))(*[int(v) for v in flat]) if flat else None
        out = Tensor._from_handle(_ffi.get_lib().fire_tensor_from_i32(buf, len(flat), sh_arr, rank, dev_code))
    elif dt in ("f32", "float32", "float"):
        buf_f = (c_float * len(flat))(*[float(v) for v in flat]) if flat else None
        out = Tensor._from_handle(_ffi.get_lib().fire_tensor_from_f32(buf_f, len(flat), sh_arr, rank, dev_code))
    else:
        raise _ffi.FireError(f"tensor() currently accepts f32 or i32, got '{dtype}'", code="DTYPE_MISMATCH")
    if requires_grad:
        out.requires_grad_(True)
    return out


def zeros(shape: Sequence[int], *, dtype: str = "f32", device: str = "cpu", requires_grad: bool = False) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    out = Tensor._from_handle(
        _ffi.get_lib().fire_tensor_zeros(sh_arr, rank, _ffi.parse_dtype(dtype), _ffi.parse_device(device))
    )
    if requires_grad:
        out.requires_grad_(True)
    return out


def ones(shape: Sequence[int], *, dtype: str = "f32", device: str = "cpu", requires_grad: bool = False) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    out = Tensor._from_handle(
        _ffi.get_lib().fire_tensor_ones(sh_arr, rank, _ffi.parse_dtype(dtype), _ffi.parse_device(device))
    )
    if requires_grad:
        out.requires_grad_(True)
    return out


def randn(shape: Sequence[int], *, seed: int = 0, device: str = "cpu", requires_grad: bool = False) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    out = Tensor._from_handle(
        _ffi.get_lib().fire_tensor_randn(sh_arr, rank, int(seed), _ffi.parse_device(device))
    )
    if requires_grad:
        out.requires_grad_(True)
    return out


def from_torch(t: Any, *, device: str = "cpu", requires_grad: bool | None = None) -> Tensor:
    """Converts a `torch.Tensor` into a `fire.Tensor` preserving exact raw float32/int32 values."""
    import torch

    cpu_t = t.detach().cpu().contiguous()
    shape = list(cpu_t.shape)
    sh_arr, rank = _ffi.shape_array(shape)
    dev_code = _ffi.parse_device(device)
    flat = cpu_t.reshape(-1).tolist()
    if cpu_t.dtype in (torch.int32, torch.int64):
        buf = (c_int32 * len(flat))(*[int(v) for v in flat]) if flat else None
        out = Tensor._from_handle(_ffi.get_lib().fire_tensor_from_i32(buf, len(flat), sh_arr, rank, dev_code))
    else:
        f32_flat = cpu_t.to(torch.float32).reshape(-1).tolist()
        buf_f = (c_float * len(f32_flat))(*f32_flat) if f32_flat else None
        out = Tensor._from_handle(_ffi.get_lib().fire_tensor_from_f32(buf_f, len(f32_flat), sh_arr, rank, dev_code))
    req = bool(t.requires_grad) if requires_grad is None else bool(requires_grad)
    if req:
        out.requires_grad_(True)
    return out
