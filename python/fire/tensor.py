"""Python `Tensor` wrapper over native Fire Rust FFI handles."""

from __future__ import annotations

from ctypes import byref, c_size_t, c_uint64
from typing import Any, Sequence

from . import _ffi, _indexing, _tensor_ext, factories
from .factories import (
    Generator, arange, bernoulli, empty, empty_like, finfo, from_bytes, from_dlpack,
    from_numpy, from_torch, full, full_like, iinfo, linspace, ones, ones_like, rand,
    randint, randn, tensor, zeros, zeros_like,
)


def _normalize_shape_args(shape: tuple[Any, ...]) -> list[int]:
    if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
        return [int(d) for d in shape[0]]
    return [int(d) for d in shape]


class Tensor(_tensor_ext.TensorHpMixin):
    """N-dimensional tensor backed by Fire's Rust storage, view algebra, and autograd engine."""

    __slots__ = ("_handle", "__weakref__")

    def __init__(self, _handle: int) -> None:
        self._handle = int(_handle)

    @classmethod
    def _from_handle(cls, handle: int) -> Tensor:
        return cls(_ffi.check_handle(handle))

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        shape: Sequence[int],
        *,
        dtype: str = "f32",
        device: str = "cpu",
        requires_grad: bool = False,
    ) -> Tensor:
        return from_bytes(data, shape, dtype=dtype, device=device, requires_grad=requires_grad)

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_tensor_free(h)
            except Exception:
                pass

    @property
    def handle(self) -> int: return self._handle
    @property
    def ndim(self) -> int: return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_rank(self._handle))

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
    def numel(self) -> int: return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_numel(self._handle))
    @property
    def storage_offset(self) -> int: return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_storage_offset(self._handle))
    @property
    def storage_id(self) -> int: return _ffi.check_handle(_ffi.get_lib().fire_tensor_storage_id(self._handle))
    @property
    def storage_numel(self) -> int: return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_storage_numel(self._handle))
    @property
    def storage_version(self) -> int: return _ffi.check_nonneg(_ffi.get_lib().fire_tensor_storage_version(self._handle))
    @property
    def is_view(self) -> bool: return bool(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_is_view(self._handle)))
    @property
    def is_contiguous(self) -> bool: return bool(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_is_contiguous(self._handle)))
    @property
    def requires_grad(self) -> bool: return bool(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_requires_grad(self._handle)))

    @property
    def dtype(self) -> str:
        code = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_dtype(self._handle))
        return _ffi.CODE_TO_DTYPE.get(code, f"unknown({code})")

    @property
    def device(self) -> str:
        code = _ffi.check_nonneg(_ffi.get_lib().fire_tensor_device(self._handle))
        return _ffi.CODE_TO_DEVICE.get(code, f"unknown({code})")

    def requires_grad_(self, req: bool = True) -> Tensor:
        _ffi.check_status(_ffi.get_lib().fire_tensor_set_requires_grad(self._handle, int(bool(req))))
        return self

    def detach(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_detach(self._handle))
    def clone(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_clone(self._handle))
    def contiguous(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_contiguous(self._handle))

    def to(
        self,
        device_or_dtype: str | None = None,
        *,
        device: str | None = None,
        dtype: str | None = None,
    ) -> Tensor:
        return factories.tensor_to_impl(self, device_or_dtype, device=device, dtype=dtype)

    def view(self, *shape: Any) -> Tensor:
        arr, rank = _ffi.signed_shape_array(_normalize_shape_args(shape))
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_view_signed(self._handle, arr, rank))

    def reshape(self, *shape: Any) -> Tensor:
        arr, rank = _ffi.signed_shape_array(_normalize_shape_args(shape))
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_reshape_signed(self._handle, arr, rank))

    def unsqueeze(self, dim: int) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_unsqueeze(self._handle, int(dim)))
    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_flatten(self._handle, int(start_dim), int(end_dim)))
    def select(self, dim: int, index: int) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_select(self._handle, int(dim), int(index)))
    def transpose(self, dim0: int, dim1: int) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_transpose(self._handle, int(dim0), int(dim1)))

    def squeeze(self, dim: int | None = None) -> Tensor:
        lib = _ffi.get_lib()
        return Tensor._from_handle(lib.fire_tensor_squeeze(self._handle) if dim is None else lib.fire_tensor_squeeze_dim(self._handle, int(dim)))

    def slice(self, dim: int, start: int | None = None, end: int | None = None, step: int = 1) -> Tensor:
        st = int(step)
        if st < 0:
            raise _ffi.FireError(f"slice step must be positive, got {st}", code="INVALID_ARGUMENT")
        has_start, s_val = (0, 0) if start is None else (1, int(start))
        has_end, e_val = (0, 0) if end is None else (1, int(end))
        return Tensor._from_handle(
            _ffi.get_lib().fire_tensor_slice(self._handle, int(dim), has_start, s_val, has_end, e_val, st)
        )

    def permute(self, *dims: Any) -> Tensor:
        rank = self.ndim
        resolved: list[int] = []
        for d in _normalize_shape_args(dims):
            rd = d + rank if d < 0 else d
            if rd < 0 or rd >= rank:
                raise _ffi.FireError(f"Dimension {d} out of range for rank {rank}", code="INVALID_ARGUMENT")
            resolved.append(rd)
        arr, n = _ffi.shape_array(resolved)
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_permute(self._handle, arr, n))

    @property
    def T(self) -> Tensor: return self if self.ndim < 2 else self.permute(*reversed(range(self.ndim)))
    @property
    def mT(self) -> Tensor: return self.transpose(-2, -1)

    def narrow(self, dim: int, start: int, length: int) -> Tensor:
        ln = int(length)
        if ln < 0:
            raise _ffi.FireError(f"narrow length must be non-negative, got {ln}", code="OUT_OF_BOUNDS")
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_narrow_signed(self._handle, int(dim), int(start), ln))

    def expand(self, *shape: Any) -> Tensor:
        arr, rank = _ffi.signed_shape_array(_normalize_shape_args(shape))
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_expand_signed(self._handle, arr, rank))

    def chunk(self, chunks: int, dim: int = 0) -> tuple[Tensor, ...]: return _indexing.tensor_chunk(self, chunks, dim=dim)
    def split(self, split_size: int | Sequence[int], dim: int = 0) -> tuple[Tensor, ...]: return _indexing.tensor_split(self, split_size, dim=dim)

    def repeat_interleave(self, repeats: int, dim: int = 0) -> Tensor:
        r = int(repeats)
        if r < 0:
            raise _ffi.FireError(f"repeats must be non-negative, got {r}", code="INVALID_ARGUMENT")
        return Tensor._from_handle(_ffi.get_lib().fire_op_repeat_interleave(self._handle, r, int(dim)))

    def triu(self, diagonal: int = 0) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_triu(self._handle, int(diagonal)))
    def tril(self, diagonal: int = 0) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_tril(self._handle, int(diagonal)))

    def masked_fill(self, mask: Tensor, value: float | int | bool) -> Tensor:
        if _ffi.is_exact_int(value) and self.dtype in _ffi.INT_DTYPES:
            return Tensor._from_handle(_ffi.get_lib().fire_op_masked_fill_i64(self._handle, mask._handle, value))
        return Tensor._from_handle(_ffi.get_lib().fire_op_masked_fill(self._handle, mask._handle, float(value)))

    def masked_fill_(self, mask: Tensor, value: float | int | bool) -> Tensor:
        if _ffi.is_exact_int(value) and self.dtype in _ffi.INT_DTYPES:
            _ffi.check_status(_ffi.get_lib().fire_op_masked_fill_i64_inplace(self._handle, mask._handle, value))
        else:
            _ffi.check_status(_ffi.get_lib().fire_op_masked_fill_inplace(self._handle, mask._handle, float(value)))
        return self

    def masked_select(self, mask: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_masked_select(self._handle, mask._handle))
    def index_select(self, dim: int, index: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_index_select(self._handle, int(dim), index._handle))
    def gather(self, dim: int, index: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_gather(self._handle, int(dim), index._handle))
    def scatter_add(self, dim: int, index: Tensor, src: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_scatter_add(self._handle, int(dim), index._handle, src._handle))

    def topk(self, k: int, dim: int = -1, largest: bool = True, sorted: bool = True) -> tuple[Tensor, Tensor]:
        kv = int(k)
        if kv < 0:
            raise _ffi.FireError(f"topk k must be non-negative, got {kv}", code="OUT_OF_BOUNDS")
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(
            _ffi.get_lib().fire_op_topk(self._handle, kv, int(dim), int(bool(largest)), int(bool(sorted)), byref(idx_h))
        )
        return (Tensor(val_h), Tensor(int(idx_h.value)))

    def sort(self, dim: int = -1, descending: bool = False) -> tuple[Tensor, Tensor]:
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(_ffi.get_lib().fire_op_sort(self._handle, int(dim), int(bool(descending)), byref(idx_h)))
        return (Tensor(val_h), Tensor(int(idx_h.value)))

    def argsort(self, dim: int = -1, descending: bool = False) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_op_argsort(self._handle, int(dim), int(bool(descending))))

    # Extended math, linalg, reductions, and padding methods
    def sin(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_sin(self._handle))
    def cos(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_cos(self._handle))
    def residual_rms768(self, branch: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
        """Return FP32 sum and its FP16 RMSNorm from one CUDA launch."""
        norm = c_uint64()
        stream = _ffi.check_handle(_ffi.get_lib().fire_residual_rms768(
            self._handle, branch._handle, eps, byref(norm)))
        return Tensor._from_handle(stream), Tensor._from_handle(norm.value)

    def mix_rms768(self, branch: Tensor, a: Tensor, b: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
        """Return a*self + b*branch in FP32 and its FP16 RMSNorm."""
        norm = c_uint64()
        stream = _ffi.check_handle(_ffi.get_lib().fire_mix_rms768(
            self._handle, branch._handle, a._handle, b._handle, eps, byref(norm)))
        return Tensor._from_handle(stream), Tensor._from_handle(norm.value)

    def mlp_residual4(self, projection: Tensor) -> Tensor:
        """Add four times an FP16 or FP32 MLP projection to this FP32 stream."""
        return Tensor._from_handle(_ffi.get_lib().fire_mlp_residual4(self._handle, projection._handle))

    def softcap15(self) -> Tensor:
        """FP16 CUDA logits to FP32 with NanoChat softcap."""
        return Tensor._from_handle(_ffi.get_lib().fire_softcap15(self._handle))

    def scaled_relu2(self) -> Tensor:
        """Fused CUDA FP16 (ReLU(x) / 2)^2 with FP32 intermediates."""
        return Tensor._from_handle(_ffi.get_lib().fire_scaled_relu2(self._handle))

    def square(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_square(self._handle))
    def reciprocal(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_reciprocal(self._handle))
    def exp(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(2, self._handle))
    def log(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(3, self._handle))
    def sqrt(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(4, self._handle))
    def rsqrt(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(5, self._handle))
    def silu(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(6, self._handle))
    def gelu(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(7, self._handle))
    def relu(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(8, self._handle))
    def tanh(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(9, self._handle))
    def sigmoid(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(10, self._handle))
    def outer(self, other: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_outer(self._handle, other._handle))
    def matmul_fp32_out(self, other: Tensor) -> Tensor:
        """Multiply two CUDA FP16 matrices with FP32 accumulation and output."""
        return Tensor._from_handle(_ffi.get_lib().fire_op_matmul_fp32_out(self._handle, other._handle))

    def linear_fp32_grad(self, weight: Tensor, fp32_out: bool = False) -> Tensor:
        """CUDA FP16 [N,K] @ FP32 weight[M,K].T with FP16 operands and FP32 dW."""
        return Tensor._from_handle(_ffi.get_lib().fire_op_linear_fp32_grad(
            self._handle, weight._handle, int(fp32_out)
        ))

    def matmul(self, other: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_matmul(self._handle, other._handle))

    def clamp(self, min: float | None = None, max: float | None = None) -> Tensor:
        has_lo, lo = (0, 0.0) if min is None else (1, float(min))
        has_hi, hi = (0, 0.0) if max is None else (1, float(max))
        return Tensor._from_handle(_ffi.get_lib().fire_clamp(self._handle, has_lo, lo, has_hi, hi))

    def addmm(self, mat1: Tensor, mat2: Tensor, *, beta: float = 1.0, alpha: float = 1.0) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_addmm(self._handle, mat1._handle, mat2._handle, float(beta), float(alpha)))

    def sum(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> Tensor:
        from . import ops
        return ops.sum(self, dim=dim, keepdim=keepdim)

    def mean(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> Tensor:
        from . import ops
        return ops.mean(self, dim=dim, keepdim=keepdim)

    def var(self, dim: int | Sequence[int] | None = None, *, correction: int | None = None, keepdim: bool = False, unbiased: bool | None = None) -> Tensor:
        from . import ops
        return ops.var(self, dim=dim, correction=correction, keepdim=keepdim, unbiased=unbiased)

    def max(self, dim: int = -1, keepdim: bool = False) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_reduce(3, self._handle, int(dim), int(bool(keepdim))))
    def argmax(self, dim: int = -1, keepdim: bool = False) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_argmax(self._handle, int(dim), int(bool(keepdim))))
    def argmin(self, dim: int = -1, keepdim: bool = False) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_argmin(self._handle, int(dim), int(bool(keepdim))))
    def softmax(self, dim: int = -1) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_softmax(self._handle, int(dim), 0))
    def log_softmax(self, dim: int = -1) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_softmax(self._handle, int(dim), 1))

    def min(self, dim: int, keepdim: bool = False) -> tuple[Tensor, Tensor]:
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(_ffi.get_lib().fire_min_dim(self._handle, int(dim), int(bool(keepdim)), byref(idx_h)))
        return (Tensor(val_h), Tensor(int(idx_h.value)))

    def vector_norm(self, ord: float | str = 2.0, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> Tensor:
        from . import ops
        return ops.vector_norm(self, ord=ord, dim=dim, keepdim=keepdim)

    def pad(self, pad: Sequence[int], value: float = 0.0) -> Tensor:
        arr, n = _ffi.signed_shape_array(list(pad))
        return Tensor._from_handle(_ffi.get_lib().fire_pad(self._handle, arr, n, float(value)))

    def add_(self, other: Tensor, alpha: float = 1.0) -> Tensor:
        _ffi.check_status(_ffi.get_lib().fire_tensor_add_scaled_inplace(self._handle, other._handle, float(alpha)))
        return self

    def fill_(self, val: float | int | bool) -> Tensor:
        if _ffi.is_exact_int(val) and self.dtype in _ffi.INT_DTYPES:
            _ffi.check_status(_ffi.get_lib().fire_tensor_fill_i64_inplace(self._handle, val))
        else:
            _ffi.check_status(_ffi.get_lib().fire_tensor_fill_inplace(self._handle, float(val)))
        return self

    def zero_(self) -> Tensor:
        _ffi.check_status(_ffi.get_lib().fire_tensor_zero_inplace(self._handle))
        return self

    def copy_(self, src: Tensor) -> Tensor:
        _ffi.check_status(_ffi.get_lib().fire_tensor_copy_inplace(self._handle, src._handle))
        return self

    def uniform_(self, low: float = 0.0, high: float = 1.0, generator: Generator | None = None) -> Tensor:
        _ffi.check_status(_ffi.get_lib().fire_tensor_uniform_inplace(self._handle, float(low), float(high), 0 if generator is None else generator.handle))
        return self

    def normal_(self, mean: float = 0.0, std: float = 1.0, generator: Generator | None = None) -> Tensor:
        _ffi.check_status(_ffi.get_lib().fire_tensor_normal_inplace(self._handle, float(mean), float(std), 0 if generator is None else generator.handle))
        return self

    def multinomial(self, num_samples: int, replacement: bool = False, generator: Generator | None = None) -> Tensor:
        ns = int(num_samples)
        if ns < 0:
            raise _ffi.FireError(f"multinomial num_samples must be non-negative, got {ns}", code="INVALID_ARGUMENT")
        return Tensor._from_handle(_ffi.get_lib().fire_tensor_multinomial(self._handle, ns, int(bool(replacement)), 0 if generator is None else generator.handle))

    def isnan(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_isnan(self._handle))
    def isinf(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_isinf(self._handle))
    def logical_not(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_logical_not(self._handle))
    def logical_and(self, other: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_logical_and(self._handle, other._handle))
    def logical_or(self, other: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_logical_or(self._handle, other._handle))

    def any(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        lib = _ffi.get_lib()
        return Tensor._from_handle(lib.fire_op_any_all_tensor(self._handle, 0) if dim is None else lib.fire_op_any_all_dim(self._handle, int(dim), int(bool(keepdim)), 0))

    def all(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        lib = _ffi.get_lib()
        return Tensor._from_handle(lib.fire_op_any_all_tensor(self._handle, 1) if dim is None else lib.fire_op_any_all_dim(self._handle, int(dim), int(bool(keepdim)), 1))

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
        _ffi.check_status(_ffi.get_lib().fire_tensor_set_grad(self._handle, 0 if value is None else value._handle))

    def zero_grad(self) -> None: _ffi.check_status(_ffi.get_lib().fire_tensor_zero_grad(self._handle))
    def to_bytes(self) -> bytes: return factories.tensor_to_bytes(self)
    def tolist(self) -> Any: return factories.unflatten(factories.tensor_flat_values(self), self.shape)
    def to_torch(self) -> Any: return factories.to_torch_impl(self)
    def __getitem__(self, key: Any) -> Tensor: return _indexing.tensor_getitem(self, key)
    def __setitem__(self, key: Any, value: Any) -> None: _indexing.tensor_setitem(self, key, value)

    def item(self) -> float | int | bool:
        if self.numel != 1:
            raise _ffi.FireError(f"item() requires 1 element, got {self.numel}", code="INVALID_ARGUMENT")
        return factories.tensor_flat_values(self)[0]

    def __bool__(self) -> bool:
        if self.numel != 1:
            raise _ffi.FireError("Boolean value of Tensor with more than one value is ambiguous", code="INVALID_ARGUMENT")
        return bool(self.item())

    def _lift_scalar(self, val: Any) -> Tensor | None:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        sh_arr, rank = _ffi.shape_array(() if self.ndim == 0 else (1,))
        dt = self.dtype
        dt_code, dev_code = _ffi.parse_dtype(dt), _ffi.parse_device(self.device)
        if _ffi.is_exact_int(val) and dt in _ffi.INT_DTYPES:
            h = _ffi.get_lib().fire_tensor_full_i64(sh_arr, rank, val, dt_code, dev_code)
        else:
            h = _ffi.get_lib().fire_tensor_full_dtype(sh_arr, rank, float(val), dt_code, dev_code)
        return Tensor._from_handle(h)

    def _binary_op(self, op_code: int, other: Any, *, reverse: bool = False) -> Any:
        rhs = other if isinstance(other, Tensor) else self._lift_scalar(other)
        if rhs is None:
            return NotImplemented
        a_h, b_h = (rhs._handle, self._handle) if reverse else (self._handle, rhs._handle)
        return Tensor._from_handle(_ffi.get_lib().fire_op_binary(op_code, a_h, b_h))

    def __add__(self, other: Any) -> Any: return self._binary_op(0, other)
    def __radd__(self, other: Any) -> Any: return self._binary_op(0, other, reverse=True)
    def __sub__(self, other: Any) -> Any: return self._binary_op(1, other)
    def __rsub__(self, other: Any) -> Any: return self._binary_op(1, other, reverse=True)
    def __mul__(self, other: Any) -> Any: return self._binary_op(2, other)
    def __rmul__(self, other: Any) -> Any: return self._binary_op(2, other, reverse=True)
    def __truediv__(self, other: Any) -> Any: return self._binary_op(3, other)
    def __rtruediv__(self, other: Any) -> Any: return self._binary_op(3, other, reverse=True)
    def __matmul__(self, other: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_matmul(self._handle, other._handle))
    def __neg__(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(0, self._handle))
    def __abs__(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_unary(1, self._handle))

    def pow(self, exponent: Tensor | float | int) -> Tensor:
        res = self.__pow__(exponent)
        if res is NotImplemented:
            raise _ffi.FireError(f"Unsupported pow exponent type: {type(exponent).__name__}", code="INVALID_ARGUMENT")
        return res

    def __pow__(self, exponent: Any) -> Any:
        if isinstance(exponent, Tensor):
            return Tensor._from_handle(_ffi.get_lib().fire_op_pow_tensor(self._handle, exponent._handle))
        if isinstance(exponent, bool) or not isinstance(exponent, (int, float)):
            return NotImplemented
        return Tensor._from_handle(_ffi.get_lib().fire_op_pow_scalar(self._handle, float(exponent)))

    def __rpow__(self, base: Any) -> Any:
        lhs = base if isinstance(base, Tensor) else self._lift_scalar(base)
        if lhs is None:
            return NotImplemented
        return Tensor._from_handle(_ffi.get_lib().fire_op_pow_tensor(lhs._handle, self._handle))

    def _compare(self, code: int, other: Any) -> Any:
        if isinstance(other, Tensor):
            return Tensor._from_handle(_ffi.get_lib().fire_op_compare(code, self._handle, other._handle))
        if _ffi.is_exact_int(other):
            return Tensor._from_handle(_ffi.get_lib().fire_op_compare_scalar_i64(code, self._handle, other))
        if isinstance(other, (int, float, bool)):
            return Tensor._from_handle(_ffi.get_lib().fire_op_compare_scalar(code, self._handle, float(other)))
        return NotImplemented

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        if other is None:
            return False
        res = self._compare(0, other)
        return False if res is NotImplemented else res

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        if other is None:
            return True
        res = self._compare(1, other)
        return True if res is NotImplemented else res

    def __lt__(self, other: Any) -> Any: return self._compare(2, other)
    def __le__(self, other: Any) -> Any: return self._compare(3, other)
    def __gt__(self, other: Any) -> Any: return self._compare(4, other)
    def __ge__(self, other: Any) -> Any: return self._compare(5, other)
    def __invert__(self) -> Tensor: return self.logical_not()
    def __and__(self, other: Tensor) -> Tensor: return self.logical_and(other)
    def __or__(self, other: Tensor) -> Tensor: return self.logical_or(other)

    def __repr__(self) -> str:
        return (
            f"fire.Tensor(shape={self.shape}, dtype='{self.dtype}', device='{self.device}', "
            f"requires_grad={self.requires_grad})"
        )


__all__ = [
    "Generator", "Tensor", "arange", "bernoulli", "empty", "empty_like", "finfo", "from_bytes",
    "from_dlpack", "from_numpy", "from_torch", "full", "full_like", "iinfo", "linspace",
    "ones", "ones_like", "rand", "randint", "randn", "tensor", "zeros", "zeros_like",
]
