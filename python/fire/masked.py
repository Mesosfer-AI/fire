"""PyTorch-compatible `MaskedTensor` and differentiable `fire.masked` operations."""

from __future__ import annotations

from ctypes import byref, c_uint64
from typing import Any, Callable, Sequence

from . import _ffi, _ffi_comp, memory, ops, ops_comp
from .factories import full
from .tensor import Tensor


def _normalize_dims(dim: int | Sequence[int] | None) -> list[int]:
    if dim is None:
        return []
    if isinstance(dim, (list, tuple)):
        return [_ffi.check_ssize_t(d, "dim") for d in dim]
    return [_ffi.check_ssize_t(dim, "dim")]


def _parse_ord(ord: float | int | str) -> float:
    if isinstance(ord, str):
        key = ord.strip().lower()
        if key == "inf":
            return float("inf")
        if key == "-inf":
            return float("-inf")
        if key == "fro":
            return 2.0
        raise _ffi.FireError(f"Unsupported masked norm ord '{ord}'", code="INVALID_ARGUMENT")
    return float(ord)


def _resolve_correction(correction: int | None, unbiased: bool | None) -> int:
    if correction is not None and unbiased is not None:
        raise ValueError("Cannot specify both 'correction' and 'unbiased'")
    if correction is not None:
        return _ffi.check_size_t(correction, "correction")
    return 0 if unbiased is False else 1


def _reduce_mask_any(mask: Tensor, dim: int | Sequence[int] | None, keepdim: bool) -> Tensor:
    dims = _normalize_dims(dim)
    rank = mask.ndim
    with memory.no_grad():
        if rank == 0:
            if not dims or (len(dims) == 1 and dims[0] in (0, -1)):
                return mask
            raise _ffi.FireError(f"Invalid reduction dims {dims} for 0-D mask", code="INVALID_ARGUMENT")
        if not dims:
            out = mask.any()
            return out.reshape((1,) * rank) if keepdim else out
        axes: list[int] = []
        seen: set[int] = set()
        for d in dims:
            u = d + rank if d < 0 else d
            if u < 0 or u >= rank:
                raise _ffi.FireError(f"Dimension {d} out of range for shape {mask.shape}", code="INVALID_ARGUMENT")
            if u in seen:
                raise _ffi.FireError(f"Duplicate reduction dimension {d}", code="INVALID_ARGUMENT")
            seen.add(u)
            axes.append(u)
        out = mask
        for ax in sorted(axes, reverse=True):
            out = out.any(dim=ax, keepdim=keepdim)
        return out


class MaskedTensor:
    """Differentiable masked tensor pairing a data `Tensor` with a `bool` validity mask."""

    __slots__ = ("_data", "_mask")

    def __init__(self, data: Tensor, mask: Tensor) -> None:
        if not isinstance(data, Tensor) or not isinstance(mask, Tensor):
            raise _ffi.FireError("MaskedTensor requires Tensor data and mask", code="INVALID_ARGUMENT")
        if mask.dtype != "bool":
            raise _ffi.FireError(f"MaskedTensor mask must have dtype 'bool', got '{mask.dtype}'", code="DTYPE_MISMATCH")
        if data.device != mask.device:
            raise _ffi.FireError(
                f"MaskedTensor data and mask device mismatch ({data.device} vs {mask.device})",
                code="DEVICE_MISMATCH",
            )
        if data.shape != mask.shape:
            data, mask = ops_comp.broadcast_tensors(data, mask)
        self._data = data
        self._mask = mask

    def get_data(self) -> Tensor: return self._data
    def get_mask(self) -> Tensor: return self._mask
    @property
    def shape(self) -> tuple[int, ...]: return self._data.shape
    @property
    def ndim(self) -> int: return self._data.ndim
    @property
    def numel(self) -> int: return self._data.numel
    @property
    def dtype(self) -> str: return self._data.dtype
    @property
    def device(self) -> str: return self._data.device
    @property
    def requires_grad(self) -> bool: return self._data.requires_grad

    def to_tensor(self, value: float | int) -> Tensor:
        """Materializes a dense `Tensor`, replacing masked-out positions with `value`."""
        fill = full((), value, dtype=self.dtype, device=self.device)
        return ops.where(self._mask, self._data, fill)

    def _binary(
        self, other: Any, lhs_fill: float, rhs_fill: float, op_fn: Callable[[Tensor, Tensor], Tensor],
        *, reverse: bool = False,
    ) -> Any:
        if isinstance(other, (MaskedTensor, Tensor)):
            is_mt = isinstance(other, MaskedTensor)
            other_data = other._data if is_mt else other
            if self.device != other_data.device:
                raise _ffi.FireError(f"Device mismatch ({self.device} vs {other_data.device})", code="DEVICE_MISMATCH")
            if self.dtype != other_data.dtype:
                raise _ffi.FireError(f"DType mismatch ({self.dtype} vs {other_data.dtype})", code="DTYPE_MISMATCH")
            with memory.no_grad():
                out_mask = (
                    self._mask.logical_and(other._mask)
                    if is_mt
                    else ops_comp.broadcast_tensors(other_data.detach(), self._mask)[1]
                )
            common = out_mask.shape
            lhs = self._data if self.shape == common else self._data.expand(common)
            rhs = other_data if other_data.shape == common else other_data.expand(common)
            l_fill, r_fill = (rhs_fill, lhs_fill) if reverse else (lhs_fill, rhs_fill)
            lhs_safe = ops.where(out_mask, lhs, full((), l_fill, dtype=self.dtype, device=self.device))
            rhs_safe = ops.where(out_mask, rhs, full((), r_fill, dtype=self.dtype, device=self.device))
            out_data = op_fn(rhs_safe, lhs_safe) if reverse else op_fn(lhs_safe, rhs_safe)
            return MaskedTensor(out_data, out_mask)
        if not isinstance(other, bool) and isinstance(other, (int, float)):
            fill_val = rhs_fill if reverse else lhs_fill
            safe = ops.where(self._mask, self._data, full((), fill_val, dtype=self.dtype, device=self.device))
            sc = full((), float(other), dtype=self.dtype, device=self.device)
            out_data = op_fn(sc, safe) if reverse else op_fn(safe, sc)
            return MaskedTensor(out_data, self._mask)
        return NotImplemented

    def _unary(self, safe_fill: float, op_fn: Callable[[Tensor], Tensor]) -> MaskedTensor:
        safe = ops.where(self._mask, self._data, full((), safe_fill, dtype=self.dtype, device=self.device))
        return MaskedTensor(op_fn(safe), self._mask)

    def __add__(self, other: Any) -> Any: return self._binary(other, 0.0, 0.0, ops.add)
    def __radd__(self, other: Any) -> Any: return self._binary(other, 0.0, 0.0, ops.add, reverse=True)
    def __sub__(self, other: Any) -> Any: return self._binary(other, 0.0, 0.0, ops.sub)
    def __rsub__(self, other: Any) -> Any: return self._binary(other, 0.0, 0.0, ops.sub, reverse=True)
    def __mul__(self, other: Any) -> Any: return self._binary(other, 0.0, 0.0, ops.mul)
    def __rmul__(self, other: Any) -> Any: return self._binary(other, 0.0, 0.0, ops.mul, reverse=True)
    def __truediv__(self, other: Any) -> Any: return self._binary(other, 0.0, 1.0, ops.div)
    def __rtruediv__(self, other: Any) -> Any: return self._binary(other, 0.0, 1.0, ops.div, reverse=True)
    def __neg__(self) -> MaskedTensor: return self.neg()
    def __abs__(self) -> MaskedTensor: return self.abs()

    def _checked_binary(
        self, name: str, other: Any, lhs_fill: float, rhs_fill: float, op_fn: Callable[[Tensor, Tensor], Tensor]
    ) -> MaskedTensor:
        res = self._binary(other, lhs_fill, rhs_fill, op_fn)
        if res is NotImplemented:
            raise _ffi.FireError(
                f"Unsupported operand type for MaskedTensor.{name}: {type(other).__name__}", code="INVALID_ARGUMENT"
            )
        return res

    def add(self, other: Any) -> MaskedTensor: return self._checked_binary("add", other, 0.0, 0.0, ops.add)
    def sub(self, other: Any) -> MaskedTensor: return self._checked_binary("sub", other, 0.0, 0.0, ops.sub)
    def mul(self, other: Any) -> MaskedTensor: return self._checked_binary("mul", other, 0.0, 0.0, ops.mul)
    def div(self, other: Any) -> MaskedTensor: return self._checked_binary("div", other, 0.0, 1.0, ops.div)
    def neg(self) -> MaskedTensor: return self._unary(0.0, ops.neg)
    def abs(self) -> MaskedTensor: return self._unary(0.0, ops.abs)
    def exp(self) -> MaskedTensor: return self._unary(0.0, ops.exp)
    def log(self) -> MaskedTensor: return self._unary(1.0, ops.log)
    def sqrt(self) -> MaskedTensor: return self._unary(1.0, ops.sqrt)

    def sum(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> MaskedTensor:
        return MaskedTensor(sum(self, dim=dim, keepdim=keepdim), _reduce_mask_any(self._mask, dim, keepdim))

    def prod(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> MaskedTensor:
        return MaskedTensor(prod(self, dim=dim, keepdim=keepdim), _reduce_mask_any(self._mask, dim, keepdim))

    def mean(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> MaskedTensor:
        return MaskedTensor(mean(self, dim=dim, keepdim=keepdim), _reduce_mask_any(self._mask, dim, keepdim))

    def var(
        self,
        dim: int | Sequence[int] | None = None,
        unbiased: bool | None = None,
        *,
        correction: int | None = None,
        keepdim: bool = False,
    ) -> MaskedTensor:
        return MaskedTensor(
            var(self, dim=dim, unbiased=unbiased, correction=correction, keepdim=keepdim),
            _reduce_mask_any(self._mask, dim, keepdim),
        )

    def std(
        self,
        dim: int | Sequence[int] | None = None,
        unbiased: bool | None = None,
        *,
        correction: int | None = None,
        keepdim: bool = False,
    ) -> MaskedTensor:
        return MaskedTensor(
            std(self, dim=dim, unbiased=unbiased, correction=correction, keepdim=keepdim),
            _reduce_mask_any(self._mask, dim, keepdim),
        )

    def amax(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> MaskedTensor:
        return MaskedTensor(amax(self, dim=dim, keepdim=keepdim), _reduce_mask_any(self._mask, dim, keepdim))

    def amin(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> MaskedTensor:
        return MaskedTensor(amin(self, dim=dim, keepdim=keepdim), _reduce_mask_any(self._mask, dim, keepdim))

    def norm(
        self, ord: float | int | str = 2.0, dim: int | Sequence[int] | None = None, keepdim: bool = False
    ) -> MaskedTensor:
        return MaskedTensor(norm(self, ord=ord, dim=dim, keepdim=keepdim), _reduce_mask_any(self._mask, dim, keepdim))

    def logsumexp(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> MaskedTensor:
        return MaskedTensor(logsumexp(self, dim=dim, keepdim=keepdim), _reduce_mask_any(self._mask, dim, keepdim))

    def median(self, dim: int | None = None, keepdim: bool = False) -> MaskedTensor:
        has_d, d_val = (0, 0) if dim is None else (1, _ffi.check_ssize_t(dim, "dim"))
        om = c_uint64(0)
        dh = _ffi.get_lib().fire_masked_median(self._data.handle, self._mask.handle, has_d, d_val, int(bool(keepdim)), byref(om))
        return MaskedTensor(*_ffi.wrap_handles_safe((dh, om.value), Tensor._from_handle))

    def __repr__(self) -> str:
        return f"fire.masked.MaskedTensor(shape={self.shape}, dtype='{self.dtype}', device='{self.device}')"


def masked_tensor(data: Tensor, mask: Tensor, requires_grad: bool = False) -> MaskedTensor:
    """Constructs a leaf `MaskedTensor` from a detached clone of `data`."""
    if not isinstance(data, Tensor) or not isinstance(mask, Tensor):
        raise _ffi.FireError("MaskedTensor requires Tensor data and mask", code="INVALID_ARGUMENT")
    leaf = data.detach().clone()
    if requires_grad:
        leaf.requires_grad_(True)
    return MaskedTensor(leaf, mask)


def as_masked_tensor(data: Tensor, mask: Tensor) -> MaskedTensor:
    """Wraps `data` and `mask` in a `MaskedTensor` preserving `data`'s autograd history."""
    return MaskedTensor(data, mask)


def is_masked_tensor(obj: Any) -> bool:
    """Returns `True` when `obj` is a `fire.masked.MaskedTensor`."""
    return isinstance(obj, MaskedTensor)


# ============================================================================
# Functional `fire.masked` Reductions, Normalizations & Scans (17 Ops)
# ============================================================================

def _unpack_masked(input: Tensor | MaskedTensor, mask: Tensor | None) -> tuple[Tensor, int]:
    if isinstance(input, MaskedTensor):
        if mask is not None:
            raise _ffi.FireError(
                "Cannot pass both a MaskedTensor input and an explicit mask argument", code="INVALID_ARGUMENT"
            )
        return (input.get_data(), input.get_mask().handle)
    return (input, 0 if mask is None else mask.handle)


def _masked_reduce(
    op_name: str,
    input: Tensor | MaskedTensor,
    dim: int | Sequence[int] | None,
    keepdim: bool,
    mask: Tensor | None,
    *,
    correction: int = 0,
    ord: float = 2.0,
) -> Tensor:
    data_t, mask_h = _unpack_masked(input, mask)
    dim_arr, ndims = _ffi.signed_shape_array(_normalize_dims(dim))
    return Tensor._from_handle(
        _ffi.get_lib().fire_masked_reduce(
            data_t.handle, mask_h, dim_arr, ndims, int(bool(keepdim)),
            _ffi_comp.MASKED_REDUCE_CODES[op_name], correction, float(ord),
        )
    )


def _masked_dim_op(
    op_name: str,
    input: Tensor | MaskedTensor,
    dim: int | None,
    keepdim: bool,
    mask: Tensor | None,
    *,
    ord: float = 2.0,
    eps: float = 1e-12,
) -> Tensor:
    data_t, mask_h = _unpack_masked(input, mask)
    has_dim, dim_val = (0, 0) if dim is None else (1, _ffi.check_ssize_t(dim, "dim"))
    return Tensor._from_handle(
        _ffi.get_lib().fire_masked_dim_op(
            data_t.handle, mask_h, has_dim, dim_val, int(bool(keepdim)),
            _ffi_comp.MASKED_DIM_OP_CODES[op_name], float(ord), float(eps),
        )
    )


def sum(input: Tensor | MaskedTensor, dim: int | Sequence[int] | None = None, *, keepdim: bool = False, mask: Tensor | None = None) -> Tensor: return _masked_reduce("sum", input, dim, keepdim, mask)
def prod(input: Tensor | MaskedTensor, dim: int | Sequence[int] | None = None, *, keepdim: bool = False, mask: Tensor | None = None) -> Tensor: return _masked_reduce("prod", input, dim, keepdim, mask)
def mean(input: Tensor | MaskedTensor, dim: int | Sequence[int] | None = None, *, keepdim: bool = False, mask: Tensor | None = None) -> Tensor: return _masked_reduce("mean", input, dim, keepdim, mask)

def var(
    input: Tensor | MaskedTensor, dim: int | Sequence[int] | None = None, unbiased: bool | None = None,
    *, correction: int | None = None, keepdim: bool = False, mask: Tensor | None = None,
) -> Tensor:
    return _masked_reduce("var", input, dim, keepdim, mask, correction=_resolve_correction(correction, unbiased))

def std(
    input: Tensor | MaskedTensor, dim: int | Sequence[int] | None = None, unbiased: bool | None = None,
    *, correction: int | None = None, keepdim: bool = False, mask: Tensor | None = None,
) -> Tensor:
    return _masked_reduce("std", input, dim, keepdim, mask, correction=_resolve_correction(correction, unbiased))

def amax(input: Tensor | MaskedTensor, dim: int | Sequence[int] | None = None, *, keepdim: bool = False, mask: Tensor | None = None) -> Tensor: return _masked_reduce("amax", input, dim, keepdim, mask)
def amin(input: Tensor | MaskedTensor, dim: int | Sequence[int] | None = None, *, keepdim: bool = False, mask: Tensor | None = None) -> Tensor: return _masked_reduce("amin", input, dim, keepdim, mask)
def norm(input: Tensor | MaskedTensor, ord: float | int | str = 2.0, dim: int | Sequence[int] | None = None, *, keepdim: bool = False, mask: Tensor | None = None) -> Tensor: return _masked_reduce("norm", input, dim, keepdim, mask, ord=_parse_ord(ord))
def logsumexp(input: Tensor | MaskedTensor, dim: int | Sequence[int] | None = None, *, keepdim: bool = False, mask: Tensor | None = None) -> Tensor: return _masked_reduce("logsumexp", input, dim, keepdim, mask)
def softmax(input: Tensor | MaskedTensor, dim: int, *, mask: Tensor | None = None) -> Tensor: return _masked_dim_op("softmax", input, _ffi.check_ssize_t(dim, "dim"), False, mask)
def log_softmax(input: Tensor | MaskedTensor, dim: int, *, mask: Tensor | None = None) -> Tensor: return _masked_dim_op("log_softmax", input, _ffi.check_ssize_t(dim, "dim"), False, mask)
def softmin(input: Tensor | MaskedTensor, dim: int, *, mask: Tensor | None = None) -> Tensor: return _masked_dim_op("softmin", input, _ffi.check_ssize_t(dim, "dim"), False, mask)
def normalize(input: Tensor | MaskedTensor, ord: float | int | str, dim: int, *, eps: float = 1e-12, mask: Tensor | None = None) -> Tensor: return _masked_dim_op("normalize", input, _ffi.check_ssize_t(dim, "dim"), False, mask, ord=_parse_ord(ord), eps=eps)
def cumsum(input: Tensor | MaskedTensor, dim: int, *, mask: Tensor | None = None) -> Tensor: return _masked_dim_op("cumsum", input, _ffi.check_ssize_t(dim, "dim"), False, mask)
def cumprod(input: Tensor | MaskedTensor, dim: int, *, mask: Tensor | None = None) -> Tensor: return _masked_dim_op("cumprod", input, _ffi.check_ssize_t(dim, "dim"), False, mask)
def argmax(input: Tensor | MaskedTensor, dim: int | None = None, *, keepdim: bool = False, mask: Tensor | None = None) -> Tensor: return _masked_dim_op("argmax", input, dim, keepdim, mask)
def argmin(input: Tensor | MaskedTensor, dim: int | None = None, *, keepdim: bool = False, mask: Tensor | None = None) -> Tensor: return _masked_dim_op("argmin", input, dim, keepdim, mask)


def median(
    input: Tensor | MaskedTensor, dim: int | None = -1, *, keepdim: bool = False, mask: Tensor | None = None
) -> Tensor:
    data_t, mh = _unpack_masked(input, mask)
    mt = full(data_t.shape, True, dtype="bool", device=data_t.device) if mh == 0 else None
    has_d, d_val = (0, 0) if dim is None else (1, _ffi.check_ssize_t(dim, "dim"))
    return Tensor._from_handle(
        _ffi.get_lib().fire_masked_median(data_t.handle, mt.handle if mt is not None else mh, has_d, d_val, int(bool(keepdim)), None)
    )


def logaddexp(
    input: Tensor | MaskedTensor,
    other: Tensor | MaskedTensor,
    *,
    input_mask: Tensor | None = None,
    other_mask: Tensor | None = None,
) -> Tensor | MaskedTensor:
    a_t, ma_h = _unpack_masked(input, input_mask)
    b_t, mb_h = _unpack_masked(other, other_mask)
    ma_f = full(a_t.shape, True, dtype="bool", device=a_t.device) if ma_h == 0 else None
    mb_f = full(b_t.shape, True, dtype="bool", device=b_t.device) if mb_h == 0 else None
    ah, bh = (ma_f.handle if ma_f is not None else ma_h), (mb_f.handle if mb_f is not None else mb_h)
    if isinstance(input, MaskedTensor) or isinstance(other, MaskedTensor):
        om = c_uint64(0)
        dh = _ffi.get_lib().fire_masked_logaddexp(a_t.handle, ah, b_t.handle, bh, byref(om))
        return MaskedTensor(*_ffi.wrap_handles_safe((dh, om.value), Tensor._from_handle))
    return Tensor._from_handle(_ffi.get_lib().fire_masked_logaddexp(a_t.handle, ah, b_t.handle, bh, None))


__all__ = [
    "MaskedTensor", "masked_tensor", "as_masked_tensor", "is_masked_tensor",
    "sum", "prod", "mean", "var", "std", "amax", "amin", "argmax", "argmin",
    "norm", "logsumexp", "softmax", "log_softmax", "softmin", "normalize", "cumsum", "cumprod",
    "median", "logaddexp",
]
