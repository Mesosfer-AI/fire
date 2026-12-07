"""Wave 14 out-of-place `*_copy` view ops with independent storage and full autograd flow."""

from __future__ import annotations

import builtins
import operator
from typing import Any, Sequence

from . import _ffi, fft, memory, ops_ext, ops_longtail, ops_stats_scatter
from .tensor import Tensor


def _require_tensor(val: Any, op: str) -> Tensor:
    if not isinstance(val, Tensor):
        raise TypeError(f"{op}(): argument 'input' must be Tensor, not {type(val).__name__}")
    return val


def _check_int(val: Any, name: str) -> int:
    if isinstance(val, builtins.bool):
        raise _ffi.FireError(f"'{name}' must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        return builtins.int(operator.index(val))
    except TypeError as exc:
        raise _ffi.FireError(f"'{name}' must be an int, got {val!r}", code="INVALID_ARGUMENT") from exc


def _unpack_int_seq(args: tuple[Any, ...], kw_val: Sequence[int] | None, kw_name: str, op: str) -> list[int]:
    if kw_val is not None:
        if args:
            raise _ffi.FireError(f"{op}(): duplicate '{kw_name}' argument", code="INVALID_ARGUMENT")
        raw: Any = kw_val
    elif len(args) == 1 and isinstance(args[0], Sequence) and not isinstance(args[0], (str, bytes, bytearray)):
        raw = args[0]
    else:
        raw = args
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise _ffi.FireError(f"{op}(): '{kw_name}' must be a sequence of ints", code="INVALID_ARGUMENT")
    return [_check_int(v, kw_name) for v in raw]


def _maybe_out(res: Tensor, out: Tensor | None, op: str) -> Tensor:
    if out is None:
        return res
    if not isinstance(out, Tensor):
        raise _ffi.FireError(f"{op}(): 'out' must be a Tensor, got {type(out).__name__}", code="INVALID_ARGUMENT")
    if tuple(out.shape) != tuple(res.shape):
        raise _ffi.FireError(
            f"{op}(): out tensor shape {tuple(out.shape)} does not match result shape {tuple(res.shape)}",
            code="SHAPE_MISMATCH",
        )
    out.copy_(res)
    return out


def _maybe_out_seq(res: tuple[Tensor, ...], out: Sequence[Tensor] | None, op: str) -> tuple[Tensor, ...]:
    if out is None:
        return res
    if isinstance(out, (str, bytes, bytearray)) or not isinstance(out, Sequence):
        raise _ffi.FireError(f"{op}(): 'out' must be a sequence of Tensors", code="INVALID_ARGUMENT")
    if len(out) != len(res):
        raise _ffi.FireError(
            f"{op}(): out length ({len(out)}) must match number of outputs ({len(res)})",
            code="INVALID_ARGUMENT",
        )
    return tuple(_maybe_out(r, o, op) for r, o in zip(res, out))


# ---------------------------------------------------------------------------
# All 15 Differentiable `*_copy` Operations (Fresh Storage + Full Autograd)
# ---------------------------------------------------------------------------

def view_copy(
    input: Tensor,
    *shape: Any,
    size: Sequence[int] | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Returns a copy of `input` reshaped to `size` with independent storage (`torch.view_copy`)."""
    _require_tensor(input, "view_copy")
    dims = _unpack_int_seq(shape, size, "size", "view_copy")
    return _maybe_out(input.view(*dims).clone(), out, "view_copy")


def permute_copy(
    input: Tensor,
    *args: Any,
    dims: Sequence[int] | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Returns a permuted copy of `input` with independent storage (`torch.permute_copy`)."""
    _require_tensor(input, "permute_copy")
    order = _unpack_int_seq(args, dims, "dims", "permute_copy")
    return _maybe_out(input.permute(*order).clone(), out, "permute_copy")


def transpose_copy(
    input: Tensor,
    dim0: int,
    dim1: int,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Returns a transposed copy of `input` with independent storage (`torch.transpose_copy`)."""
    _require_tensor(input, "transpose_copy")
    return _maybe_out(input.transpose(_check_int(dim0, "dim0"), _check_int(dim1, "dim1")).clone(), out, "transpose_copy")


def squeeze_copy(
    input: Tensor,
    dim: int | Sequence[int] | None = None,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Returns a squeezed copy of `input` with independent storage (`torch.squeeze_copy`)."""
    _require_tensor(input, "squeeze_copy")
    if dim is None:
        cur = input.squeeze()
    elif isinstance(dim, builtins.bool):
        raise _ffi.FireError("squeeze_copy(): dim must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    elif isinstance(dim, builtins.int) or hasattr(dim, "__index__"):
        cur = input.squeeze(_check_int(dim, "dim"))
    elif isinstance(dim, Sequence) and not isinstance(dim, (str, bytes, bytearray)):
        dims = [_check_int(d, "dim") for d in dim]
        rank = input.ndim
        if rank == 0:
            if len(dims) > 1 or any(d not in (-1, 0) for d in dims):
                raise _ffi.FireError(f"squeeze_copy(): invalid dim {dim} for 0-D tensor", code="INVALID_ARGUMENT")
            cur = input
        else:
            seen: set[int] = set()
            for d in dims:
                ax = d + rank if d < 0 else d
                if ax < 0 or ax >= rank:
                    raise _ffi.FireError(f"squeeze_copy(): dim {d} out of range for rank {rank}", code="INVALID_ARGUMENT")
                if ax in seen:
                    raise _ffi.FireError(f"squeeze_copy(): duplicate dim {d}", code="INVALID_ARGUMENT")
                seen.add(ax)
            cur = input
            for ax in sorted(seen, reverse=True):
                if cur.shape[ax] == 1:
                    cur = cur.squeeze(ax)
    else:
        raise _ffi.FireError(f"squeeze_copy(): invalid dim type {type(dim).__name__}", code="INVALID_ARGUMENT")
    return _maybe_out(cur.clone(), out, "squeeze_copy")


def unsqueeze_copy(input: Tensor, dim: int, *, out: Tensor | None = None) -> Tensor:
    """Returns an unsqueezed copy of `input` with independent storage (`torch.unsqueeze_copy`)."""
    _require_tensor(input, "unsqueeze_copy")
    return _maybe_out(input.unsqueeze(_check_int(dim, "dim")).clone(), out, "unsqueeze_copy")


def slice_copy(
    input: Tensor,
    dim: int = 0,
    start: int | None = None,
    end: int | None = None,
    step: int = 1,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Returns a sliced copy of `input` with independent storage (`torch.slice_copy`)."""
    _require_tensor(input, "slice_copy")
    d = _check_int(dim, "dim")
    s = None if start is None else _check_int(start, "start")
    e = None if end is None else _check_int(end, "end")
    st = _check_int(step, "step")
    if st <= 0:
        raise _ffi.FireError(f"slice_copy(): step must be positive, got {st}", code="INVALID_ARGUMENT")
    return _maybe_out(input.slice(d, s, e, st).clone(), out, "slice_copy")


def select_copy(input: Tensor, dim: int, index: int, *, out: Tensor | None = None) -> Tensor:
    """Returns a selected-slice copy of `input` with independent storage (`torch.select_copy`)."""
    _require_tensor(input, "select_copy")
    return _maybe_out(input.select(_check_int(dim, "dim"), _check_int(index, "index")).clone(), out, "select_copy")


def unbind_copy(
    input: Tensor,
    dim: int = 0,
    *,
    out: Sequence[Tensor] | None = None,
) -> tuple[Tensor, ...]:
    """Unbinds `input` along `dim` into a tuple of independent copies (`torch.unbind_copy`)."""
    _require_tensor(input, "unbind_copy")
    views = ops_ext.unbind(input, dim=_check_int(dim, "dim"))
    return _maybe_out_seq(tuple(v.clone() for v in views), out, "unbind_copy")


def split_copy(
    input: Tensor,
    split_size: int | Sequence[int],
    dim: int = 0,
    *,
    out: Sequence[Tensor] | None = None,
) -> tuple[Tensor, ...]:
    """Splits `input` along `dim` into a tuple of independent copies (`torch.split_copy`)."""
    _require_tensor(input, "split_copy")
    d = _check_int(dim, "dim")
    if isinstance(split_size, builtins.bool):
        raise _ffi.FireError("split_copy(): split_size must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    if isinstance(split_size, Sequence) and not isinstance(split_size, (str, bytes, bytearray)):
        spec: int | list[int] = [_check_int(s, "split_size") for s in split_size]
    else:
        spec = _check_int(split_size, "split_size")
    chunks = input.split(spec, dim=d)
    return _maybe_out_seq(tuple(c.clone() for c in chunks), out, "split_copy")


def diagonal_copy(
    input: Tensor,
    offset: int = 0,
    dim1: int = 0,
    dim2: int = 1,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Returns an independent copy of the diagonal along `(dim1, dim2)` (`torch.diagonal_copy`)."""
    _require_tensor(input, "diagonal_copy")
    off, d1, d2 = _check_int(offset, "offset"), _check_int(dim1, "dim1"), _check_int(dim2, "dim2")
    if input.is_complex() and input.requires_grad and memory.is_grad_enabled():
        re = ops_ext.diagonal(fft.real(input), offset=off, dim1=d1, dim2=d2).clone()
        im = ops_ext.diagonal(fft.imag(input), offset=off, dim1=d1, dim2=d2).clone()
        return _maybe_out(fft.complex(re, im), out, "diagonal_copy")
    return _maybe_out(ops_ext.diagonal(input, offset=off, dim1=d1, dim2=d2).clone(), out, "diagonal_copy")


def as_strided_copy(
    input: Tensor,
    size: Sequence[int],
    stride: Sequence[int],
    storage_offset: int | None = None,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Returns an independent copy of an `as_strided` view (`torch.as_strided_copy`)."""
    _require_tensor(input, "as_strided_copy")
    if isinstance(size, (str, bytes, bytearray)) or not isinstance(size, Sequence):
        raise _ffi.FireError("as_strided_copy(): size must be a sequence of ints", code="INVALID_ARGUMENT")
    if isinstance(stride, (str, bytes, bytearray)) or not isinstance(stride, Sequence):
        raise _ffi.FireError("as_strided_copy(): stride must be a sequence of ints", code="INVALID_ARGUMENT")
    sz = [_ffi.check_size_t(_check_int(v, "size"), "size") for v in size]
    st = [_ffi.check_size_t(_check_int(v, "stride"), "stride") for v in stride]
    off = None if storage_offset is None else _ffi.check_size_t(_check_int(storage_offset, "storage_offset"), "storage_offset")
    return _maybe_out(ops_stats_scatter.as_strided(input, sz, st, storage_offset=off).clone(), out, "as_strided_copy")


def expand_copy(
    input: Tensor,
    *sizes: Any,
    size: Sequence[int] | None = None,
    implicit: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Returns an expanded copy of `input` with independent storage (`torch.expand_copy`)."""
    _require_tensor(input, "expand_copy")
    return ops_longtail.expand_copy(input, *sizes, size=size, implicit=implicit, out=out)


def narrow_copy(
    input: Tensor,
    dim: int,
    start: int,
    length: int,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Returns a narrowed copy of `input` with independent storage (`torch.narrow_copy`)."""
    _require_tensor(input, "narrow_copy")
    return ops_longtail.narrow_copy(input, dim, start, length, out=out)


def t_copy(input: Tensor, *, out: Tensor | None = None) -> Tensor:
    """Returns a transposed 0D/1D/2D copy of `input` with independent storage (`torch.t_copy`)."""
    _require_tensor(input, "t_copy")
    if input.ndim > 2:
        raise _ffi.FireError(f"t_copy() expects a tensor with <= 2 dimensions, but self is {input.ndim}D", code="INVALID_ARGUMENT")
    base = input.transpose(0, 1) if input.ndim == 2 else input
    return _maybe_out(base.clone(), out, "t_copy")


def alias_copy(input: Tensor, *, out: Tensor | None = None) -> Tensor:
    """Returns an identical copy of `input` with newly allocated storage (`torch.alias_copy`)."""
    _require_tensor(input, "alias_copy")
    return _maybe_out(input.clone(), out, "alias_copy")


_COPY_OP_EXPORTS: dict[str, Any] = {
    "view_copy": view_copy,
    "permute_copy": permute_copy,
    "transpose_copy": transpose_copy,
    "squeeze_copy": squeeze_copy,
    "unsqueeze_copy": unsqueeze_copy,
    "slice_copy": slice_copy,
    "select_copy": select_copy,
    "unbind_copy": unbind_copy,
    "split_copy": split_copy,
    "diagonal_copy": diagonal_copy,
    "as_strided_copy": as_strided_copy,
    "expand_copy": expand_copy,
    "narrow_copy": narrow_copy,
    "t_copy": t_copy,
    "alias_copy": alias_copy,
}


def attach_copy_ops_wave14(fire_mod: Any, Tensor: Any) -> None:
    """Binds all 15 Wave 14 `*_copy` ops onto both `fire_mod` (`__all__`) and `Tensor`."""
    all_list = getattr(fire_mod, "__all__", None)
    for name, fn in _COPY_OP_EXPORTS.items():
        setattr(fire_mod, name, fn)
        setattr(Tensor, name, fn)
        if isinstance(all_list, list) and name not in all_list:
            all_list.append(name)


__all__ = [*list(_COPY_OP_EXPORTS.keys()), "attach_copy_ops_wave14"]
