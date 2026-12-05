"""Python indexing (`__getitem__`, `__setitem__`) and chunk/split helpers for `fire.Tensor`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from . import _ffi
from .factories import tensor

if TYPE_CHECKING:
    from .tensor import Tensor


def _is_bool_sequence(seq: Any) -> bool:
    if not isinstance(seq, (list, tuple)) or len(seq) == 0:
        return False
    if all(isinstance(v, bool) for v in seq):
        return True
    return all(isinstance(v, (list, tuple)) and _is_bool_sequence(v) for v in seq)


def _select_bool_axis(cur: Tensor, axis: int, mask: Tensor) -> Tensor:
    if mask.ndim != 1:
        raise _ffi.FireError(
            f"Boolean index along axis {axis} must be 1D, got shape {mask.shape}",
            code="SHAPE_MISMATCH",
        )
    dim_size = cur.shape[axis]
    if mask.shape[0] != dim_size:
        raise _ffi.FireError(
            f"Boolean index length {mask.shape[0]} does not match dimension {axis} size {dim_size}",
            code="SHAPE_MISMATCH",
        )
    positions = [i for i, flag in enumerate(mask.tolist()) if flag]
    idx_t = tensor(positions, dtype="i32", device=cur.device)
    return cur.index_select(axis, idx_t)


def _wrap_indices_seq(raw: Sequence[Any], dim_size: int, axis: int) -> list[int]:
    wrapped: list[int] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int):
            raise _ffi.FireError(
                f"Integer sequence index expects ints, got {type(v).__name__}",
                code="INVALID_ARGUMENT",
            )
        w = v + dim_size if v < 0 else v
        if w < 0 or w >= dim_size:
            raise _ffi.FireError(
                f"Index {v} out of bounds for dimension {axis} with size {dim_size}",
                code="OUT_OF_BOUNDS",
            )
        wrapped.append(w)
    return wrapped


def expand_index_tuple(t: Tensor, key: Any) -> list[Any]:
    """Expands an index key (including `...`) into a flat per-dimension index list."""
    items = list(key) if isinstance(key, tuple) else [key]
    ellipsis_count = sum(1 for it in items if it is Ellipsis)
    if ellipsis_count > 1:
        raise _ffi.FireError("An index can only have a single ellipsis ('...')", code="INVALID_ARGUMENT")
    consumed = sum(1 for it in items if it is not None and it is not Ellipsis)
    ndim = t.ndim
    if consumed > ndim:
        raise _ffi.FireError(f"Too many indices for tensor of dimension {ndim}", code="OUT_OF_BOUNDS")
    expanded: list[Any] = []
    for it in items:
        if it is Ellipsis:
            expanded.extend([slice(None)] * (ndim - consumed))
        else:
            expanded.append(it)
    return expanded


def _is_nested_int_seq(it: Any) -> bool:
    return (
        isinstance(it, (list, tuple))
        and not _is_bool_sequence(it)
        and any(isinstance(el, (list, tuple)) for el in it)
    )


def _broadcast_shapes(shapes: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    if not shapes:
        return ()
    max_nd = max(len(s) for s in shapes)
    out: list[int] = []
    for k in range(max_nd):
        dim = 1
        for s in shapes:
            off = k - (max_nd - len(s))
            d = s[off] if off >= 0 else 1
            if d != 1:
                if dim == 1:
                    dim = d
                elif dim != d:
                    raise _ffi.FireError(
                        f"Index shapes {[tuple(x) for x in shapes]} cannot be broadcast together",
                        code="SHAPE_MISMATCH",
                    )
        out.append(dim)
    return tuple(out)


def _broadcast_value_to(val_t: Tensor, target_shape: tuple[int, ...]) -> Tensor:
    src = val_t.shape
    if len(src) > len(target_shape):
        raise _ffi.FireError(
            f"Cannot broadcast value shape {src} to indexed shape {target_shape}",
            code="SHAPE_MISMATCH",
        )
    pad = len(target_shape) - len(src)
    for s_d, t_d in zip((1,) * pad + src, target_shape):
        if s_d != t_d and s_d != 1:
            raise _ffi.FireError(
                f"Cannot broadcast value shape {src} to indexed shape {target_shape}",
                code="SHAPE_MISMATCH",
            )
    if src == target_shape or not target_shape:
        return val_t
    return val_t.expand(*target_shape)


def _to_adv_index_tensor(it: Any, device: str, dim_size: int, axis: int) -> Tensor:
    from .tensor import Tensor

    if isinstance(it, Tensor):
        if it.dtype == "bool":
            if it.ndim != 1:
                raise _ffi.FireError("Boolean mask in multi-axis indexing must be 1D", code="SHAPE_MISMATCH")
            if it.shape[0] != dim_size:
                raise _ffi.FireError(
                    f"Boolean index length {it.shape[0]} does not match dimension {axis} size {dim_size}",
                    code="SHAPE_MISMATCH",
                )
            return it.nonzero().reshape(-1)
        if it.dtype not in ("i32", "i64"):
            raise _ffi.FireError(
                f"Tensor indexing requires i32 or i64 integer dtype, got '{it.dtype}'",
                code="DTYPE_MISMATCH",
            )
        return it
    if isinstance(it, int) and not isinstance(it, bool):
        dt = "i64" if abs(it) > 0x7FFFFFFF else "i32"
        return tensor(it, dtype=dt, device=device)
    if isinstance(it, (list, tuple)):
        if _is_bool_sequence(it):
            mask_t = tensor(it, dtype="bool", device=device)
            if mask_t.ndim != 1:
                raise _ffi.FireError("Boolean mask in multi-axis indexing must be 1D", code="SHAPE_MISMATCH")
            if mask_t.shape[0] != dim_size:
                raise _ffi.FireError(
                    f"Boolean index length {mask_t.shape[0]} does not match dimension {axis} size {dim_size}",
                    code="SHAPE_MISMATCH",
                )
            return mask_t.nonzero().reshape(-1)
        return tensor(it, dtype="i32", device=device)
    raise _ffi.FireError(f"Unsupported advanced index type: {type(it).__name__}", code="INVALID_ARGUMENT")


def _prepare_adv_view(t: Tensor, expanded: list[Any]) -> tuple[Tensor, list[int], list[Tensor]]:
    """Applies basic slices/unsqueeze views and collects `(adv_axes, idx_tensors)`."""
    cur = t
    axis = 0
    adv_axes: list[int] = []
    idx_tensors: list[Tensor] = []
    for it in expanded:
        if it is None:
            cur = cur.unsqueeze(axis)
            axis += 1
        elif isinstance(it, bool):
            raise _ffi.FireError("Scalar bool index is not supported", code="INVALID_ARGUMENT")
        elif isinstance(it, slice):
            step = 1 if it.step is None else int(it.step)
            if step <= 0:
                raise _ffi.FireError(f"Slice step must be > 0, got {step}", code="INVALID_ARGUMENT")
            if it.start is not None or it.stop is not None or step != 1:
                cur = cur.slice(axis, it.start, it.stop, step)
            axis += 1
        else:
            adv_axes.append(axis)
            idx_tensors.append(_to_adv_index_tensor(it, cur.device, cur.shape[axis], axis))
            axis += 1
    return (cur, adv_axes, idx_tensors)


def _adv_index_getitem(t: Tensor, expanded: list[Any]) -> Tensor:
    from .tensor import Tensor

    cur, adv_axes, idx_tensors = _prepare_adv_view(t, expanded)
    other_axes = [a for a in range(cur.ndim) if a not in adv_axes]
    perm = adv_axes + other_axes
    cur_perm = cur if perm == list(range(cur.ndim)) else cur.permute(*perm)
    arr, n = _ffi.handle_array([idx.handle for idx in idx_tensors])
    out = Tensor._from_handle(_ffi.get_lib().fire_tensor_adv_index(cur_perm.handle, arr, n))
    is_contig = adv_axes == list(range(adv_axes[0], adv_axes[0] + len(adv_axes)))
    if is_contig and adv_axes[0] > 0:
        bcast_ndim = out.ndim - len(other_axes)
        prefix = adv_axes[0]
        front_other = list(range(bcast_ndim, bcast_ndim + prefix))
        bcast_dims = list(range(bcast_ndim))
        tail_other = list(range(bcast_ndim + prefix, out.ndim))
        out = out.permute(*(front_other + bcast_dims + tail_other))
    return out


def _adv_index_setitem(t: Tensor, expanded: list[Any], value: Any) -> None:
    from .tensor import Tensor

    cur, adv_axes, idx_tensors = _prepare_adv_view(t, expanded)
    other_axes = [a for a in range(cur.ndim) if a not in adv_axes]
    perm = adv_axes + other_axes
    cur_view = cur if perm == list(range(cur.ndim)) else cur.permute(*perm)
    if isinstance(value, Tensor):
        val_t = value if value.dtype == t.dtype else value.to(dtype=t.dtype)
    else:
        val_t = tensor(value, dtype=t.dtype, device=t.device)
    bcast_shape = _broadcast_shapes([idx.shape for idx in idx_tensors])
    is_contig = adv_axes == list(range(adv_axes[0], adv_axes[0] + len(adv_axes)))
    prefix = adv_axes[0] if is_contig else 0
    if is_contig and prefix > 0:
        prefix_shape = tuple(cur.shape[a] for a in other_axes[:prefix])
        suffix_shape = tuple(cur.shape[a] for a in other_axes[prefix:])
        indexed_shape = prefix_shape + bcast_shape + suffix_shape
    else:
        indexed_shape = bcast_shape + tuple(cur.shape[a] for a in other_axes)
    val_t = _broadcast_value_to(val_t, indexed_shape)
    if is_contig and prefix > 0 and len(bcast_shape) > 0:
        bcast_ndim = len(bcast_shape)
        bcast_dims = list(range(prefix, prefix + bcast_ndim))
        front_other = list(range(prefix))
        tail_other = list(range(prefix + bcast_ndim, len(indexed_shape)))
        val_t = val_t.permute(*(bcast_dims + front_other + tail_other))
    arr, n = _ffi.handle_array([idx.handle for idx in idx_tensors])
    _ffi.check_status(_ffi.get_lib().fire_tensor_adv_index_put_(cur_view.handle, arr, n, val_t.handle, 0))


def _is_fancy_item(it: Any) -> bool:
    from .tensor import Tensor

    return isinstance(it, (list, tuple)) or (
        isinstance(it, Tensor) and not (it.ndim == 0 and it.dtype in ("i32", "i64"))
    )


def tensor_getitem(t: Tensor, key: Any) -> Tensor:
    """Implements `Tensor.__getitem__` with views, bool masks, 0-D int tensors, and multi-axis fancy indexing."""
    from .tensor import Tensor

    if isinstance(key, Tensor) and key.dtype == "bool":
        if key.ndim == 1 and t.ndim > 1 and key.shape[0] == t.shape[0]:
            return _select_bool_axis(t, 0, key)
        return t.masked_select(key)

    raw_items = list(key) if isinstance(key, tuple) else [key]
    if sum(1 for it in raw_items if it is Ellipsis) > 1:
        raise _ffi.FireError("An index can only have a single ellipsis ('...')", code="INVALID_ARGUMENT")
    non_ellipsis = [it for it in raw_items if it is not Ellipsis]
    if len(non_ellipsis) == 1:
        sole = non_ellipsis[0]
        if isinstance(sole, Tensor) and sole.dtype == "bool" and sole.shape == t.shape:
            return t.masked_select(sole)
        if _is_bool_sequence(sole):
            mask_t = tensor(sole, dtype="bool", device=t.device)
            if mask_t.shape == t.shape:
                return t.masked_select(mask_t)

    expanded = expand_index_tuple(t, key)
    fancy_items = [it for it in expanded if _is_fancy_item(it)]
    has_nd_fancy = any(
        (isinstance(it, Tensor) and it.dtype in ("i32", "i64") and it.ndim >= 2) or _is_nested_int_seq(it)
        for it in fancy_items
    )
    if len(fancy_items) > 1 or has_nd_fancy:
        return _adv_index_getitem(t, expanded)

    cur = t
    axis = 0
    for it in expanded:
        if it is None:
            cur = cur.unsqueeze(axis)
            axis += 1
        elif isinstance(it, bool):
            raise _ffi.FireError("Scalar bool index is not supported", code="INVALID_ARGUMENT")
        elif isinstance(it, int):
            cur = cur.select(axis, it)
        elif isinstance(it, slice):
            step = 1 if it.step is None else int(it.step)
            if step <= 0:
                raise _ffi.FireError(f"Slice step must be > 0, got {step}", code="INVALID_ARGUMENT")
            if it.start is not None or it.stop is not None or step != 1:
                cur = cur.slice(axis, it.start, it.stop, step)
            axis += 1
        elif isinstance(it, Tensor):
            if it.dtype == "bool":
                cur = _select_bool_axis(cur, axis, it)
                axis += 1
            elif it.dtype not in ("i32", "i64"):
                raise _ffi.FireError(
                    f"Tensor indexing requires i32 or i64 integer dtype, got '{it.dtype}'",
                    code="DTYPE_MISMATCH",
                )
            elif it.ndim == 0:
                cur = cur.select(axis, int(it.item()))
            elif it.ndim == 1:
                dim_size = cur.shape[axis]
                idx_t = it
                if it.numel > 0:
                    raw_vals = it.tolist()
                    has_neg = any(v < 0 for v in raw_vals)
                    wrapped = _wrap_indices_seq(raw_vals, dim_size, axis)
                    if has_neg:
                        idx_t = tensor(wrapped, dtype=it.dtype, device=it.device)
                cur = cur.index_select(axis, idx_t)
                axis += 1
            else:
                raise _ffi.FireError(
                    f"Tensor indexing requires a 0D or 1D index tensor, got shape {it.shape}",
                    code="INVALID_ARGUMENT",
                )
        elif isinstance(it, (list, tuple)):
            if _is_bool_sequence(it):
                mask_t = tensor(it, dtype="bool", device=cur.device)
                cur = _select_bool_axis(cur, axis, mask_t)
                axis += 1
            else:
                wrapped = _wrap_indices_seq(it, cur.shape[axis], axis)
                dt = "i64" if any(w > 0x7FFFFFFF for w in wrapped) else "i32"
                idx_t = tensor(wrapped, dtype=dt, device=cur.device)
                cur = cur.index_select(axis, idx_t)
                axis += 1
        else:
            raise _ffi.FireError(f"Unsupported index type: {type(it).__name__}", code="INVALID_ARGUMENT")
    return cur


def _apply_masked_assign(t: Tensor, mask: Tensor, value: Any) -> None:
    from .tensor import Tensor

    if mask.ndim == 1 and t.ndim > 1 and mask.shape[0] == t.shape[0]:
        mask = mask.reshape([mask.shape[0]] + [1] * (t.ndim - 1))
    if isinstance(value, (int, float, bool)):
        t.masked_fill_(mask, value)
        return
    if isinstance(value, Tensor) and value.numel == 1:
        t.masked_fill_(mask, value.item())
        return
    raise _ffi.FireError("Boolean mask assignment requires a scalar value", code="INVALID_ARGUMENT")


def tensor_setitem(t: Tensor, key: Any, value: Any) -> None:
    """Implements in-place `Tensor.__setitem__` for views and boolean masks with exact int/float fills."""
    from .tensor import Tensor

    if isinstance(key, Tensor) and key.dtype == "bool":
        _apply_masked_assign(t, key, value)
        return
    if isinstance(key, list) and _is_bool_sequence(key):
        mask_t = tensor(key, dtype="bool", device=t.device)
        _apply_masked_assign(t, mask_t, value)
        return

    expanded = expand_index_tuple(t, key)
    if any(_is_fancy_item(it) for it in expanded):
        _adv_index_setitem(t, expanded, value)
        return
    target = tensor_getitem(t, key)
    if isinstance(value, Tensor):
        target.copy_(value)
    elif isinstance(value, (int, float, bool)):
        target.fill_(value)
    else:
        target.copy_(tensor(value, dtype=t.dtype, device=t.device))


def tensor_chunk(t: Tensor, chunks: int, dim: int = 0) -> tuple[Tensor, ...]:
    """Splits `t` into up to `chunks` zero-copy views along `dim`."""
    c = int(chunks)
    if c <= 0:
        raise _ffi.FireError("chunk expects chunks > 0", code="INVALID_ARGUMENT")
    rank = t.ndim
    d = dim + rank if dim < 0 else dim
    if rank == 0 or d < 0 or d >= rank:
        raise _ffi.FireError(f"Dimension {dim} out of range for shape {t.shape}", code="INVALID_ARGUMENT")
    dim_size = t.shape[d]
    if dim_size == 0:
        return tuple(t.narrow(d, 0, 0) for _ in range(c))
    chunk_size = (dim_size + c - 1) // c
    out: list[Tensor] = []
    start = 0
    while start < dim_size:
        length = min(chunk_size, dim_size - start)
        out.append(t.narrow(d, start, length))
        start += length
    return tuple(out)


def tensor_split(t: Tensor, split_size: int | Sequence[int], dim: int = 0) -> tuple[Tensor, ...]:
    """Splits `t` into zero-copy views along `dim` by fixed size or explicit section sizes."""
    rank = t.ndim
    d = dim + rank if dim < 0 else dim
    if rank == 0 or d < 0 or d >= rank:
        raise _ffi.FireError(f"Dimension {dim} out of range for shape {t.shape}", code="INVALID_ARGUMENT")
    dim_size = t.shape[d]
    if isinstance(split_size, (list, tuple)):
        sizes = [int(s) for s in split_size]
        if any(s < 0 for s in sizes) or sum(sizes) != dim_size:
            raise _ffi.FireError(
                f"split sections {sizes} do not sum to dim size {dim_size}",
                code="INVALID_ARGUMENT",
            )
        out: list[Tensor] = []
        start = 0
        for sz in sizes:
            out.append(t.narrow(d, start, sz))
            start += sz
        return tuple(out)
    step = int(split_size)
    if step <= 0:
        raise _ffi.FireError("split expects split_size > 0", code="INVALID_ARGUMENT")
    if dim_size == 0:
        return (t.narrow(d, 0, 0),)
    out = []
    start = 0
    while start < dim_size:
        length = min(step, dim_size - start)
        out.append(t.narrow(d, start, length))
        start += length
    return tuple(out)
