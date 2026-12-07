"""Internal shape-inference and axis/parameter validation helpers for `fire.compile` and `fire.compile_ext`."""

from __future__ import annotations

import operator
from typing import Any, Sequence

from . import _ffi


def _index_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise _ffi.FireError(f"'{name}' must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        return int(operator.index(val))
    except TypeError as exc:
        raise _ffi.FireError(f"'{name}' must be an int, got {val!r}", code="INVALID_ARGUMENT") from exc


def _triple(val: int | Sequence[int], name: str) -> tuple[int, int, int]:
    if isinstance(val, bool):
        raise _ffi.FireError(f"'{name}' must be an int or 3-element sequence, not bool", code="INVALID_ARGUMENT")
    if isinstance(val, int) or hasattr(val, "__index__"):
        v = _ffi.check_size_t(_index_int(val, name), name)
        return (v, v, v)
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return tuple(_ffi.check_size_t(_index_int(x, name), name) for x in val)  # type: ignore[return-value]
    raise _ffi.FireError(f"'{name}' must be an int or 3-element sequence", code="INVALID_ARGUMENT")


def _parse_code(val: str | int, table: dict[str, int], name: str) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        iv = int(val)
        if iv not in table.values():
            raise _ffi.FireError(f"Unsupported {name} '{val}'", code="INVALID_ARGUMENT")
        return iv
    key = str(val).strip().lower()
    if key not in table:
        raise _ffi.FireError(f"Unsupported {name} '{val}'", code="INVALID_ARGUMENT")
    return table[key]


def _resolve_axis(dim: int, ndim: int | None, op: str, *, allow_end: bool = False) -> int:
    if isinstance(dim, bool):
        raise _ffi.FireError(f"{op}: dim must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        d = int(operator.index(dim))
    except TypeError as exc:
        raise _ffi.FireError(f"{op}: dim must be an int, got {dim!r}", code="INVALID_ARGUMENT") from exc
    if d < 0:
        if ndim is None:
            raise _ffi.FireError(f"{op}: negative dim {d} requires known input rank", code="INVALID_ARGUMENT")
        d += ndim + (1 if allow_end else 0)
    limit = (ndim + 1) if (ndim is not None and allow_end) else ndim
    if d < 0 or (limit is not None and d >= limit):
        raise _ffi.FireError(f"{op}: dim {dim} out of range for rank {ndim}", code="INVALID_ARGUMENT")
    return _ffi.check_size_t(d, "dim")


def _norm_dims(dim: int | Sequence[int] | None, ndim: int | None, op: str) -> list[int]:
    if dim is None:
        return []
    if isinstance(dim, bool):
        raise _ffi.FireError(f"{op}: dim must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    if isinstance(dim, int) or hasattr(dim, "__index__"):
        return [_resolve_axis(dim, ndim, op)]
    if isinstance(dim, Sequence) and not isinstance(dim, (str, bytes, bytearray)):
        return [_resolve_axis(d, ndim, op) for d in dim]
    raise _ffi.FireError(f"{op}: dim must be an int or sequence of ints, got {type(dim).__name__}", code="INVALID_ARGUMENT")


def _bcast_shape(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    ndim, out = max((len(s) for s in shapes), default=0), []
    for axis in range(ndim):
        cur = 1
        for s in shapes:
            d = s[len(s) - ndim + axis] if axis >= ndim - len(s) else 1
            if d != 1:
                if cur != 1 and cur != d:
                    raise _ffi.FireError(f"Shapes {shapes} are not broadcastable", code="SHAPE_MISMATCH")
                cur = d
        out.append(cur)
    return tuple(out)


def _matmul_shape(sa: tuple[int, ...], sb: tuple[int, ...]) -> tuple[int, ...]:
    ra, rb = len(sa), len(sb)
    if ra == 0 or rb == 0:
        raise _ffi.FireError(f"matmul requires rank >= 1 inputs, got {sa} and {sb}", code="SHAPE_MISMATCH")
    if ra == 1 and rb == 1:
        return ()
    if ra == 1:
        return (*sb[:-2], sb[-1])
    if rb == 1:
        return sa[:-1]
    return (*_bcast_shape(sa[:-2], sb[:-2]), sa[-2], sb[-1])


def _node_shape(graph: Any, node_id: int) -> tuple[int, ...] | None:
    shapes = getattr(graph, "_shapes", None)
    return shapes.get(int(node_id)) if isinstance(shapes, dict) else None


def _set_shape(graph: Any, node_id: int, shape: tuple[int, ...] | None) -> int:
    if shape is not None and isinstance(getattr(graph, "_shapes", None), dict):
        graph._shapes[int(node_id)] = shape
    return int(node_id)


def _reduce_shape(shape: tuple[int, ...] | None, dims: list[int], keepdim: bool) -> tuple[int, ...] | None:
    if shape is None:
        return None
    axes = set(range(len(shape))) if not dims else set(dims)
    return tuple(1 if i in axes else d for i, d in enumerate(shape)) if keepdim else tuple(d for i, d in enumerate(shape) if i not in axes)


def _conv1d_shape(
    sx: tuple[int, ...] | None, sw: tuple[int, ...] | None, stride: int, padding: int, dilation: int
) -> tuple[int, ...] | None:
    if sx is None or sw is None or len(sx) != 3 or len(sw) != 3 or stride <= 0:
        return None
    l_out = (sx[2] + 2 * padding - dilation * (sw[2] - 1) - 1) // stride + 1
    return (sx[0], sw[0], l_out)


def _conv2d_shape(
    sx: tuple[int, ...] | None,
    sw: tuple[int, ...] | None,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
) -> tuple[int, ...] | None:
    if sx is None or sw is None or len(sx) != 4 or len(sw) != 4 or stride[0] <= 0 or stride[1] <= 0:
        return None
    h_out = (sx[2] + 2 * padding[0] - dilation[0] * (sw[2] - 1) - 1) // stride[0] + 1
    w_out = (sx[3] + 2 * padding[1] - dilation[1] * (sw[3] - 1) - 1) // stride[1] + 1
    return (sx[0], sw[0], h_out, w_out)


def _pool2d_shape(
    sx: tuple[int, ...] | None, kernel: tuple[int, int], stride: tuple[int, int], padding: tuple[int, int]
) -> tuple[int, ...] | None:
    if sx is None or len(sx) != 4 or stride[0] <= 0 or stride[1] <= 0:
        return None
    h_out = (sx[2] + 2 * padding[0] - kernel[0]) // stride[0] + 1
    w_out = (sx[3] + 2 * padding[1] - kernel[1]) // stride[1] + 1
    return (sx[0], sx[1], h_out, w_out)


def _pad_shape(sx: tuple[int, ...] | None, pad: Sequence[int]) -> tuple[int, ...] | None:
    if sx is None or len(pad) % 2 != 0:
        return None
    l_pad = len(pad) // 2
    rank = len(sx)
    if l_pad > rank:
        return None
    out = list(sx)
    for i in range(l_pad):
        d = rank - 1 - i
        out[d] = sx[d] + int(pad[2 * i]) + int(pad[2 * i + 1])
    return tuple(out)


def _index_select_shape(sx: tuple[int, ...] | None, dim: int, si: tuple[int, ...] | None) -> tuple[int, ...] | None:
    if sx is None or si is None or len(si) != 1:
        return None
    if len(sx) == 0:
        return (si[0],)
    ax = dim + len(sx) if dim < 0 else dim
    if ax < 0 or ax >= len(sx):
        return None
    out = list(sx)
    out[ax] = si[0]
    return tuple(out)


__all__ = [
    "_index_int", "_triple", "_parse_code", "_resolve_axis", "_norm_dims",
    "_bcast_shape", "_matmul_shape", "_node_shape", "_set_shape", "_reduce_shape",
    "_conv1d_shape", "_conv2d_shape", "_pool2d_shape", "_pad_shape", "_index_select_shape",
]
