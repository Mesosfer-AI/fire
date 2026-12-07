"""Wave 14 compiler IR ops (24 `fire_w14_graph_*` bindings) on `GraphBuilder` and `TracedTensor`."""

from __future__ import annotations

from contextlib import contextmanager
from ctypes import c_size_t
import sys
from typing import Any, Callable, Iterator, Sequence

from . import _ffi, compile_ext, types_surface
from ._compile_trace_helpers import _bcast_shape, _index_int, _node_shape, _resolve_axis, _set_shape

_FP8_DTYPES: frozenset[str] = frozenset({"f8e4m3fn", "f8e5m2"})
_FLEX_SCORE_MOD_CODES: dict[str, int] = {
    "noop": 0, "none": 0, "identity": 0, "causal": 1,
    "sliding_window": 2, "sliding-window": 2, "window": 2,
    "alibi": 3, "softcap": 4, "tanh_softcap": 4,
    "softcap_causal": 5, "causal_softcap": 5, "softcap-causal": 5,
    "document_mask": 6, "document": 6, "doc_mask": 6,
    "bias_tensor": 7, "bias": 7,
}
_WAVE14_OPS: tuple[str, ...] = (
    "grouped_mm", "scaled_grouped_mm", "rope", "linear_cross_entropy", "flex_attention",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d", "instance_norm",
    "adaptive_max_pool2d", "affine_grid", "cdist", "kron", "unfold", "cumsum", "topk",
    "scatter_add", "triu", "tril", "masked_fill", "roll", "flip", "repeat_interleave", "addcdiv",
)


def _parse_score_mod(score_mod: str | int) -> int:
    if isinstance(score_mod, bool):
        raise _ffi.FireError("flex_attention: score_mod must be a string name or int in 0..7, not bool", code="INVALID_ARGUMENT")
    if isinstance(score_mod, int) or hasattr(score_mod, "__index__"):
        code = _index_int(score_mod, "score_mod")
        if 0 <= code <= 7:
            return code
        raise _ffi.FireError(f"flex_attention: score_mod code {code} out of range (expected 0..7)", code="INVALID_ARGUMENT")
    if isinstance(score_mod, str):
        key = score_mod.strip().lower()
        if key in _FLEX_SCORE_MOD_CODES:
            return _FLEX_SCORE_MOD_CODES[key]
    raise _ffi.FireError(f"flex_attention: unsupported score_mod {score_mod!r}", code="INVALID_ARGUMENT")


def _ntuple(val: int | Sequence[int], n: int, name: str) -> tuple[int, ...]:
    if isinstance(val, bool):
        raise _ffi.FireError(f"'{name}' must be an int or {n}-element sequence, not bool", code="INVALID_ARGUMENT")
    if isinstance(val, int) or hasattr(val, "__index__"):
        v = _ffi.check_size_t(_index_int(val, name), name)
        return (v,) * n
    if isinstance(val, (list, tuple)) and len(val) == n:
        return tuple(_ffi.check_size_t(_index_int(x, name), name) for x in val)
    raise _ffi.FireError(f"'{name}' must be an int or {n}-element sequence", code="INVALID_ARGUMENT")


def _int_seq(val: int | Sequence[int], name: str) -> list[int]:
    if isinstance(val, bool):
        raise _ffi.FireError(f"'{name}' must be an int or sequence of ints, not bool", code="INVALID_ARGUMENT")
    if isinstance(val, int) or hasattr(val, "__index__"):
        return [_index_int(val, name)]
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
        return [_index_int(x, name) for x in val]
    raise _ffi.FireError(f"'{name}' must be an int or sequence of ints, got {type(val).__name__}", code="INVALID_ARGUMENT")


def _axis(dim: int, sh: tuple[int, ...] | None, op: str, *, allow_scalar: bool = True) -> int:
    if sh is not None and len(sh) == 0 and allow_scalar:
        d = _index_int(dim, "dim")
        if d in (0, -1):
            return 0
        raise _ffi.FireError(f"{op}: dim {dim} out of range for 0-D scalar", code="INVALID_ARGUMENT")
    return _resolve_axis(dim, len(sh) if sh is not None else None, op)


def _grouped_mm_shape(
    sa: tuple[int, ...] | None, sb: tuple[int, ...] | None, so: tuple[int, ...] | None
) -> tuple[int, ...] | None:
    if sa is None or sb is None:
        return None
    ra, rb = len(sa), len(sb)
    if ra == 3 and rb == 3: return (sa[0], sa[1], sb[2])
    if ra == 2 and rb == 3: return (sa[0], sb[2])
    if ra == 3 and rb == 2: return (sa[1], sb[1])
    if ra == 2 and rb == 2 and so is not None and len(so) == 1: return (so[0], sa[0], sb[1])
    return None


def _conv_transpose_shape(
    sx: tuple[int, ...] | None, sw: tuple[int, ...] | None,
    st: tuple[int, ...], pd: tuple[int, ...], opd: tuple[int, ...], dl: tuple[int, ...], groups: int,
) -> tuple[int, ...] | None:
    spatial = len(st)
    if sx is None or sw is None or len(sx) != spatial + 2 or len(sw) != spatial + 2:
        return None
    dims = [(sx[2 + i] - 1) * st[i] - 2 * pd[i] + dl[i] * (sw[2 + i] - 1) + opd[i] + 1 for i in range(spatial)]
    return None if any(d <= 0 for d in dims) else (sx[0], sw[1] * groups, *dims)


def _kron_shape(sa: tuple[int, ...] | None, sb: tuple[int, ...] | None) -> tuple[int, ...] | None:
    if sa is None or sb is None:
        return None
    ndim = max(len(sa), len(sb))
    if ndim == 0:
        return ()
    pa, pb = ndim - len(sa), ndim - len(sb)
    return tuple((sa[i - pa] if i >= pa else 1) * (sb[i - pb] if i >= pb else 1) for i in range(ndim))


def _opt_traced(self: Any, other: Any, op: str) -> int | None:
    if other is None:
        return None
    self._check_other(other, op)
    return other._node_id


def _conv_t_nd(
    graph: Any, nd: int, x: int, weight: int, bias: int | None,
    stride: int | Sequence[int], padding: int | Sequence[int],
    output_padding: int | Sequence[int], dilation: int | Sequence[int], groups: int,
) -> int:
    st, pd = _ntuple(stride, nd, "stride"), _ntuple(padding, nd, "padding")
    opd, dl = _ntuple(output_padding, nd, "output_padding"), _ntuple(dilation, nd, "dilation")
    grp = _ffi.check_size_t(_index_int(groups, "groups"), "groups")
    lib = _ffi.get_lib()
    if nd == 1:
        raw = lib.fire_w14_graph_conv_transpose1d(graph._handle, int(x), int(weight), graph._opt_id(bias), st[0], pd[0], opd[0], dl[0], grp)
    else:
        arr_t = c_size_t * nd
        raw = getattr(lib, f"fire_w14_graph_conv_transpose{nd}d")(
            graph._handle, int(x), int(weight), graph._opt_id(bias), arr_t(*st), arr_t(*pd), arr_t(*opd), arr_t(*dl), grp,
        )
    return _set_shape(graph, graph._record(raw), _conv_transpose_shape(_node_shape(graph, x), _node_shape(graph, weight), st, pd, opd, dl, grp))


class _GraphWave14:
    """All 24 Wave 14 SSA `GraphBuilder` (`Graph`) methods backed by `fire_w14_graph_*`."""

    def grouped_mm(self: Any, a: int, b: int, offs: int | None = None, bias: int | None = None) -> int:
        nid = self._record(_ffi.get_lib().fire_w14_graph_grouped_mm(self._handle, int(a), int(b), self._opt_id(offs), self._opt_id(bias)))
        return _set_shape(self, nid, _grouped_mm_shape(_node_shape(self, a), _node_shape(self, b), _node_shape(self, offs) if offs is not None else None))

    def scaled_grouped_mm(
        self: Any, a: int, b: int, scale_a: int, scale_b: int, offs: int | None = None, bias: int | None = None,
    ) -> int:
        nid = self._record(_ffi.get_lib().fire_w14_graph_scaled_grouped_mm(
            self._handle, int(a), int(b), int(scale_a), int(scale_b), self._opt_id(offs), self._opt_id(bias),
        ))
        return _set_shape(self, nid, _grouped_mm_shape(_node_shape(self, a), _node_shape(self, b), _node_shape(self, offs) if offs is not None else None))

    def rope(self: Any, x: int, cos: int, sin: int) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_w14_graph_rope(self._handle, int(x), int(cos), int(sin))), _node_shape(self, x))

    def linear_cross_entropy(
        self: Any, hidden: int, weight: int, targets: int,
        bias: int | None = None, ignore_index: int | None = None, label_smoothing: float = 0.0,
    ) -> int:
        if ignore_index is None:
            has_ign, ign = 0, -100
        else:
            ign = _index_int(ignore_index, "ignore_index")
            if not _ffi.is_exact_int(ign):
                raise _ffi.FireError(f"ignore_index {ign} out of i64 range", code="INVALID_ARGUMENT")
            has_ign = 1
        nid = self._record(_ffi.get_lib().fire_w14_graph_linear_cross_entropy(
            self._handle, int(hidden), int(weight), self._opt_id(bias), int(targets), has_ign, ign, float(label_smoothing),
        ))
        return _set_shape(self, nid, ())

    def flex_attention(
        self: Any, q: int, k: int, v: int,
        score_mod: str | int = "noop", param: float = 0.0, window: int = 0, enable_gqa: bool = False,
    ) -> int:
        code, win = _parse_score_mod(score_mod), _ffi.check_size_t(_index_int(window, "window"), "window")
        nid = self._record(_ffi.get_lib().fire_w14_graph_flex_attention(
            self._handle, int(q), int(k), int(v), code, float(param), win, int(bool(enable_gqa)),
        ))
        sq, sv = _node_shape(self, q), _node_shape(self, v)
        return _set_shape(self, nid, (*sq[:-1], sv[-1]) if (sq and sv and len(sq) >= 2 and len(sv) >= 2) else None)

    def conv_transpose1d(self: Any, x: int, weight: int, bias: int | None = None, stride: Any = 1, padding: Any = 0, output_padding: Any = 0, groups: int = 1, dilation: Any = 1) -> int:
        return _conv_t_nd(self, 1, x, weight, bias, stride, padding, output_padding, dilation, groups)
    def conv_transpose2d(self: Any, x: int, weight: int, bias: int | None = None, stride: Any = 1, padding: Any = 0, output_padding: Any = 0, groups: int = 1, dilation: Any = 1) -> int:
        return _conv_t_nd(self, 2, x, weight, bias, stride, padding, output_padding, dilation, groups)
    def conv_transpose3d(self: Any, x: int, weight: int, bias: int | None = None, stride: Any = 1, padding: Any = 0, output_padding: Any = 0, groups: int = 1, dilation: Any = 1) -> int:
        return _conv_t_nd(self, 3, x, weight, bias, stride, padding, output_padding, dilation, groups)

    def instance_norm(self: Any, x: int, weight: int | None = None, bias: int | None = None, eps: float = 1e-5) -> int:
        nid = self._record(_ffi.get_lib().fire_w14_graph_instance_norm(self._handle, int(x), self._opt_id(weight), self._opt_id(bias), float(eps)))
        return _set_shape(self, nid, _node_shape(self, x))

    def adaptive_max_pool2d(self: Any, x: int, output_size: int | Sequence[int]) -> int:
        oh, ow = _ntuple(output_size, 2, "output_size")
        nid = self._record(_ffi.get_lib().fire_w14_graph_adaptive_max_pool2d(self._handle, int(x), oh, ow))
        sx = _node_shape(self, x)
        return _set_shape(self, nid, (*sx[:-2], oh, ow) if (sx is not None and len(sx) in (3, 4)) else None)

    def affine_grid(self: Any, theta: int, size: Sequence[int], align_corners: bool = False) -> int:
        if isinstance(size, (str, bytes, bytearray)) or not isinstance(size, Sequence):
            raise _ffi.FireError("affine_grid: 'size' must be a 4D or 5D sequence of ints", code="INVALID_ARGUMENT")
        sz = [_ffi.check_size_t(_index_int(d, "size"), "size") for d in size]
        arr, n = _ffi.shape_array(sz)
        nid = self._record(_ffi.get_lib().fire_w14_graph_affine_grid(self._handle, int(theta), arr, n, int(bool(align_corners))))
        return _set_shape(self, nid, (sz[0], sz[2], sz[3], 2) if n == 4 else ((sz[0], sz[2], sz[3], sz[4], 3) if n == 5 else None))

    def cdist(self: Any, x1: int, x2: int, p: float = 2.0) -> int:
        nid = self._record(_ffi.get_lib().fire_w14_graph_cdist(self._handle, int(x1), int(x2), float(p)))
        s1, s2 = _node_shape(self, x1), _node_shape(self, x2)
        return _set_shape(self, nid, (*_bcast_shape(s1[:-2], s2[:-2]), s1[-2], s2[-2]) if (s1 and s2 and len(s1) >= 2 and len(s2) >= 2) else None)

    def kron(self: Any, a: int, b: int) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_w14_graph_kron(self._handle, int(a), int(b))), _kron_shape(_node_shape(self, a), _node_shape(self, b)))

    def unfold(self: Any, x: int, dim: int, size: int, step: int) -> int:
        sx = _node_shape(self, x)
        ax = _axis(dim, sx, "Graph.unfold", allow_scalar=True)
        sz, st = _ffi.check_size_t(_index_int(size, "size"), "size"), _ffi.check_size_t(_index_int(step, "step"), "step")
        nid = self._record(_ffi.get_lib().fire_w14_graph_unfold(self._handle, int(x), ax, sz, st))
        if sx == (): out_sh: tuple[int, ...] | None = (sz,)
        elif sx is not None and st > 0 and ax < len(sx) and sz <= sx[ax]: out_sh = (*sx[:ax], (sx[ax] - sz) // st + 1, *sx[ax + 1:], sz)
        else: out_sh = None
        return _set_shape(self, nid, out_sh)

    def cumsum(self: Any, x: int, dim: int) -> int:
        sx = _node_shape(self, x)
        return _set_shape(self, self._record(_ffi.get_lib().fire_w14_graph_cumsum(self._handle, int(x), _axis(dim, sx, "Graph.cumsum", allow_scalar=True))), sx)

    def topk(self: Any, x: int, k: int, dim: int = -1, largest: bool = True) -> int:
        sx = _node_shape(self, x)
        ax, kv = _axis(dim, sx, "Graph.topk", allow_scalar=True), _ffi.check_size_t(_index_int(k, "k"), "k")
        nid = self._record(_ffi.get_lib().fire_w14_graph_topk(self._handle, int(x), kv, ax, int(bool(largest))))
        if sx == (): out_sh: tuple[int, ...] | None = (0,) if kv == 0 else ()
        elif sx is not None and ax < len(sx): out_sh = (*sx[:ax], kv, *sx[ax + 1:])
        else: out_sh = None
        return _set_shape(self, nid, out_sh)

    def scatter_add(self: Any, x: int, dim: int, index: int, src: int) -> int:
        sx = _node_shape(self, x)
        ax = _axis(dim, sx, "Graph.scatter_add", allow_scalar=True)
        return _set_shape(self, self._record(_ffi.get_lib().fire_w14_graph_scatter_add(self._handle, int(x), ax, int(index), int(src))), sx)

    def triu(self: Any, x: int, diagonal: int = 0) -> int:
        diag = _ffi.check_ssize_t(_index_int(diagonal, "diagonal"), "diagonal")
        return _set_shape(self, self._record(_ffi.get_lib().fire_w14_graph_triu(self._handle, int(x), diag)), _node_shape(self, x))

    def tril(self: Any, x: int, diagonal: int = 0) -> int:
        diag = _ffi.check_ssize_t(_index_int(diagonal, "diagonal"), "diagonal")
        return _set_shape(self, self._record(_ffi.get_lib().fire_w14_graph_tril(self._handle, int(x), diag)), _node_shape(self, x))

    def masked_fill(self: Any, x: int, mask: int, value: float) -> int:
        nid = self._record(_ffi.get_lib().fire_w14_graph_masked_fill(self._handle, int(x), int(mask), float(value)))
        sx, sm = _node_shape(self, x), _node_shape(self, mask)
        return _set_shape(self, nid, _bcast_shape(sx, sm) if (sx is not None and sm is not None) else None)

    def roll(self: Any, x: int, shifts: int | Sequence[int], dims: int | Sequence[int] | None = None) -> int:
        sx = _node_shape(self, x)
        sh_arr, sh_len = _ffi.signed_shape_array(_int_seq(shifts, "shifts"))
        dm_raw = [] if dims is None else _int_seq(dims, "dims")
        dm_arr, dm_len = _ffi.shape_array([_axis(d, sx, "Graph.roll", allow_scalar=True) for d in dm_raw])
        return _set_shape(self, self._record(_ffi.get_lib().fire_w14_graph_roll(self._handle, int(x), sh_arr, sh_len, dm_arr, dm_len)), sx)

    def flip(self: Any, x: int, dims: int | Sequence[int]) -> int:
        sx = _node_shape(self, x)
        dm_arr, dm_len = _ffi.shape_array([_axis(d, sx, "Graph.flip", allow_scalar=False) for d in _int_seq(dims, "dims")])
        return _set_shape(self, self._record(_ffi.get_lib().fire_w14_graph_flip(self._handle, int(x), dm_arr, dm_len)), sx)

    def repeat_interleave(self: Any, x: int, repeats: int, dim: int = 0) -> int:
        sx = _node_shape(self, x)
        rep, ax = _ffi.check_size_t(_index_int(repeats, "repeats"), "repeats"), _axis(dim, sx, "Graph.repeat_interleave", allow_scalar=False)
        nid = self._record(_ffi.get_lib().fire_w14_graph_repeat_interleave(self._handle, int(x), rep, ax))
        return _set_shape(self, nid, (*sx[:ax], sx[ax] * rep, *sx[ax + 1:]) if (sx is not None and ax < len(sx)) else None)

    def addcdiv(self: Any, x: int, tensor1: int, tensor2: int, value: float = 1.0) -> int:
        nid = self._record(_ffi.get_lib().fire_w14_graph_addcdiv(self._handle, int(x), int(tensor1), int(tensor2), float(value)))
        s0, s1, s2 = _node_shape(self, x), _node_shape(self, tensor1), _node_shape(self, tensor2)
        return _set_shape(self, nid, _bcast_shape(s0, s1, s2) if (s0 is not None and s1 is not None and s2 is not None) else None)


class _TracedWave14:
    """All 24 Wave 14 `TracedTensor` methods recording into the active SSA `Graph`."""

    def grouped_mm(self: Any, b: Any, offs: Any = None, bias: Any = None) -> Any:
        self._check_other(b, "grouped_mm")
        return self._wrap(self._graph.grouped_mm(self._node_id, b._node_id, _opt_traced(self, offs, "grouped_mm"), _opt_traced(self, bias, "grouped_mm")))

    def scaled_grouped_mm(self: Any, b: Any, scale_a: Any, scale_b: Any, offs: Any = None, bias: Any = None) -> Any:
        for arg in (b, scale_a, scale_b): self._check_other(arg, "scaled_grouped_mm")
        out = self._wrap(self._graph.scaled_grouped_mm(
            self._node_id, b._node_id, scale_a._node_id, scale_b._node_id,
            _opt_traced(self, offs, "scaled_grouped_mm"), _opt_traced(self, bias, "scaled_grouped_mm"),
        ))
        if self._dtype in _FP8_DTYPES or b._dtype in _FP8_DTYPES: out._dtype = "f32"
        return out

    def rope(self: Any, cos: Any, sin: Any) -> Any:
        self._check_other(cos, "rope"); self._check_other(sin, "rope")
        return self._wrap(self._graph.rope(self._node_id, cos._node_id, sin._node_id), self._shape)

    def linear_cross_entropy(self: Any, weight: Any, targets: Any, bias: Any = None, ignore_index: int | None = None, label_smoothing: float = 0.0) -> Any:
        self._check_other(weight, "linear_cross_entropy"); self._check_other(targets, "linear_cross_entropy")
        return self._wrap(self._graph.linear_cross_entropy(
            self._node_id, weight._node_id, targets._node_id, _opt_traced(self, bias, "linear_cross_entropy"), ignore_index, label_smoothing,
        ), ())

    def flex_attention(self: Any, k: Any, v: Any, score_mod: str | int = "noop", param: float = 0.0, window: int = 0, enable_gqa: bool = False) -> Any:
        self._check_other(k, "flex_attention"); self._check_other(v, "flex_attention")
        return self._wrap(self._graph.flex_attention(self._node_id, k._node_id, v._node_id, score_mod, param, window, enable_gqa))

    def conv_transpose1d(self: Any, weight: Any, bias: Any = None, stride: Any = 1, padding: Any = 0, output_padding: Any = 0, groups: int = 1, dilation: Any = 1) -> Any:
        self._check_other(weight, "conv_transpose1d")
        return self._wrap(self._graph.conv_transpose1d(self._node_id, weight._node_id, _opt_traced(self, bias, "conv_transpose1d"), stride, padding, output_padding, groups, dilation))
    def conv_transpose2d(self: Any, weight: Any, bias: Any = None, stride: Any = 1, padding: Any = 0, output_padding: Any = 0, groups: int = 1, dilation: Any = 1) -> Any:
        self._check_other(weight, "conv_transpose2d")
        return self._wrap(self._graph.conv_transpose2d(self._node_id, weight._node_id, _opt_traced(self, bias, "conv_transpose2d"), stride, padding, output_padding, groups, dilation))
    def conv_transpose3d(self: Any, weight: Any, bias: Any = None, stride: Any = 1, padding: Any = 0, output_padding: Any = 0, groups: int = 1, dilation: Any = 1) -> Any:
        self._check_other(weight, "conv_transpose3d")
        return self._wrap(self._graph.conv_transpose3d(self._node_id, weight._node_id, _opt_traced(self, bias, "conv_transpose3d"), stride, padding, output_padding, groups, dilation))

    def instance_norm(self: Any, weight: Any = None, bias: Any = None, eps: float = 1e-5) -> Any:
        return self._wrap(self._graph.instance_norm(self._node_id, _opt_traced(self, weight, "instance_norm"), _opt_traced(self, bias, "instance_norm"), eps), self._shape)

    def adaptive_max_pool2d(self: Any, output_size: int | Sequence[int]) -> Any: return self._wrap(self._graph.adaptive_max_pool2d(self._node_id, output_size))
    def affine_grid(self: Any, size: Sequence[int], align_corners: bool = False) -> Any: return self._wrap(self._graph.affine_grid(self._node_id, size, align_corners))
    def cdist(self: Any, x2: Any, p: float = 2.0) -> Any: self._check_other(x2, "cdist"); return self._wrap(self._graph.cdist(self._node_id, x2._node_id, p))
    def kron(self: Any, b: Any) -> Any: self._check_other(b, "kron"); return self._wrap(self._graph.kron(self._node_id, b._node_id))
    def unfold(self: Any, dim: int, size: int, step: int) -> Any: return self._wrap(self._graph.unfold(self._node_id, dim, size, step))
    def cumsum(self: Any, dim: int) -> Any: return self._wrap(self._graph.cumsum(self._node_id, dim), self._shape)
    def topk(self: Any, k: int, dim: int = -1, largest: bool = True) -> Any: return self._wrap(self._graph.topk(self._node_id, k, dim, largest))
    def triu(self: Any, diagonal: int = 0) -> Any: return self._wrap(self._graph.triu(self._node_id, diagonal), self._shape)
    def tril(self: Any, diagonal: int = 0) -> Any: return self._wrap(self._graph.tril(self._node_id, diagonal), self._shape)
    def masked_fill(self: Any, mask: Any, value: float) -> Any: self._check_other(mask, "masked_fill"); return self._wrap(self._graph.masked_fill(self._node_id, mask._node_id, value))
    def roll(self: Any, shifts: int | Sequence[int], dims: int | Sequence[int] | None = None) -> Any: return self._wrap(self._graph.roll(self._node_id, shifts, dims), self._shape)
    def flip(self: Any, dims: int | Sequence[int]) -> Any: return self._wrap(self._graph.flip(self._node_id, dims), self._shape)
    def repeat_interleave(self: Any, repeats: int, dim: int = 0) -> Any: return self._wrap(self._graph.repeat_interleave(self._node_id, repeats, dim))

    def scatter_add(self: Any, dim: int, index: Any, src: Any) -> Any:
        self._check_other(index, "scatter_add"); self._check_other(src, "scatter_add")
        return self._wrap(self._graph.scatter_add(self._node_id, dim, index._node_id, src._node_id), self._shape)

    def addcdiv(self: Any, tensor1: Any, tensor2: Any, value: float = 1.0) -> Any:
        self._check_other(tensor1, "addcdiv"); self._check_other(tensor2, "addcdiv")
        return self._wrap(self._graph.addcdiv(self._node_id, tensor1._node_id, tensor2._node_id, value))


def _trace_linear_ce(input: Any, weight: Any, target: Any, bias: Any = None, ignore_index: int | None = -100, reduction: str = "mean", label_smoothing: float = 0.0, chunk_size: int = 1024, *, linear_bias: Any = None) -> Any:
    _ = chunk_size
    if bias is not None and linear_bias is not None: raise _ffi.FireError("linear_cross_entropy: specify at most one of 'bias' or 'linear_bias'", code="INVALID_ARGUMENT")
    if str(reduction).strip().lower() != "mean": raise _ffi.FireError(f"linear_cross_entropy tracing only supports reduction='mean', got {reduction!r}", code="INVALID_ARGUMENT")
    return input.linear_cross_entropy(weight, target, bias=(bias if bias is not None else linear_bias), ignore_index=ignore_index, label_smoothing=label_smoothing)

def _trace_flex_attention(query: Any, key: Any, value: Any, score_mod: Any = None, block_mask: Any = None, scale: float | None = None, enable_gqa: bool = False, return_lse: bool = False, kernel_options: Any = None, *, score_mod_kind: Any = None, softcap: float | None = None, window_size: int | None = None, doc_ids: Any = None, alibi_slopes: Any = None, bias: Any = None, param: float | None = None, window: int | None = None) -> Any:
    _ = kernel_options
    if any(x is not None for x in (block_mask, scale, doc_ids, alibi_slopes, bias)) or return_lse or callable(score_mod):
        raise _ffi.FireError("flex_attention tracing unsupported option (block_mask/scale/return_lse/doc_ids/alibi_slopes/bias/callable)", code="INVALID_ARGUMENT")
    eff_param, eff_win = (param if param is not None else softcap), (window if window is not None else window_size)
    sm = score_mod_kind if score_mod_kind is not None else (score_mod if score_mod is not None else ("softcap" if eff_param is not None else ("sliding_window" if eff_win is not None else "noop")))
    return query.flex_attention(key, value, score_mod=sm, param=(0.0 if eff_param is None else eff_param), window=(0 if eff_win is None else eff_win), enable_gqa=enable_gqa)

def _trace_adaptive_max_pool2d(x: Any, output_size: Any, return_indices: bool = False) -> Any:
    if return_indices: raise _ffi.FireError("adaptive_max_pool2d tracing does not support return_indices=True", code="INVALID_ARGUMENT")
    return x.adaptive_max_pool2d(output_size)

def _trace_topk(x: Any, k: int, dim: int = -1, largest: bool = True, sorted: bool = True) -> Any:
    if not sorted: raise _ffi.FireError("topk tracing only supports sorted=True", code="INVALID_ARGUMENT")
    return x.topk(k, dim=dim, largest=largest)

def _reject_dtype_override(op: str, expected_dt: Any, dt: Any) -> None:
    if dt is not None and types_surface.normalize_dtype(dt) != types_surface.normalize_dtype(expected_dt):
        raise _ffi.FireError(f"{op} tracing does not support dtype override {dt!r}", code="INVALID_ARGUMENT")

def _trace_instance_norm(x: Any, running_mean: Any = None, running_var: Any = None, weight: Any = None, bias: Any = None, use_input_stats: bool = True, momentum: float = 0.1, eps: float = 1e-5) -> Any:
    if not use_input_stats or running_mean is not None or running_var is not None:
        raise _ffi.FireError("instance_norm tracing only supports use_input_stats=True without running stats", code="INVALID_ARGUMENT")
    return x.instance_norm(weight=weight, bias=bias, eps=eps)

def _install_wave14_tracing_hooks() -> None:
    if getattr(compile_ext._tracing_hooks, "_w14_wrapped", False): return
    base_hooks = compile_ext._tracing_hooks
    w14_hooks: dict[str, Callable[..., Any]] = {
        "grouped_mm": lambda a, b, offs=None, bias=None, out_dtype=None: (_reject_dtype_override("grouped_mm", a.dtype, out_dtype), a.grouped_mm(b, offs=offs, bias=bias))[1],
        "scaled_grouped_mm": lambda a, b, sa, sb, offs=None, bias=None, out_dtype=None: (_reject_dtype_override("scaled_grouped_mm", ("f32" if (a.dtype in _FP8_DTYPES or b.dtype in _FP8_DTYPES) else a.dtype), out_dtype), a.scaled_grouped_mm(b, sa, sb, offs=offs, bias=bias))[1],
        "rope": lambda x, cos, sin: x.rope(cos, sin), "linear_cross_entropy": _trace_linear_ce, "fused_linear_cross_entropy": _trace_linear_ce, "flex_attention": _trace_flex_attention,
        "conv_transpose1d": lambda x, w, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1: x.conv_transpose1d(w, bias=bias, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation),
        "conv_transpose2d": lambda x, w, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1: x.conv_transpose2d(w, bias=bias, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation),
        "conv_transpose3d": lambda x, w, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1: x.conv_transpose3d(w, bias=bias, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation),
        "instance_norm": _trace_instance_norm, "adaptive_max_pool2d": _trace_adaptive_max_pool2d,
        "affine_grid": lambda theta, size, align_corners=False: theta.affine_grid(size, align_corners=align_corners),
        "cdist": lambda x1, x2, p=2.0, **_: x1.cdist(x2, p=p), "kron": lambda a, b: a.kron(b),
        "cumsum": lambda x, dim, *, dtype=None: (_reject_dtype_override("cumsum", x.dtype, dtype), x.cumsum(dim))[1], "topk": _trace_topk,
        "scatter_add": lambda x, dim, index, src: x.scatter_add(dim, index, src), "triu": lambda x, diagonal=0: x.triu(diagonal), "tril": lambda x, diagonal=0: x.tril(diagonal),
        "masked_fill": lambda x, mask, value: x.masked_fill(mask, value), "roll": lambda x, shifts, dims=None: x.roll(shifts, dims), "flip": lambda x, dims: x.flip(dims),
        "repeat_interleave": lambda x, repeats, dim=0: x.repeat_interleave(repeats, dim), "addcdiv": lambda x, t1, t2, value=1.0: x.addcdiv(t1, t2, value=value),
    }
    mods = ("fire", "fire.ops", "fire.ops_comp", "fire.ops_algebra_surface", "fire.functional", "fire.nn.functional", "fire.functional_longtail", "fire.functional_spatial", "fire.grid_metric_ops", "fire.linalg", "fire.nn_attention", "fire.nn.attention.flex_attention")
    @contextmanager
    def _w14_tracing_hooks() -> Iterator[None]:
        saved: list[tuple[Any, str, Any]] = []
        with base_hooks():
            try:
                for mname in mods:
                    mod = sys.modules.get(mname)
                    if mod is None: continue
                    for fname, tfn in w14_hooks.items():
                        if hasattr(mod, fname):
                            orig = getattr(mod, fname); saved.append((mod, fname, orig))
                            setattr(mod, fname, compile_ext._make_hook(orig, tfn))
                yield
            finally:
                for mod, fname, orig in reversed(saved): setattr(mod, fname, orig)
    _w14_tracing_hooks._w14_wrapped = True  # type: ignore[attr-defined]
    compile_ext._tracing_hooks = _w14_tracing_hooks  # type: ignore[assignment]

def attach_compile_wave14(fire_mod: Any) -> None:
    """Attaches all 24 Wave 14 IR ops onto `GraphBuilder` (`Graph`), `TracedTensor`, and `@fire.compile`."""
    from . import compile as compile_mod
    graph_cls, traced_cls = getattr(fire_mod, "GraphBuilder", compile_mod.GraphBuilder), getattr(fire_mod, "TracedTensor", compile_mod.TracedTensor)
    targets = (graph_cls,) if graph_cls is compile_mod.Graph else (graph_cls, compile_mod.Graph)
    for name in _WAVE14_OPS:
        g_fn, t_fn = getattr(_GraphWave14, name), getattr(_TracedWave14, name)
        for cls in targets: setattr(cls, name, g_fn)
        setattr(traced_cls, name, t_fn)
    _install_wave14_tracing_hooks()

__all__ = ["attach_compile_wave14"]
