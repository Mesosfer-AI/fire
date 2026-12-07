"""Wave 12 compiler IR ops (15 `fire_graph_*` bindings), `TracedTensor`, and `@fire.compile`."""

from __future__ import annotations

from contextlib import contextmanager
from ctypes import c_size_t
import math
import sys
from typing import Any, Callable, Iterator, Sequence

from . import _ffi
from ._compile_trace_helpers import (
    _bcast_shape, _index_int, _matmul_shape, _node_shape, _norm_dims,
    _parse_code, _reduce_shape, _resolve_axis, _set_shape, _triple,
)
from .tensor import Tensor

_INTERP_MODES: dict[str, int] = {"nearest": 0, "bilinear": 1, "bicubic": 2}
_GRID_MODES: dict[str, int] = {"bilinear": 0, "nearest": 1, "bicubic": 2}
_GRID_PADS: dict[str, int] = {"zeros": 0, "border": 1, "reflection": 2}


# --- Wave 12 GraphBuilder (`Graph`) Methods (All 15 `fire_graph_*` C-ABI Ops) ---

def _g_permute(self: Any, input: int, dims: Sequence[int]) -> int:
    sh = _node_shape(self, input)
    axes = [_resolve_axis(d, len(sh) if sh is not None else None, "Graph.permute") for d in dims]
    arr, n = _ffi.shape_array(axes)
    nid = self._record(_ffi.get_lib().fire_graph_permute(self._handle, int(input), arr, n))
    return _set_shape(self, nid, tuple(sh[a] for a in axes) if sh is not None else None)


def _g_slice(self: Any, input: int, dim: int, start: int = 0, end: int | None = None, step: int = 1) -> int:
    sh = _node_shape(self, input)
    axis, step_i = _resolve_axis(dim, len(sh) if sh is not None else None, "Graph.slice"), _ffi.check_size_t(step, "step")
    start_i = _index_int(start, "start")
    end_i = None if end is None else _index_int(end, "end")
    if sh is not None:
        ext = sh[axis]
        st = max(0, min(ext, start_i + ext if start_i < 0 else start_i))
        en = max(st, min(ext, ext if end_i is None else (end_i + ext if end_i < 0 else end_i)))
        out_len = 0 if step_i == 0 or en <= st else (en - st + step_i - 1) // step_i
        out_sh: tuple[int, ...] | None = tuple(out_len if i == axis else d for i, d in enumerate(sh))
    else:
        if end_i is None: raise _ffi.FireError("Graph.slice requires explicit 'end' when input shape is unknown", code="INVALID_ARGUMENT")
        st, en, out_sh = _ffi.check_size_t(start_i, "start"), _ffi.check_size_t(end_i, "end"), None
    nid = self._record(_ffi.get_lib().fire_graph_slice(self._handle, int(input), axis, st, en, step_i))
    return _set_shape(self, nid, out_sh)


def _g_select(self: Any, input: int, dim: int, index: int) -> int:
    sh = _node_shape(self, input)
    axis = _resolve_axis(dim, len(sh) if sh is not None else None, "Graph.select")
    idx = _ffi.check_size_t(index + sh[axis] if (index < 0 and sh is not None) else index, "index")
    nid = self._record(_ffi.get_lib().fire_graph_select(self._handle, int(input), axis, idx))
    return _set_shape(self, nid, tuple(d for i, d in enumerate(sh) if i != axis) if sh is not None else None)


def _g_unsqueeze(self: Any, input: int, dim: int) -> int:
    sh = _node_shape(self, input)
    axis = _resolve_axis(dim, len(sh) if sh is not None else None, "Graph.unsqueeze", allow_end=True)
    nid = self._record(_ffi.get_lib().fire_graph_unsqueeze(self._handle, int(input), axis))
    return _set_shape(self, nid, (*sh[:axis], 1, *sh[axis:]) if sh is not None else None)


def _g_squeeze(self: Any, input: int, dim: int | None = None) -> int:
    sh = _node_shape(self, input)
    if dim is None:
        has_d, axis, out_sh = 0, 0, (tuple(d for d in sh if d != 1) if sh is not None else None)
    else:
        axis = _resolve_axis(dim, len(sh) if sh is not None else None, "Graph.squeeze")
        has_d, out_sh = 1, (tuple(d for i, d in enumerate(sh) if not (i == axis and d == 1)) if sh is not None else None)
    nid = self._record(_ffi.get_lib().fire_graph_squeeze(self._handle, int(input), has_d, axis))
    return _set_shape(self, nid, out_sh)


def _g_cat(self: Any, inputs: Sequence[int], dim: int = 0) -> int:
    ids = [int(i) for i in inputs]
    sh0 = _node_shape(self, ids[0]) if ids else None
    axis = _resolve_axis(dim, len(sh0) if sh0 is not None else None, "Graph.cat")
    arr, count = _ffi.shape_array(ids)
    nid = self._record(_ffi.get_lib().fire_graph_cat(self._handle, arr, count, axis))
    shapes = [_node_shape(self, i) for i in ids]
    out_sh = (tuple(sum(s[axis] for s in shapes if s is not None) if k == axis else sh0[k] for k in range(len(sh0))) if (sh0 is not None and all(s is not None for s in shapes)) else None)
    return _set_shape(self, nid, out_sh)


def _g_stack(self: Any, inputs: Sequence[int], dim: int = 0) -> int:
    ids = [int(i) for i in inputs]
    sh0 = _node_shape(self, ids[0]) if ids else None
    axis = _resolve_axis(dim, len(sh0) if sh0 is not None else None, "Graph.stack", allow_end=True)
    arr, count = _ffi.shape_array(ids)
    nid = self._record(_ffi.get_lib().fire_graph_stack(self._handle, arr, count, axis))
    return _set_shape(self, nid, (*sh0[:axis], len(ids), *sh0[axis:]) if sh0 is not None else None)


def _g_log_softmax(self: Any, input: int, dim: int = -1) -> int:
    sh = _node_shape(self, input)
    axis = _resolve_axis(dim, len(sh) if sh is not None else None, "Graph.log_softmax")
    return _set_shape(self, self._record(_ffi.get_lib().fire_graph_log_softmax(self._handle, int(input), axis)), sh)


def _g_reduce(fn_name: str, op: str) -> Callable[..., int]:
    def _fn(self: Any, input: int, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> int:
        sh = _node_shape(self, input)
        axes = _norm_dims(dim, len(sh) if sh is not None else None, f"Graph.{op}")
        arr, n = _ffi.shape_array(axes)
        nid = self._record(getattr(_ffi.get_lib(), fn_name)(self._handle, int(input), arr, n, int(bool(keepdim))))
        return _set_shape(self, nid, _reduce_shape(sh, axes, bool(keepdim)))
    return _fn


def _g_conv3d(
    self: Any, input: int, weight: int, bias: int | None = None,
    stride: int | Sequence[int] = 1, padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1, groups: int = 1,
) -> int:
    st, pd, dl = _triple(stride, "stride"), _triple(padding, "padding"), _triple(dilation, "dilation")
    has_b, b_id = (0, 0) if bias is None else (1, int(bias))
    nid = self._record(_ffi.get_lib().fire_graph_conv3d(
        self._handle, int(input), int(weight), has_b, b_id,
        (c_size_t * 3)(*st), (c_size_t * 3)(*pd), (c_size_t * 3)(*dl), _ffi.check_size_t(groups, "groups"),
    ))
    sx, sw = _node_shape(self, input), _node_shape(self, weight)
    out_sh = (sx[0], sw[0], *((sx[2 + i] + 2 * pd[i] - dl[i] * (sw[2 + i] - 1) - 1) // st[i] + 1 for i in range(3))) if (sx and sw and len(sx) == 5 and len(sw) == 5) else None
    return _set_shape(self, nid, out_sh)


def _g_interpolate(self: Any, input: int, size: int | Sequence[int], out_w: int | None = None, *, mode: str | int = "nearest", align_corners: bool | None = None) -> int:
    oh, ow = (_index_int(size, "out_h"), _index_int(out_w, "out_w")) if out_w is not None else self._pair(size, "size")
    nid = self._record(_ffi.get_lib().fire_graph_interpolate(
        self._handle, int(input), _ffi.check_size_t(oh, "out_h"), _ffi.check_size_t(ow, "out_w"),
        _parse_code(mode, _INTERP_MODES, "interpolate mode"), int(bool(align_corners)),
    ))
    sx = _node_shape(self, input)
    return _set_shape(self, nid, (*sx[:-2], oh, ow) if (sx is not None and len(sx) >= 2) else None)


def _g_grid_sample(self: Any, input: int, grid: int, mode: str | int = "bilinear", padding_mode: str | int = "zeros", align_corners: bool | None = None) -> int:
    nid = self._record(_ffi.get_lib().fire_graph_grid_sample(
        self._handle, int(input), int(grid),
        _parse_code(mode, _GRID_MODES, "grid_sample mode"), _parse_code(padding_mode, _GRID_PADS, "grid_sample padding_mode"),
        int(bool(align_corners)),
    ))
    sx, sg = _node_shape(self, input), _node_shape(self, grid)
    return _set_shape(self, nid, (sx[0], sx[1], *sg[1:-1]) if (sx and sg and len(sx) >= 4 and len(sg) >= 4) else None)


def _g_addcmul(self: Any, input: int, tensor1: int, tensor2: int, value: float = 1.0) -> int:
    nid = self._record(_ffi.get_lib().fire_graph_addcmul(self._handle, int(input), int(tensor1), int(tensor2), float(value)))
    s0, s1, s2 = _node_shape(self, input), _node_shape(self, tensor1), _node_shape(self, tensor2)
    return _set_shape(self, nid, _bcast_shape(s0, s1, s2) if (s0 is not None and s1 is not None and s2 is not None) else None)


def attach_wave12_graph_methods(graph_cls: type) -> None:
    """Attaches all 15 Wave 12 `fire_graph_*` methods onto `fire.compile.Graph`."""
    methods: dict[str, Any] = {
        "permute": _g_permute, "slice": _g_slice, "select": _g_select, "unsqueeze": _g_unsqueeze,
        "squeeze": _g_squeeze, "cat": _g_cat, "stack": _g_stack, "log_softmax": _g_log_softmax,
        "logsumexp": _g_reduce("fire_graph_logsumexp", "logsumexp"),
        "amax": _g_reduce("fire_graph_amax", "amax"), "amin": _g_reduce("fire_graph_amin", "amin"),
        "conv3d": _g_conv3d, "interpolate": _g_interpolate, "grid_sample": _g_grid_sample, "addcmul": _g_addcmul,
    }
    for name, fn in methods.items():
        setattr(graph_cls, name, fn)


# --- Functional Proxy `TracedTensor`, Trace-Aware Hooks & `@fire.compile` ---

class TracedTensor:
    """Symbolic proxy tensor recording operations into a `Graph` during `@fire.compile` tracing."""
    __slots__ = ("_graph", "_node_id", "_shape", "_dtype", "_device")

    def __init__(self, graph: Any, node_id: int, shape: tuple[int, ...], dtype: str = "f32", device: str = "cpu") -> None:
        self._graph, self._node_id = graph, int(node_id)
        self._shape, self._dtype, self._device = tuple(int(d) for d in shape), dtype, device
        _set_shape(graph, self._node_id, self._shape)

    @property
    def node_id(self) -> int: return self._node_id
    @property
    def shape(self) -> tuple[int, ...]: return self._shape
    @property
    def ndim(self) -> int: return len(self._shape)
    @property
    def dtype(self) -> str: return self._dtype
    @property
    def device(self) -> str: return self._device

    def _wrap(self, nid: int, fallback: tuple[int, ...] | None = None) -> TracedTensor:
        sh = _node_shape(self._graph, nid)
        out_sh = sh if sh is not None else (fallback if fallback is not None else self._shape)
        return TracedTensor(self._graph, nid, out_sh, self._dtype, self._device)

    def _check_other(self, other: TracedTensor, op: str) -> None:
        if not isinstance(other, TracedTensor) or other._graph is not self._graph:
            raise _ffi.FireError(f"TracedTensor.{op} requires a TracedTensor from the same Graph", code="INVALID_ARGUMENT")

    def _u(self, op: str) -> TracedTensor: return self._wrap(self._graph.unary(op, self._node_id), self._shape)
    def _b(self, op: str, o: TracedTensor) -> TracedTensor:
        self._check_other(o, op)
        return self._wrap(self._graph.binary(op, self._node_id, o._node_id), _bcast_shape(self._shape, o._shape))

    def __add__(self, o: TracedTensor) -> TracedTensor: return self._b("add", o)
    def __sub__(self, o: TracedTensor) -> TracedTensor: return self._b("sub", o)
    def __mul__(self, o: TracedTensor) -> TracedTensor: return self._b("mul", o)
    def __truediv__(self, o: TracedTensor) -> TracedTensor: return self._b("div", o)
    def __neg__(self) -> TracedTensor: return self._u("neg")
    def __matmul__(self, o: TracedTensor) -> TracedTensor: return self.matmul(o)
    def add(self, o: TracedTensor) -> TracedTensor: return self._b("add", o)
    def sub(self, o: TracedTensor) -> TracedTensor: return self._b("sub", o)
    def mul(self, o: TracedTensor) -> TracedTensor: return self._b("mul", o)
    def div(self, o: TracedTensor) -> TracedTensor: return self._b("div", o)
    def relu(self) -> TracedTensor: return self._u("relu")
    def silu(self) -> TracedTensor: return self._u("silu")
    def gelu(self) -> TracedTensor: return self._u("gelu")
    def exp(self) -> TracedTensor: return self._u("exp")
    def tanh(self) -> TracedTensor: return self._u("tanh")
    def sigmoid(self) -> TracedTensor: return self._u("sigmoid")
    def neg(self) -> TracedTensor: return self._u("neg")
    def abs(self) -> TracedTensor: return self._u("abs")
    def sqrt(self) -> TracedTensor: return self._u("sqrt")
    def rsqrt(self) -> TracedTensor: return self._u("rsqrt")
    def sin(self) -> TracedTensor: return self._u("sin")
    def cos(self) -> TracedTensor: return self._u("cos")
    def square(self) -> TracedTensor: return self._u("square")
    def reciprocal(self) -> TracedTensor: return self._u("reciprocal")
    def softmax(self, dim: int = -1) -> TracedTensor: return self._wrap(self._graph.softmax(self._node_id, dim), self._shape)
    def clamp(self, min: float | None = None, max: float | None = None) -> TracedTensor: return self._wrap(self._graph.clamp(self._node_id, min, max), self._shape)
    def matmul(self, other: TracedTensor) -> TracedTensor:
        self._check_other(other, "matmul")
        nid = self._graph.matmul(self._node_id, other._node_id)
        return self._wrap(nid, _matmul_shape(self._shape, other._shape))

    # Wave 12 TracedTensor methods
    def permute(self, *dims: Any) -> TracedTensor:
        axes = dims[0] if (len(dims) == 1 and isinstance(dims[0], (list, tuple))) else dims
        return self._wrap(self._graph.permute(self._node_id, axes))
    def slice(self, dim: int, start: int = 0, end: int | None = None, step: int = 1) -> TracedTensor:
        return self._wrap(self._graph.slice(self._node_id, dim, start, end, step))
    def select(self, dim: int, index: int) -> TracedTensor: return self._wrap(self._graph.select(self._node_id, dim, index))
    def unsqueeze(self, dim: int) -> TracedTensor: return self._wrap(self._graph.unsqueeze(self._node_id, dim))
    def squeeze(self, dim: int | None = None) -> TracedTensor: return self._wrap(self._graph.squeeze(self._node_id, dim))
    def log_softmax(self, dim: int = -1) -> TracedTensor: return self._wrap(self._graph.log_softmax(self._node_id, dim), self._shape)
    def logsumexp(self, dim: int | Sequence[int] = (), keepdim: bool = False) -> TracedTensor:
        return self._wrap(self._graph.logsumexp(self._node_id, dim, keepdim))
    def amax(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> TracedTensor:
        return self._wrap(self._graph.amax(self._node_id, dim, keepdim))
    def amin(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> TracedTensor:
        return self._wrap(self._graph.amin(self._node_id, dim, keepdim))
    def addcmul(self, tensor1: TracedTensor, tensor2: TracedTensor, value: float = 1.0) -> TracedTensor:
        self._check_other(tensor1, "addcmul")
        self._check_other(tensor2, "addcmul")
        return self._wrap(self._graph.addcmul(self._node_id, tensor1._node_id, tensor2._node_id, value))

    def __getitem__(self, key: Any) -> TracedTensor:
        items, cur, dim = (key if isinstance(key, tuple) else (key,)), self, 0
        for item in items:
            if dim >= len(cur._shape):
                raise IndexError(f"too many indices for TracedTensor of dimension {len(self._shape)}")
            if isinstance(item, int) and not isinstance(item, bool):
                cur = cur.select(dim, item)
            elif isinstance(item, slice):
                st, en, step = item.indices(cur._shape[dim])
                if st != 0 or en != cur._shape[dim] or step != 1: cur = cur.slice(dim, st, en, step)
                dim += 1
            else:
                raise _ffi.FireError(f"Unsupported TracedTensor index {item!r}", code="INVALID_ARGUMENT")
        return cur


def _trace_cat(tensors: Sequence[TracedTensor], dim: int = 0) -> TracedTensor:
    ts = list(tensors)
    if not ts:
        raise _ffi.FireError("cat(): expected a non-empty sequence of TracedTensor", code="INVALID_ARGUMENT")
    if not isinstance(ts[0], TracedTensor):
        raise _ffi.FireError(f"cat(): expected TracedTensor elements, got {type(ts[0]).__name__}", code="INVALID_ARGUMENT")
    for t in ts[1:]: ts[0]._check_other(t, "cat")
    return ts[0]._wrap(ts[0]._graph.cat([t._node_id for t in ts], dim=dim))


def _trace_stack(tensors: Sequence[TracedTensor], dim: int = 0) -> TracedTensor:
    ts = list(tensors)
    if not ts:
        raise _ffi.FireError("stack(): expected a non-empty sequence of TracedTensor", code="INVALID_ARGUMENT")
    if not isinstance(ts[0], TracedTensor):
        raise _ffi.FireError(f"stack(): expected TracedTensor elements, got {type(ts[0]).__name__}", code="INVALID_ARGUMENT")
    for t in ts[1:]: ts[0]._check_other(t, "stack")
    return ts[0]._wrap(ts[0]._graph.stack([t._node_id for t in ts], dim=dim))


def _trace_conv3d(input: TracedTensor, weight: TracedTensor, bias: TracedTensor | None = None, stride: Any = 1, padding: Any = 0, dilation: Any = 1, groups: int = 1) -> TracedTensor:
    input._check_other(weight, "conv3d")
    if bias is not None: input._check_other(bias, "conv3d")
    return input._wrap(input._graph.conv3d(input._node_id, weight._node_id, None if bias is None else bias._node_id, stride=stride, padding=padding, dilation=dilation, groups=groups))


def _trace_interpolate(input: TracedTensor, size: Any = None, scale_factor: Any = None, mode: str = "nearest", align_corners: bool | None = None, **_: Any) -> TracedTensor:
    if not isinstance(input, TracedTensor):
        raise _ffi.FireError(f"interpolate(): expected TracedTensor input, got {type(input).__name__}", code="INVALID_ARGUMENT")
    if size is not None and scale_factor is not None:
        raise _ffi.FireError("interpolate(): only one of 'size' or 'scale_factor' should be defined", code="INVALID_ARGUMENT")
    if size is None:
        if scale_factor is None:
            raise _ffi.FireError("interpolate(): requires 'size' or 'scale_factor'", code="INVALID_ARGUMENT")
        if len(input._shape) < 2:
            raise _ffi.FireError(f"interpolate(): expected rank >= 2 input, got {input._shape}", code="SHAPE_MISMATCH")
        if isinstance(scale_factor, bool):
            raise _ffi.FireError("interpolate(): scale_factor must be a number or 2-element sequence, not bool", code="INVALID_ARGUMENT")
        if isinstance(scale_factor, (int, float)):
            sf = (float(scale_factor), float(scale_factor))
        elif isinstance(scale_factor, (list, tuple)) and len(scale_factor) == 2:
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in scale_factor):
                raise _ffi.FireError("interpolate(): scale_factor elements must be real numbers", code="INVALID_ARGUMENT")
            sf = (float(scale_factor[0]), float(scale_factor[1]))
        else:
            raise _ffi.FireError("interpolate(): scale_factor must be a number or 2-element sequence", code="INVALID_ARGUMENT")
        if not (math.isfinite(sf[0]) and math.isfinite(sf[1])) or sf[0] <= 0.0 or sf[1] <= 0.0:
            raise _ffi.FireError(f"interpolate(): scale_factor must be finite and positive, got {sf}", code="INVALID_ARGUMENT")
        oh_f, ow_f = input._shape[-2] * sf[0], input._shape[-1] * sf[1]
        if not (math.isfinite(oh_f) and math.isfinite(ow_f)):
            raise _ffi.FireError(f"interpolate(): scale_factor {sf} overflows output size", code="INVALID_ARGUMENT")
        size = (int(oh_f), int(ow_f))
    return input._wrap(input._graph.interpolate(input._node_id, size, mode=mode, align_corners=align_corners))


def _trace_grid_sample(input: TracedTensor, grid: TracedTensor, mode: str = "bilinear", padding_mode: str = "zeros", align_corners: bool | None = None) -> TracedTensor:
    input._check_other(grid, "grid_sample")
    return input._wrap(input._graph.grid_sample(input._node_id, grid._node_id, mode=mode, padding_mode=padding_mode, align_corners=align_corners))


def _has_traced(obj: Any) -> bool:
    return isinstance(obj, TracedTensor) or (isinstance(obj, (list, tuple)) and any(isinstance(x, TracedTensor) for x in obj))


def _make_hook(orig: Callable[..., Any], traced_fn: Callable[..., TracedTensor]) -> Callable[..., Any]:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if any(_has_traced(a) for a in args) or any(_has_traced(v) for v in kwargs.values()):
            return traced_fn(*args, **kwargs)
        return orig(*args, **kwargs)
    return _wrapped


@contextmanager
def _tracing_hooks() -> Iterator[None]:
    """Routes functional ops (`cat`, `stack`, `conv3d`, `interpolate`, `grid_sample`, ...) to `TracedTensor`."""
    hooks: dict[str, Callable[..., TracedTensor]] = {
        "cat": _trace_cat, "stack": _trace_stack, "conv3d": _trace_conv3d,
        "interpolate": _trace_interpolate, "grid_sample": _trace_grid_sample,
        "log_softmax": lambda x, dim=-1, **_: x.log_softmax(dim=dim),
        "logsumexp": lambda x, dim=(), keepdim=False: x.logsumexp(dim=dim, keepdim=keepdim),
        "amax": lambda x, dim=None, keepdim=False: x.amax(dim=dim, keepdim=keepdim),
        "amin": lambda x, dim=None, keepdim=False: x.amin(dim=dim, keepdim=keepdim),
        "addcmul": lambda x, t1, t2, value=1.0: x.addcmul(t1, t2, value=value),
    }
    mods = ("fire", "fire.ops", "fire.functional", "fire.functional_spatial", "fire.grid_metric_ops", "fire.ops_math_surface", "fire.ops_algebra_surface")
    saved: list[tuple[Any, str, Any]] = []
    try:
        for mname in mods:
            mod = sys.modules.get(mname)
            if mod is None: continue
            for fname, tfn in hooks.items():
                if hasattr(mod, fname):
                    orig = getattr(mod, fname)
                    saved.append((mod, fname, orig))
                    setattr(mod, fname, _make_hook(orig, tfn))
        yield
    finally:
        for mod, fname, orig in reversed(saved):
            setattr(mod, fname, orig)


def compile_fn(fn: Callable[..., Any] | None = None, *, device: str | None = None) -> Callable[..., Any]:
    """Traces and AOT-compiles a Python callable via `fire.compile.Graph` with shape-keyed caching."""
    from .compile import Graph

    def _decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        cache: dict[tuple[tuple[tuple[int, ...], str, str], ...], Any] = {}

        def _compiled_call(*args: Tensor) -> Tensor:
            key = tuple((t.shape, t.dtype, t.device) for t in args)
            cg = cache.get(key)
            if cg is None:
                g = Graph()
                traced_args = [TracedTensor(g, g.input(t.shape, t.dtype), t.shape, t.dtype, t.device) for t in args]
                with _tracing_hooks(): out = target(*traced_args)
                if not isinstance(out, TracedTensor) or out._graph is not g:
                    raise _ffi.FireError("@fire.compile target must return a TracedTensor belonging to the active Graph", code="INVALID_ARGUMENT")
                cg = g.compile(out.node_id, device=device if device is not None else (args[0].device if args else "cpu"))
                cache[key] = cg
            return cg(*args)

        _compiled_call.compiled_graphs = cache  # type: ignore[attr-defined]
        return _compiled_call

    return _decorator if fn is None else _decorator(fn)


__all__ = ["TracedTensor", "attach_wave12_graph_methods", "compile_fn"]
