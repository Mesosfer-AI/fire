"""Static SSA graph builder, ahead-of-time fused compiler, and joint training graph (`fire-compile`)."""

from __future__ import annotations

from ctypes import c_uint64
import sys
from types import ModuleType
from typing import Any, Callable, Sequence

from . import _ffi
from ._compile_trace_helpers import (
    _bcast_shape, _conv1d_shape, _conv2d_shape, _index_int, _index_select_shape,
    _matmul_shape, _node_shape, _pad_shape, _pool2d_shape, _set_shape,
)
from .tensor import Tensor


class CompiledGraph:
    """Executable fused forward computation graph produced by `Graph.compile(...)`."""

    __slots__ = ("_handle", "_report")

    def __init__(self, handle: int) -> None:
        self._handle = _ffi.check_handle(handle)
        self._report: dict[str, Any] = _ffi.take_json_string(
            _ffi.get_lib().fire_compiled_report_json(self._handle)
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_compiled_free(h)
            except Exception:
                pass

    @property
    def report(self) -> dict[str, Any]:
        """Returns compile timing, OpenCL kernel cache hit status, fused groups, and memory plan."""
        return dict(self._report)

    def __call__(self, *inputs: Tensor) -> Tensor:
        arr, count = _ffi.handle_array([t.handle for t in inputs])
        return Tensor._from_handle(_ffi.get_lib().fire_compiled_run(self._handle, arr, count))


class CompiledTrainingGraph:
    """Joint AOT forward + backward training graph returning `(loss, [grad_0, ...])`."""

    __slots__ = ("_handle", "_num_grads", "_report")

    def __init__(self, handle: int, num_grads: int) -> None:
        self._handle = _ffi.check_handle(handle)
        self._num_grads = int(num_grads)
        self._report: dict[str, Any] = _ffi.take_json_string(
            _ffi.get_lib().fire_joint_graph_report_json(self._handle)
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_joint_graph_free(h)
            except Exception:
                pass

    @property
    def report(self) -> dict[str, Any]:
        """Returns joint AOT graph compilation & static memory plan metrics."""
        return dict(self._report)

    def run_step(self, *inputs: Tensor) -> tuple[Tensor, list[Tensor | None]]:
        """Executes one fused forward+backward step, returning `(loss, parameter_grads)`."""
        in_arr, in_count = _ffi.handle_array([t.handle for t in inputs])
        grad_buf = (c_uint64 * self._num_grads)() if self._num_grads > 0 else None
        loss_h = int(
            _ffi.get_lib().fire_joint_graph_run_step(self._handle, in_arr, in_count, grad_buf, self._num_grads)
        )
        raw_grads = [int(grad_buf[i]) for i in range(self._num_grads)] if grad_buf is not None else []
        wrapped = _ffi.wrap_handles_safe([loss_h, *(h for h in raw_grads if h != 0)], Tensor._from_handle)
        it = iter(wrapped[1:])
        grads: list[Tensor | None] = [next(it) if h != 0 else None for h in raw_grads]
        return (wrapped[0], grads)

    def __call__(self, *inputs: Tensor) -> tuple[Tensor, list[Tensor | None]]:
        return self.run_step(*inputs)


class Graph:
    """Declarative SSA graph builder targeting `fire-compile` fusion, AOT autograd, and memory planning."""

    __slots__ = ("_handle", "_last_node", "_shapes")

    def __init__(self) -> None:
        self._handle = _ffi.check_handle(_ffi.get_lib().fire_graph_new())
        self._last_node: int | None = None
        self._shapes: dict[int, tuple[int, ...]] = {}

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_graph_free(h)
            except Exception:
                pass

    def _record(self, node_id: int) -> int:
        val = _ffi.check_nonneg(node_id)
        self._last_node = val
        return val

    def input(self, shape: Sequence[int], dtype: str = "f32") -> int:
        arr, rank = _ffi.shape_array(shape)
        nid = self._record(_ffi.get_lib().fire_graph_input(self._handle, arr, rank, _ffi.parse_dtype(dtype)))
        self._shapes[nid] = tuple(int(d) for d in shape)
        return nid

    def unary(self, op: str, x: int) -> int:
        key = op.strip().lower()
        if key not in _ffi.UNARY_OP_CODES:
            raise _ffi.FireError(f"Unknown unary graph op '{op}'", code="INVALID_ARGUMENT")
        nid = self._record(_ffi.get_lib().fire_graph_unary(self._handle, _ffi.UNARY_OP_CODES[key], int(x)))
        return _set_shape(self, nid, _node_shape(self, x))

    def binary(self, op: str, a: int, b: int) -> int:
        key = op.strip().lower()
        if key not in _ffi.BINARY_OP_CODES:
            raise _ffi.FireError(f"Unknown binary graph op '{op}'", code="INVALID_ARGUMENT")
        nid = self._record(_ffi.get_lib().fire_graph_binary(self._handle, _ffi.BINARY_OP_CODES[key], int(a), int(b)))
        sa, sb = _node_shape(self, a), _node_shape(self, b)
        return _set_shape(self, nid, _bcast_shape(sa, sb) if (sa is not None and sb is not None) else None)

    def add(self, a: int, b: int) -> int: return self.binary("add", a, b)
    def sub(self, a: int, b: int) -> int: return self.binary("sub", a, b)
    def mul(self, a: int, b: int) -> int: return self.binary("mul", a, b)
    def div(self, a: int, b: int) -> int: return self.binary("div", a, b)
    def silu(self, x: int) -> int: return self.unary("silu", x)
    def gelu(self, x: int) -> int: return self.unary("gelu", x)
    def relu(self, x: int) -> int: return self.unary("relu", x)
    def exp(self, x: int) -> int: return self.unary("exp", x)
    def tanh(self, x: int) -> int: return self.unary("tanh", x)
    def sigmoid(self, x: int) -> int: return self.unary("sigmoid", x)
    def neg(self, x: int) -> int: return self.unary("neg", x)
    def abs(self, x: int) -> int: return self.unary("abs", x)
    def sqrt(self, x: int) -> int: return self.unary("sqrt", x)
    def rsqrt(self, x: int) -> int: return self.unary("rsqrt", x)
    def sin(self, x: int) -> int: return self.unary("sin", x)
    def cos(self, x: int) -> int: return self.unary("cos", x)
    def square(self, x: int) -> int: return self.unary("square", x)
    def reciprocal(self, x: int) -> int: return self.unary("reciprocal", x)

    def matmul(self, a: int, b: int) -> int:
        nid = self._record(_ffi.get_lib().fire_graph_matmul(self._handle, int(a), int(b)))
        sa, sb = _node_shape(self, a), _node_shape(self, b)
        return _set_shape(self, nid, _matmul_shape(sa, sb) if (sa is not None and sb is not None) else None)

    def rms_norm(self, x: int, weight: int, eps: float = 1e-5) -> int:
        nid = self._record(_ffi.get_lib().fire_graph_rms_norm(self._handle, int(x), int(weight), float(eps)))
        return _set_shape(self, nid, _node_shape(self, x))

    def layer_norm(self, x: int, weight: int, bias: int, eps: float = 1e-5) -> int:
        nid = self._record(_ffi.get_lib().fire_graph_add_layer_norm(self._handle, int(x), int(weight), int(bias), float(eps)))
        return _set_shape(self, nid, _node_shape(self, x))

    def softmax(self, x: int, dim: int = -1) -> int:
        nid = self._record(_ffi.get_lib().fire_graph_softmax(self._handle, int(x), int(dim)))
        return _set_shape(self, nid, _node_shape(self, x))

    def cross_entropy(self, logits: int, targets: int) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_graph_add_cross_entropy(self._handle, int(logits), int(targets))), ())

    @staticmethod
    def _pair(val: int | Sequence[int], name: str) -> tuple[int, int]:
        if isinstance(val, int) and not isinstance(val, bool):
            return (int(val), int(val))
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return (_index_int(val[0], name), _index_int(val[1], name))
        raise _ffi.FireError(f"'{name}' must be an int or 2-element sequence", code="INVALID_ARGUMENT")

    @staticmethod
    def _opt_id(node: int | None) -> int:
        return -1 if node is None else int(node)

    def conv1d(
        self,
        input: int,
        weight: int,
        bias: int | None = None,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
    ) -> int:
        st, pd, dl = int(stride), int(padding), int(dilation)
        nid = self._record(
            _ffi.get_lib().fire_graph_conv1d(
                self._handle, int(input), int(weight), self._opt_id(bias), st, pd, dl, int(groups),
            )
        )
        return _set_shape(self, nid, _conv1d_shape(_node_shape(self, input), _node_shape(self, weight), st, pd, dl))

    def conv2d(
        self,
        input: int,
        weight: int,
        bias: int | None = None,
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
    ) -> int:
        sh, sw = self._pair(stride, "stride")
        ph, pw = self._pair(padding, "padding")
        dh, dw = self._pair(dilation, "dilation")
        nid = self._record(
            _ffi.get_lib().fire_graph_conv2d(
                self._handle, int(input), int(weight), self._opt_id(bias),
                sh, sw, ph, pw, dh, dw, int(groups),
            )
        )
        return _set_shape(self, nid, _conv2d_shape(_node_shape(self, input), _node_shape(self, weight), (sh, sw), (ph, pw), (dh, dw)))

    def max_pool2d(
        self,
        input: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] | None = None,
        padding: int | Sequence[int] = 0,
    ) -> int:
        kh, kw = self._pair(kernel_size, "kernel_size")
        sh, sw = (kh, kw) if stride is None else self._pair(stride, "stride")
        ph, pw = self._pair(padding, "padding")
        nid = self._record(_ffi.get_lib().fire_graph_max_pool2d(self._handle, int(input), kh, kw, sh, sw, ph, pw))
        return _set_shape(self, nid, _pool2d_shape(_node_shape(self, input), (kh, kw), (sh, sw), (ph, pw)))

    def avg_pool2d(
        self,
        input: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] | None = None,
        padding: int | Sequence[int] = 0,
    ) -> int:
        kh, kw = self._pair(kernel_size, "kernel_size")
        sh, sw = (kh, kw) if stride is None else self._pair(stride, "stride")
        ph, pw = self._pair(padding, "padding")
        nid = self._record(_ffi.get_lib().fire_graph_avg_pool2d(self._handle, int(input), kh, kw, sh, sw, ph, pw))
        return _set_shape(self, nid, _pool2d_shape(_node_shape(self, input), (kh, kw), (sh, sw), (ph, pw)))

    def adaptive_avg_pool2d(self, input: int, output_size: int | Sequence[int]) -> int:
        oh, ow = self._pair(output_size, "output_size")
        nid = self._record(_ffi.get_lib().fire_graph_adaptive_avg_pool2d(self._handle, int(input), oh, ow))
        sx = _node_shape(self, input)
        return _set_shape(self, nid, (*sx[:-2], oh, ow) if (sx is not None and len(sx) in (3, 4)) else None)

    def batch_norm2d(
        self,
        input: int,
        weight: int | None = None,
        bias: int | None = None,
        running_mean: int | None = None,
        running_var: int | None = None,
        training: bool = False,
        momentum: float = 0.1,
        eps: float = 1e-5,
    ) -> int:
        nid = self._record(
            _ffi.get_lib().fire_graph_batch_norm2d(
                self._handle, int(input), self._opt_id(weight), self._opt_id(bias),
                self._opt_id(running_mean), self._opt_id(running_var),
                int(bool(training)), float(momentum), float(eps),
            )
        )
        return _set_shape(self, nid, _node_shape(self, input))

    def group_norm(
        self,
        input: int,
        num_groups: int,
        weight: int | None = None,
        bias: int | None = None,
        eps: float = 1e-5,
    ) -> int:
        nid = self._record(
            _ffi.get_lib().fire_graph_group_norm(
                self._handle, int(input), self._opt_id(weight), self._opt_id(bias), int(num_groups), float(eps)
            )
        )
        return _set_shape(self, nid, _node_shape(self, input))

    def pad(self, input: int, pad: Sequence[int], mode: str = "constant", value: float = 0.0) -> int:
        from . import _ffi_med

        key = mode.strip().lower()
        if key not in _ffi_med.PAD_MODE_CODES:
            raise _ffi.FireError(f"Unknown graph pad mode '{mode}'", code="INVALID_ARGUMENT")
        pad_list = list(pad)
        arr, n = _ffi.signed_shape_array(pad_list)
        nid = self._record(
            _ffi.get_lib().fire_graph_pad(self._handle, int(input), arr, n, _ffi_med.PAD_MODE_CODES[key], float(value))
        )
        return _set_shape(self, nid, _pad_shape(_node_shape(self, input), pad_list))

    def clamp(self, input: int, min: float | None = None, max: float | None = None) -> int:
        has_lo, lo = (0, 0.0) if min is None else (1, float(min))
        has_hi, hi = (0, 0.0) if max is None else (1, float(max))
        nid = self._record(_ffi.get_lib().fire_graph_clamp(self._handle, int(input), has_lo, lo, has_hi, hi))
        return _set_shape(self, nid, _node_shape(self, input))

    def where(self, condition: int, x: int, y: int) -> int:
        nid = self._record(_ffi.get_lib().fire_graph_where(self._handle, int(condition), int(x), int(y)))
        sc, sx, sy = _node_shape(self, condition), _node_shape(self, x), _node_shape(self, y)
        return _set_shape(self, nid, _bcast_shape(sc, sx, sy) if (sc is not None and sx is not None and sy is not None) else None)

    def gather(self, input: int, dim: int, index: int) -> int:
        nid = self._record(_ffi.get_lib().fire_graph_gather(self._handle, int(input), int(dim), int(index)))
        return _set_shape(self, nid, _node_shape(self, index))

    def index_select(self, input: int, dim: int, index: int) -> int:
        nid = self._record(_ffi.get_lib().fire_graph_index_select(self._handle, int(input), int(dim), int(index)))
        return _set_shape(self, nid, _index_select_shape(_node_shape(self, input), int(dim), _node_shape(self, index)))

    def leaky_relu(self, x: int, negative_slope: float = 0.01) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_graph_ext_activation(self._handle, 0, int(x), float(negative_slope), 0.0)), _node_shape(self, x))

    def elu(self, x: int, alpha: float = 1.0) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_graph_ext_activation(self._handle, 1, int(x), float(alpha), 0.0)), _node_shape(self, x))

    def selu(self, x: int) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_graph_ext_activation(self._handle, 2, int(x), 0.0, 0.0)), _node_shape(self, x))

    def mish(self, x: int) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_graph_ext_activation(self._handle, 3, int(x), 0.0, 0.0)), _node_shape(self, x))

    def hardswish(self, x: int) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_graph_ext_activation(self._handle, 4, int(x), 0.0, 0.0)), _node_shape(self, x))

    def hardsigmoid(self, x: int) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_graph_ext_activation(self._handle, 5, int(x), 0.0, 0.0)), _node_shape(self, x))

    def softplus(self, x: int, beta: float = 1.0, threshold: float = 20.0) -> int:
        nid = self._record(_ffi.get_lib().fire_graph_ext_activation(self._handle, 6, int(x), float(beta), float(threshold)))
        return _set_shape(self, nid, _node_shape(self, x))

    def mse_loss(self, input: int, target: int) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_graph_mse_loss(self._handle, int(input), int(target))), ())

    def bce_with_logits_loss(self, input: int, target: int) -> int:
        return _set_shape(self, self._record(_ffi.get_lib().fire_graph_bce_with_logits_loss(self._handle, int(input), int(target))), ())

    def kl_div_loss(self, input: int, target: int, *, batchmean: bool = True, log_target: bool = False) -> int:
        nid = self._record(
            _ffi.get_lib().fire_graph_kl_div_loss(
                self._handle, int(input), int(target), int(bool(batchmean)), int(bool(log_target))
            )
        )
        return _set_shape(self, nid, ())

    def compile(self, output: int | str | None = None, *, device: str = "cpu") -> CompiledGraph:
        """Consumes this graph builder and compiles a forward `CompiledGraph` for `device`."""
        if self._handle == 0:
            raise _ffi.FireError("Graph has already been compiled or freed", code="INVALID_ARGUMENT")
        if isinstance(output, str):
            device = output
            out_id = self._last_node
        elif output is None:
            out_id = self._last_node
        else:
            out_id = int(output)
        if out_id is None:
            raise _ffi.FireError("Cannot compile an empty graph", code="INVALID_ARGUMENT")
        dev_code = _ffi.parse_device(device)
        h = self._handle
        self._handle = 0
        compiled_handle = _ffi.get_lib().fire_graph_compile(h, int(out_id), dev_code)
        return CompiledGraph(compiled_handle)

    def compile_training(
        self,
        loss_output: int | None = None,
        param_inputs: Sequence[int] = (),
        *,
        device: str = "cpu",
    ) -> CompiledTrainingGraph:
        """Consumes this graph builder and compiles a joint AOT forward+backward training graph."""
        if self._handle == 0:
            raise _ffi.FireError("Graph has already been compiled or freed", code="INVALID_ARGUMENT")
        out_id = self._last_node if loss_output is None else int(loss_output)
        if out_id is None:
            raise _ffi.FireError("Cannot compile an empty training graph", code="INVALID_ARGUMENT")
        dev_code = _ffi.parse_device(device)
        p_arr, p_len = _ffi.shape_array(param_inputs)
        h = self._handle
        self._handle = 0
        joint_h = _ffi.get_lib().fire_graph_compile_training(h, int(out_id), p_arr, p_len, dev_code)
        return CompiledTrainingGraph(joint_h, p_len)


from .compile_ext import TracedTensor, attach_wave12_graph_methods, compile_fn

attach_wave12_graph_methods(Graph)
GraphBuilder = Graph


class _CallableCompileModule(ModuleType):
    """Makes `fire.compile` usable both as a submodule and as `@fire.compile`."""

    def __call__(self, fn: Callable[..., Any] | None = None, *, device: str | None = None) -> Callable[..., Any]:
        return compile_fn(fn, device=device)


sys.modules[__name__].__class__ = _CallableCompileModule

__all__ = ["Graph", "GraphBuilder", "CompiledGraph", "CompiledTrainingGraph", "TracedTensor", "compile_fn"]
