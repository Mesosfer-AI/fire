"""Static SSA graph builder and ahead-of-time fused graph compiler (`fire-compile`)."""

from __future__ import annotations

from typing import Any, Sequence

from . import _ffi
from .tensor import Tensor


class CompiledGraph:
    """Executable fused computation graph produced by `Graph.compile(...)`."""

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


class Graph:
    """Declarative SSA graph builder targeting `fire-compile` fusion and static memory planning."""

    __slots__ = ("_handle", "_last_node")

    def __init__(self) -> None:
        self._handle = _ffi.check_handle(_ffi.get_lib().fire_graph_new())
        self._last_node: int | None = None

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
        return self._record(
            _ffi.get_lib().fire_graph_input(self._handle, arr, rank, _ffi.parse_dtype(dtype))
        )

    def unary(self, op: str, x: int) -> int:
        key = op.strip().lower()
        if key not in _ffi.UNARY_OP_CODES:
            raise _ffi.FireError(f"Unknown unary graph op '{op}'", code="INVALID_ARGUMENT")
        return self._record(_ffi.get_lib().fire_graph_unary(self._handle, _ffi.UNARY_OP_CODES[key], int(x)))

    def binary(self, op: str, a: int, b: int) -> int:
        key = op.strip().lower()
        if key not in _ffi.BINARY_OP_CODES:
            raise _ffi.FireError(f"Unknown binary graph op '{op}'", code="INVALID_ARGUMENT")
        return self._record(
            _ffi.get_lib().fire_graph_binary(self._handle, _ffi.BINARY_OP_CODES[key], int(a), int(b))
        )

    def add(self, a: int, b: int) -> int:
        return self.binary("add", a, b)

    def sub(self, a: int, b: int) -> int:
        return self.binary("sub", a, b)

    def mul(self, a: int, b: int) -> int:
        return self.binary("mul", a, b)

    def div(self, a: int, b: int) -> int:
        return self.binary("div", a, b)

    def silu(self, x: int) -> int:
        return self.unary("silu", x)

    def gelu(self, x: int) -> int:
        return self.unary("gelu", x)

    def relu(self, x: int) -> int:
        return self.unary("relu", x)

    def exp(self, x: int) -> int:
        return self.unary("exp", x)

    def tanh(self, x: int) -> int:
        return self.unary("tanh", x)

    def sigmoid(self, x: int) -> int:
        return self.unary("sigmoid", x)

    def neg(self, x: int) -> int:
        return self.unary("neg", x)

    def abs(self, x: int) -> int:
        return self.unary("abs", x)

    def sqrt(self, x: int) -> int:
        return self.unary("sqrt", x)

    def rsqrt(self, x: int) -> int:
        return self.unary("rsqrt", x)

    def matmul(self, a: int, b: int) -> int:
        return self._record(_ffi.get_lib().fire_graph_matmul(self._handle, int(a), int(b)))

    def rms_norm(self, x: int, weight: int, eps: float = 1e-5) -> int:
        return self._record(_ffi.get_lib().fire_graph_rms_norm(self._handle, int(x), int(weight), float(eps)))

    def softmax(self, x: int, dim: int = -1) -> int:
        return self._record(_ffi.get_lib().fire_graph_softmax(self._handle, int(x), int(dim)))

    def compile(self, output: int | str | None = None, *, device: str = "cpu") -> CompiledGraph:
        """Consumes this graph builder and compiles it for `device` (`'cpu'`, `'igpu'`, or `'meta'`)."""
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

        h = self._handle
        self._handle = 0
        compiled_handle = _ffi.get_lib().fire_graph_compile(h, int(out_id), _ffi.parse_device(device))
        return CompiledGraph(compiled_handle)
