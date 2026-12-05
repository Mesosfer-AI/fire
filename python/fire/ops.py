"""Functional tensor operations backed by Fire's Rust autograd and backend dispatch."""

from __future__ import annotations

from . import _ffi
from .tensor import Tensor


def _unary(name: str, x: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_unary(_ffi.UNARY_OP_CODES[name], x.handle))


def _binary(name: str, a: Tensor, b: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_binary(_ffi.BINARY_OP_CODES[name], a.handle, b.handle))


def _reduce(name: str, x: Tensor, dim: int, keepdim: bool) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_op_reduce(_ffi.REDUCE_OP_CODES[name], x.handle, int(dim), int(bool(keepdim)))
    )


def add(a: Tensor, b: Tensor) -> Tensor:
    return _binary("add", a, b)


def sub(a: Tensor, b: Tensor) -> Tensor:
    return _binary("sub", a, b)


def mul(a: Tensor, b: Tensor) -> Tensor:
    return _binary("mul", a, b)


def div(a: Tensor, b: Tensor) -> Tensor:
    return _binary("div", a, b)


def neg(x: Tensor) -> Tensor:
    return _unary("neg", x)


def abs(x: Tensor) -> Tensor:
    return _unary("abs", x)


def exp(x: Tensor) -> Tensor:
    return _unary("exp", x)


def log(x: Tensor) -> Tensor:
    return _unary("log", x)


def sqrt(x: Tensor) -> Tensor:
    return _unary("sqrt", x)


def rsqrt(x: Tensor) -> Tensor:
    return _unary("rsqrt", x)


def silu(x: Tensor) -> Tensor:
    return _unary("silu", x)


def gelu(x: Tensor) -> Tensor:
    return _unary("gelu", x)


def relu(x: Tensor) -> Tensor:
    return _unary("relu", x)


def tanh(x: Tensor) -> Tensor:
    return _unary("tanh", x)


def sigmoid(x: Tensor) -> Tensor:
    return _unary("sigmoid", x)


def sum(x: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor:
    return _reduce("sum", x, dim, keepdim)


def mean(x: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor:
    return _reduce("mean", x, dim, keepdim)


def var(x: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor:
    return _reduce("var", x, dim, keepdim)


def max(x: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor:
    return _reduce("max", x, dim, keepdim)


def argmax(x: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_argmax(x.handle, int(dim), int(bool(keepdim))))


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_softmax(x.handle, int(dim), 0))


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_softmax(x.handle, int(dim), 1))


def matmul(a: Tensor, b: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_matmul(a.handle, b.handle))


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_rms_norm(x.handle, weight.handle, float(eps)))


def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_layer_norm(x.handle, weight.handle, bias.handle, float(eps)))


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_cross_entropy(logits.handle, targets.handle))


def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, is_causal: bool = False) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_op_sdpa(q.handle, k.handle, v.handle, int(bool(is_causal)))
    )


def embedding(weight: Tensor, indices: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_embedding(weight.handle, indices.handle))
