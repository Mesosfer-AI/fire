"""Functional tensor operations backed by Fire's Rust autograd and backend dispatch."""

from __future__ import annotations

from typing import Sequence

from . import _ffi
from .tensor import (
    Generator,
    Tensor,
    arange,
    bernoulli,
    empty,
    full,
    full_like,
    linspace,
    ones_like,
    rand,
    randint,
    zeros_like,
)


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


def cat(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    arr, count = _ffi.handle_array([t.handle for t in tensors])
    return Tensor._from_handle(_ffi.get_lib().fire_op_cat(arr, count, int(dim)))


def stack(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    arr, count = _ffi.handle_array([t.handle for t in tensors])
    return Tensor._from_handle(_ffi.get_lib().fire_op_stack(arr, count, int(dim)))


def chunk(x: Tensor, chunks: int, dim: int = 0) -> tuple[Tensor, ...]:
    return x.chunk(chunks, dim=dim)


def split(x: Tensor, split_size: int | Sequence[int], dim: int = 0) -> tuple[Tensor, ...]:
    return x.split(split_size, dim=dim)


def repeat_interleave(x: Tensor, repeats: int, dim: int = 0) -> Tensor:
    return x.repeat_interleave(repeats, dim=dim)


def triu(x: Tensor, diagonal: int = 0) -> Tensor:
    return x.triu(diagonal=diagonal)


def tril(x: Tensor, diagonal: int = 0) -> Tensor:
    return x.tril(diagonal=diagonal)


def where(condition: Tensor, x: Tensor, y: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_where(condition.handle, x.handle, y.handle))


def masked_fill(x: Tensor, mask: Tensor, value: float | int | bool) -> Tensor:
    return x.masked_fill(mask, value)


def masked_select(x: Tensor, mask: Tensor) -> Tensor:
    return x.masked_select(mask)


def pow(x: Tensor, exponent: Tensor | float | int) -> Tensor:
    return x.pow(exponent)


def index_select(x: Tensor, dim: int, index: Tensor) -> Tensor:
    return x.index_select(dim, index)


def gather(x: Tensor, dim: int, index: Tensor) -> Tensor:
    return x.gather(dim, index)


def scatter_add(x: Tensor, dim: int, index: Tensor, src: Tensor) -> Tensor:
    return x.scatter_add(dim, index, src)


def topk(
    x: Tensor,
    k: int,
    dim: int = -1,
    largest: bool = True,
    sorted: bool = True,
) -> tuple[Tensor, Tensor]:
    return x.topk(k, dim=dim, largest=largest, sorted=sorted)


def sort(x: Tensor, dim: int = -1, descending: bool = False) -> tuple[Tensor, Tensor]:
    return x.sort(dim=dim, descending=descending)


def argsort(x: Tensor, dim: int = -1, descending: bool = False) -> Tensor:
    return x.argsort(dim=dim, descending=descending)


def _compare_op(code: int, a: Tensor, b: Tensor | float | int | bool) -> Tensor:
    res = a._compare(code, b)
    if res is NotImplemented:
        raise _ffi.FireError(f"Unsupported comparison operand type: {type(b).__name__}", code="INVALID_ARGUMENT")
    return res


def eq(a: Tensor, b: Tensor | float | int | bool) -> Tensor:
    return _compare_op(0, a, b)


def ne(a: Tensor, b: Tensor | float | int | bool) -> Tensor:
    return _compare_op(1, a, b)


def lt(a: Tensor, b: Tensor | float | int | bool) -> Tensor:
    return _compare_op(2, a, b)


def le(a: Tensor, b: Tensor | float | int | bool) -> Tensor:
    return _compare_op(3, a, b)


def gt(a: Tensor, b: Tensor | float | int | bool) -> Tensor:
    return _compare_op(4, a, b)


def ge(a: Tensor, b: Tensor | float | int | bool) -> Tensor:
    return _compare_op(5, a, b)


def any(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor:
    return x.any(dim=dim, keepdim=keepdim)


def all(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor:
    return x.all(dim=dim, keepdim=keepdim)


def isnan(x: Tensor) -> Tensor:
    return x.isnan()


def isinf(x: Tensor) -> Tensor:
    return x.isinf()


def logical_not(x: Tensor) -> Tensor:
    return x.logical_not()


def logical_and(a: Tensor, b: Tensor) -> Tensor:
    return a.logical_and(b)


def logical_or(a: Tensor, b: Tensor) -> Tensor:
    return a.logical_or(b)


def multinomial(
    probs: Tensor,
    num_samples: int,
    replacement: bool = False,
    *,
    generator: Generator | None = None,
) -> Tensor:
    return probs.multinomial(num_samples, replacement=replacement, generator=generator)


__all__ = [
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "abs",
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "silu",
    "gelu",
    "relu",
    "tanh",
    "sigmoid",
    "sum",
    "mean",
    "var",
    "max",
    "argmax",
    "softmax",
    "log_softmax",
    "matmul",
    "rms_norm",
    "layer_norm",
    "cross_entropy",
    "scaled_dot_product_attention",
    "embedding",
    "empty",
    "zeros_like",
    "ones_like",
    "full",
    "full_like",
    "arange",
    "linspace",
    "rand",
    "randint",
    "bernoulli",
    "cat",
    "stack",
    "chunk",
    "split",
    "repeat_interleave",
    "triu",
    "tril",
    "where",
    "masked_fill",
    "masked_select",
    "pow",
    "index_select",
    "gather",
    "scatter_add",
    "topk",
    "sort",
    "argsort",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "any",
    "all",
    "isnan",
    "isinf",
    "logical_not",
    "logical_and",
    "logical_or",
    "multinomial",
]
