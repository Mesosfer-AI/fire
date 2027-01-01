"""Functional tensor operations backed by Fire's Rust autograd and backend dispatch."""

from __future__ import annotations

from contextlib import contextmanager
from ctypes import byref, c_uint64
from typing import Any, Iterator, Sequence

from . import _ffi
from .tensor import (
    Generator, Tensor, arange, bernoulli, empty, full, full_like,
    linspace, ones_like, rand, randint, zeros_like,
)


def _unary(name: str, x: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_unary(_ffi.UNARY_OP_CODES[name], x.handle))


def _binary(name: str, a: Tensor, b: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_binary(_ffi.BINARY_OP_CODES[name], a.handle, b.handle))


def _reduce(name: str, x: Tensor, dim: int, keepdim: bool) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_op_reduce(_ffi.REDUCE_OP_CODES[name], x.handle, int(dim), int(bool(keepdim)))
    )


def _dims_array(dim: int | Sequence[int] | None) -> tuple[object, int]:
    if dim is None:
        return (None, 0)
    if isinstance(dim, int):
        return _ffi.signed_shape_array([dim])
    return _ffi.signed_shape_array([int(d) for d in dim])


def _pair(val: int | Sequence[int], name: str) -> tuple[int, int]:
    if isinstance(val, int) and not isinstance(val, bool):
        return (int(val), int(val))
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return (int(val[0]), int(val[1]))
    raise _ffi.FireError(f"'{name}' must be an int or 2-element sequence", code="INVALID_ARGUMENT")


def add(a: Tensor, b: Tensor) -> Tensor: return _binary("add", a, b)
def sub(a: Tensor, b: Tensor) -> Tensor: return _binary("sub", a, b)
def mul(a: Tensor, b: Tensor) -> Tensor: return _binary("mul", a, b)
def div(a: Tensor, b: Tensor) -> Tensor: return _binary("div", a, b)
def maximum(a: Tensor, b: Tensor) -> Tensor: return _binary("maximum", a, b)
def minimum(a: Tensor, b: Tensor) -> Tensor: return _binary("minimum", a, b)
def neg(x: Tensor) -> Tensor: return _unary("neg", x)
def abs(x: Tensor) -> Tensor: return _unary("abs", x)
def exp(x: Tensor) -> Tensor: return _unary("exp", x)
def log(x: Tensor) -> Tensor: return _unary("log", x)
def sqrt(x: Tensor) -> Tensor: return _unary("sqrt", x)
def rsqrt(x: Tensor) -> Tensor: return _unary("rsqrt", x)
def silu(x: Tensor) -> Tensor: return _unary("silu", x)
def gelu(x: Tensor) -> Tensor: return _unary("gelu", x)
def relu(x: Tensor) -> Tensor: return _unary("relu", x)
def tanh(x: Tensor) -> Tensor: return _unary("tanh", x)
def sigmoid(x: Tensor) -> Tensor: return _unary("sigmoid", x)
def sin(x: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_sin(x.handle))
def cos(x: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_cos(x.handle))
def square(x: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_square(x.handle))
def reciprocal(x: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_reciprocal(x.handle))


def clamp(x: Tensor, min: float | None = None, max: float | None = None) -> Tensor: return x.clamp(min=min, max=max)
def matmul(a: Tensor, b: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_matmul(a.handle, b.handle))
def addmm(bias: Tensor, mat1: Tensor, mat2: Tensor, *, beta: float = 1.0, alpha: float = 1.0) -> Tensor: return bias.addmm(mat1, mat2, beta=beta, alpha=alpha)
def outer(a: Tensor, b: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_outer(a.handle, b.handle))


def sum(x: Tensor, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> Tensor:
    if isinstance(dim, int) and not isinstance(dim, bool):
        return _reduce("sum", x, dim, keepdim)
    arr, n = _dims_array(dim)
    return Tensor._from_handle(_ffi.get_lib().fire_sum_dims(x.handle, arr, n, int(bool(keepdim))))


def mean(x: Tensor, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> Tensor:
    if isinstance(dim, int) and not isinstance(dim, bool):
        return _reduce("mean", x, dim, keepdim)
    arr, n = _dims_array(dim)
    return Tensor._from_handle(_ffi.get_lib().fire_mean_dims(x.handle, arr, n, int(bool(keepdim))))


def var(
    x: Tensor,
    dim: int | Sequence[int] | None = None,
    *,
    correction: int | None = None,
    keepdim: bool = False,
    unbiased: bool | None = None,
) -> Tensor:
    if correction is not None and unbiased is not None:
        raise ValueError("var() cannot specify both 'correction' and 'unbiased'")
    corr = int(correction) if correction is not None else (0 if unbiased is False else 1)
    if corr < 0:
        raise _ffi.FireError(f"var correction must be >= 0, got {corr}", code="INVALID_ARGUMENT")
    arr, n = _dims_array(dim)
    return Tensor._from_handle(_ffi.get_lib().fire_var_ext(x.handle, arr, n, corr, int(bool(keepdim))))


def max(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Any: return x.max(dim=dim, keepdim=keepdim)
def min(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Any: return x.min(dim=dim, keepdim=keepdim)
def argmax(x: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_argmax(x.handle, int(dim), int(bool(keepdim))))
def argmin(x: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_argmin(x.handle, int(dim), int(bool(keepdim))))


def vector_norm(
    x: Tensor,
    ord: float | str = 2.0,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
) -> Tensor:
    if isinstance(ord, str):
        key = ord.strip().lower()
        if key == "inf":
            ord_val = float("inf")
        elif key == "-inf":
            ord_val = float("-inf")
        else:
            raise _ffi.FireError(f"Invalid vector_norm ord '{ord}'", code="INVALID_ARGUMENT")
    else:
        ord_val = float(ord)
    arr, n = _dims_array(dim)
    return Tensor._from_handle(_ffi.get_lib().fire_vector_norm(x.handle, ord_val, arr, n, int(bool(keepdim))))


def softmax(x: Tensor, dim: int = -1) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_softmax(x.handle, int(dim), 0))
def log_softmax(x: Tensor, dim: int = -1) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_softmax(x.handle, int(dim), 1))


def conv1d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> Tensor:
    if stride < 1 or dilation < 1 or groups < 1 or padding < 0:
        raise _ffi.FireError("Invalid conv1d hyperparameters", code="INVALID_ARGUMENT")
    bh = 0 if bias is None else bias.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_conv1d(x.handle, weight.handle, bh, int(stride), int(padding), int(dilation), int(groups))
    )


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
    groups: int = 1,
) -> Tensor:
    sh, sw = _pair(stride, "stride")
    ph, pw = _pair(padding, "padding")
    dh, dw = _pair(dilation, "dilation")
    if sh < 1 or sw < 1 or dh < 1 or dw < 1 or groups < 1 or ph < 0 or pw < 0:
        raise _ffi.FireError("Invalid conv2d hyperparameters", code="INVALID_ARGUMENT")
    bh = 0 if bias is None else bias.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_conv2d(x.handle, weight.handle, bh, sh, sw, ph, pw, dh, dw, int(groups))
    )


def max_pool2d(
    x: Tensor,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    *,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    kh, kw = _pair(kernel_size, "kernel_size")
    sh, sw = (kh, kw) if stride is None else _pair(stride, "stride")
    ph, pw = _pair(padding, "padding")
    if kh < 1 or kw < 1 or sh < 1 or sw < 1 or ph < 0 or pw < 0:
        raise _ffi.FireError("Invalid max_pool2d parameters", code="INVALID_ARGUMENT")
    if return_indices:
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(_ffi.get_lib().fire_max_pool2d(x.handle, kh, kw, sh, sw, ph, pw, byref(idx_h)))
        return (Tensor(val_h), Tensor(int(idx_h.value)))
    return Tensor._from_handle(_ffi.get_lib().fire_max_pool2d(x.handle, kh, kw, sh, sw, ph, pw, None))


def avg_pool2d(
    x: Tensor,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    count_include_pad: bool = True,
) -> Tensor:
    kh, kw = _pair(kernel_size, "kernel_size")
    sh, sw = (kh, kw) if stride is None else _pair(stride, "stride")
    ph, pw = _pair(padding, "padding")
    if kh < 1 or kw < 1 or sh < 1 or sw < 1 or ph < 0 or pw < 0:
        raise _ffi.FireError("Invalid avg_pool2d parameters", code="INVALID_ARGUMENT")
    return Tensor._from_handle(
        _ffi.get_lib().fire_avg_pool2d(x.handle, kh, kw, sh, sw, ph, pw, int(bool(count_include_pad)))
    )


def pad(x: Tensor, pad: Sequence[int], mode: str = "constant", value: float = 0.0) -> Tensor:
    if mode != "constant":
        raise _ffi.FireError(f"Unsupported pad mode '{mode}' (only 'constant' supported)", code="INVALID_ARGUMENT")
    return x.pad(pad, value=value)


def rms_norm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-5) -> Tensor:
    wh = 0 if weight is None else weight.handle
    return Tensor._from_handle(_ffi.get_lib().fire_rms_norm_opt(x.handle, wh, float(eps)))


def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_layer_norm(x.handle, weight.handle, bias.handle, float(eps)))


def cross_entropy(
    logits: Tensor,
    targets: Tensor,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> Tensor:
    red = _ffi.parse_reduction(reduction)
    return Tensor._from_handle(
        _ffi.get_lib().fire_cross_entropy_ext(logits.handle, targets.handle, int(ignore_index), red, float(label_smoothing))
    )


def fused_linear_cross_entropy(
    x: Tensor,
    weight: Tensor,
    targets: Tensor | None = None,
    bias: Tensor | None = None,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
    chunk_size: int = 4,
) -> Tensor:
    if isinstance(bias, Tensor) and (
        targets is None or (isinstance(targets, Tensor) and str(targets.dtype) not in _ffi.INT_DTYPES and str(bias.dtype) in _ffi.INT_DTYPES)
    ):
        targets, bias = bias, targets
    if not isinstance(targets, Tensor):
        raise _ffi.FireError("fused_linear_cross_entropy requires a Tensor for targets", code="INVALID_ARGUMENT")
    if chunk_size < 1:
        raise _ffi.FireError("chunk_size must be >= 1", code="INVALID_ARGUMENT")
    bh = 0 if bias is None else bias.handle
    red = _ffi.parse_reduction(reduction)
    return Tensor._from_handle(
        _ffi.get_lib().fire_fused_linear_cross_entropy(
            x.handle, weight.handle, bh, targets.handle, int(ignore_index), red, float(label_smoothing), int(chunk_size)
        )
    )


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    is_causal: bool = False,
    *,
    enable_gqa: bool = False,
    window_size: int | None = None,
    scale: float | None = None,
) -> Tensor:
    if window_size is not None and int(window_size) < 1:
        raise _ffi.FireError(f"window_size must be >= 1, got {window_size}", code="INVALID_ARGUMENT")
    has_w, w_val = (0, 0) if window_size is None else (1, int(window_size))
    has_s, s_val = (0, 0.0) if scale is None else (1, float(scale))
    return Tensor._from_handle(
        _ffi.get_lib().fire_sdpa_ext(
            q.handle, k.handle, v.handle, int(bool(is_causal)), int(bool(enable_gqa)), has_w, w_val, has_s, s_val
        )
    )


sdpa = scaled_dot_product_attention


def apply_rope(x: Tensor, theta: float = 10000.0, offset: int = 0) -> Tensor:
    if offset < 0:
        raise _ffi.FireError(f"RoPE offset must be >= 0, got {offset}", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_apply_rope(x.handle, float(theta), int(offset)))


def batch_norm2d(
    x: Tensor,
    running_mean: Tensor | None,
    running_var: Tensor | None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    rm = 0 if running_mean is None else running_mean.handle
    rv = 0 if running_var is None else running_var.handle
    w = 0 if weight is None else weight.handle
    b = 0 if bias is None else bias.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_batch_norm2d(x.handle, rm, rv, w, b, int(bool(training)), float(momentum), float(eps))
    )


def group_norm(
    x: Tensor,
    num_groups: int,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    if num_groups < 1:
        raise _ffi.FireError(f"num_groups must be >= 1, got {num_groups}", code="INVALID_ARGUMENT")
    w = 0 if weight is None else weight.handle
    b = 0 if bias is None else bias.handle
    return Tensor._from_handle(_ffi.get_lib().fire_group_norm(x.handle, int(num_groups), w, b, float(eps)))


def embedding(weight: Tensor, indices: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_op_embedding(weight.handle, indices.handle))


def cat(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    arr, count = _ffi.handle_array([t.handle for t in tensors])
    return Tensor._from_handle(_ffi.get_lib().fire_op_cat(arr, count, int(dim)))


def stack(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    arr, count = _ffi.handle_array([t.handle for t in tensors])
    return Tensor._from_handle(_ffi.get_lib().fire_op_stack(arr, count, int(dim)))


def chunk(x: Tensor, chunks: int, dim: int = 0) -> tuple[Tensor, ...]: return x.chunk(chunks, dim=dim)
def split(x: Tensor, split_size: int | Sequence[int], dim: int = 0) -> tuple[Tensor, ...]: return x.split(split_size, dim=dim)
def repeat_interleave(x: Tensor, repeats: int, dim: int = 0) -> Tensor: return x.repeat_interleave(repeats, dim=dim)
def triu(x: Tensor, diagonal: int = 0) -> Tensor: return x.triu(diagonal=diagonal)
def tril(x: Tensor, diagonal: int = 0) -> Tensor: return x.tril(diagonal=diagonal)
def where(condition: Tensor, x: Tensor, y: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_op_where(condition.handle, x.handle, y.handle))
def masked_fill(x: Tensor, mask: Tensor, value: float | int | bool) -> Tensor: return x.masked_fill(mask, value)
def masked_select(x: Tensor, mask: Tensor) -> Tensor: return x.masked_select(mask)
def pow(x: Tensor, exponent: Tensor | float | int) -> Tensor: return x.pow(exponent)
def index_select(x: Tensor, dim: int, index: Tensor) -> Tensor: return x.index_select(dim, index)
def gather(x: Tensor, dim: int, index: Tensor) -> Tensor: return x.gather(dim, index)
def scatter_add(x: Tensor, dim: int, index: Tensor, src: Tensor) -> Tensor: return x.scatter_add(dim, index, src)
def topk(x: Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True) -> tuple[Tensor, Tensor]: return x.topk(k, dim=dim, largest=largest, sorted=sorted)
def sort(x: Tensor, dim: int = -1, descending: bool = False) -> tuple[Tensor, Tensor]: return x.sort(dim=dim, descending=descending)
def argsort(x: Tensor, dim: int = -1, descending: bool = False) -> Tensor: return x.argsort(dim=dim, descending=descending)


def _compare_op(code: int, a: Tensor, b: Tensor | float | int | bool) -> Tensor:
    res = a._compare(code, b)
    if res is NotImplemented:
        raise _ffi.FireError(f"Unsupported comparison operand type: {type(b).__name__}", code="INVALID_ARGUMENT")
    return res


def eq(a: Tensor, b: Tensor | float | int | bool) -> Tensor: return _compare_op(0, a, b)
def ne(a: Tensor, b: Tensor | float | int | bool) -> Tensor: return _compare_op(1, a, b)
def lt(a: Tensor, b: Tensor | float | int | bool) -> Tensor: return _compare_op(2, a, b)
def le(a: Tensor, b: Tensor | float | int | bool) -> Tensor: return _compare_op(3, a, b)
def gt(a: Tensor, b: Tensor | float | int | bool) -> Tensor: return _compare_op(4, a, b)
def ge(a: Tensor, b: Tensor | float | int | bool) -> Tensor: return _compare_op(5, a, b)
def any(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor: return x.any(dim=dim, keepdim=keepdim)
def all(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor: return x.all(dim=dim, keepdim=keepdim)
def isnan(x: Tensor) -> Tensor: return x.isnan()
def isinf(x: Tensor) -> Tensor: return x.isinf()
def logical_not(x: Tensor) -> Tensor: return x.logical_not()
def logical_and(a: Tensor, b: Tensor) -> Tensor: return a.logical_and(b)
def logical_or(a: Tensor, b: Tensor) -> Tensor: return a.logical_or(b)


def multinomial(
    probs: Tensor,
    num_samples: int,
    replacement: bool = False,
    *,
    generator: Generator | None = None,
) -> Tensor:
    return probs.multinomial(num_samples, replacement=replacement, generator=generator)


def is_inference_mode() -> bool:
    """Returns True when thread-local inference mode is currently active."""
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_is_inference_mode()))


@contextmanager
def inference_mode() -> Iterator[None]:
    """Context manager disabling autograd and view tracking for low-overhead inference."""
    _ffi.check_status(_ffi.get_lib().fire_inference_mode_enter())
    try:
        yield
    finally:
        _ffi.check_status(_ffi.get_lib().fire_inference_mode_exit())


def cuda_is_available() -> bool:
    """Returns True if a live CUDA driver and at least one CUDA GPU are available."""
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_cuda_is_available()))


def cuda_device_count() -> int:
    """Returns the number of discovered CUDA GPUs (0 if unavailable)."""
    return _ffi.check_nonneg(_ffi.get_lib().fire_cuda_device_count())


from . import ops_ext, ops_longtail  # noqa: E402
from .ops_ext import (  # noqa: E402
    acos, arccos, arcsin, arctan, arctan2, asin, atan, atan2, bincount, ceil, cosh, cumprod,
    cumsum, diag, diagonal, einsum, erf, erfc, expm1, flip, floor, fmod, index_add, index_copy,
    index_fill, index_put, lerp, log1p, moveaxis, movedim, nan_to_num, nonzero, one_hot,
    remainder, repeat, rocm_device_count, rocm_is_available, roll, round, scatter, sign, sinh,
    take_along_dim, tile, trace, trunc, unbind, unique,
)
from .ops_longtail import (  # noqa: E402
    expand_copy, ger, hardshrink, is_same_size, isreal, kron, msort, narrow_copy, renorm,
    split_with_sizes, sum_to_size, unflatten,
)

__all__ = [
    "add", "sub", "mul", "div", "maximum", "minimum", "neg", "abs", "exp", "log", "sqrt", "rsqrt",
    "silu", "gelu", "relu", "tanh", "sigmoid", "sin", "cos", "square", "reciprocal", "clamp",
    "sum", "mean", "var", "max", "min", "argmax", "argmin", "vector_norm", "softmax", "log_softmax",
    "matmul", "addmm", "outer", "conv1d", "conv2d", "max_pool2d", "avg_pool2d", "pad",
    "rms_norm", "layer_norm", "cross_entropy", "fused_linear_cross_entropy",
    "scaled_dot_product_attention", "sdpa", "apply_rope", "batch_norm2d", "group_norm", "embedding",
    "empty", "zeros_like", "ones_like", "full", "full_like", "arange", "linspace", "rand", "randint", "bernoulli",
    "cat", "stack", "chunk", "split", "repeat_interleave", "triu", "tril",
    "where", "masked_fill", "masked_select", "pow", "index_select", "gather", "scatter_add",
    "topk", "sort", "argsort", "eq", "ne", "lt", "le", "gt", "ge",
    "any", "all", "isnan", "isinf", "logical_not", "logical_and", "logical_or", "multinomial",
    "inference_mode", "is_inference_mode", "cuda_is_available", "cuda_device_count",
    *ops_ext.__all__,
    *ops_longtail.__all__,
]
