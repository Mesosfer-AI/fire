"""Fire: Fast-compiling, memory-efficient deep learning framework in Rust with Python bindings."""

from __future__ import annotations

from types import SimpleNamespace

from . import (
    amp, autograd_fn, compile, data, distributed, dlpack, foreach, fp8,
    memory, nn, ops, ops_ext, optim, safetensors,
)
from ._ffi import FireError
from .amp import GradScaler, autocast, is_autocast_enabled
from .autograd_fn import Function, FunctionCtx, RemovableHandle, grad, register_hook
from .compile import CompiledGraph, CompiledTrainingGraph, Graph
from .data import DataLoader, TensorDataset, TokenBatchLoader
from .dlpack import from_dlpack, from_numpy, to_dlpack
from .foreach import (
    _foreach_abs, _foreach_abs_, _foreach_add, _foreach_add_, _foreach_clamp_max,
    _foreach_clamp_max_, _foreach_clamp_min, _foreach_clamp_min_, _foreach_copy_,
    _foreach_div, _foreach_div_, _foreach_lerp, _foreach_lerp_, _foreach_mul, _foreach_mul_,
    _foreach_neg, _foreach_neg_, _foreach_norm, _foreach_reciprocal, _foreach_reciprocal_,
    _foreach_sqrt, _foreach_sqrt_, _foreach_sub, _foreach_sub_, _foreach_zero_,
)
from .fp8 import (
    FInfo, Float8Linear, Float8LinearConfig, IInfo, _scaled_mm,
    convert_to_float8_training, finfo, float8_e4m3fn, float8_e5m2, iinfo, scaled_mm,
)
from .memory import (
    clear_kernel_cache, device_name, empty_cache, execution_stats, igpu_is_available,
    is_grad_enabled, memory_stats, no_grad, reset_execution_stats, reset_peak_memory,
    set_grad_enabled, synchronize,
)
from .ops import (
    abs, acos, add, addmm, all, any, apply_rope, arccos, arcsin, arctan, arctan2, argmax,
    argmin, argsort, asin, atan, atan2, avg_pool2d, batch_norm2d, bincount, cat, ceil, chunk,
    clamp, conv1d, conv2d, cos, cosh, cross_entropy, cuda_device_count, cuda_is_available,
    cumprod, cumsum, diag, diagonal, div, einsum, embedding, eq, erf, erfc, exp, expm1, flip,
    floor, fmod, fused_linear_cross_entropy, gather, ge, gelu, group_norm, gt, index_add,
    index_copy, index_fill, index_put, index_select, inference_mode, is_inference_mode, isinf,
    isnan, layer_norm, le, lerp, log, log1p, log_softmax, logical_and, logical_not, logical_or,
    lt, masked_fill, masked_select, matmul, max, max_pool2d, maximum, mean, min, minimum,
    moveaxis, movedim, mul, multinomial, nan_to_num, ne, neg, nonzero, one_hot, outer, pad, pow,
    reciprocal, relu, remainder, repeat, repeat_interleave, rms_norm, rocm_device_count,
    rocm_is_available, roll, round, rsqrt, scaled_dot_product_attention, scatter, scatter_add,
    sdpa, sigmoid, sign, silu, sin, sinh, softmax, sort, split, sqrt, square, stack, sub, sum,
    take_along_dim, tanh, tile, topk, trace, tril, triu, trunc, unbind, unique, var,
    vector_norm, where,
)
from .tensor import (
    Generator, Tensor, arange, bernoulli, empty, empty_like, from_bytes, from_torch, full,
    full_like, linspace, ones, ones_like, rand, randint, randn, tensor, zeros, zeros_like,
)

# Attach PyTorch-compatible sub-namespaces and nn FP8 exports.
nn.Float8Linear = Float8Linear  # type: ignore[attr-defined]
nn.Float8LinearConfig = Float8LinearConfig  # type: ignore[attr-defined]
nn.convert_to_float8_training = convert_to_float8_training  # type: ignore[attr-defined]
autograd = SimpleNamespace(Function=Function, FunctionCtx=FunctionCtx, grad=grad)
utils = SimpleNamespace(dlpack=dlpack)

__version__ = "0.2.0"

__all__ = [
    "__version__", "FireError", "Generator", "Tensor", "Graph", "CompiledGraph", "CompiledTrainingGraph",
    "GradScaler", "autocast", "is_autocast_enabled", "TensorDataset", "DataLoader", "TokenBatchLoader",
    "RemovableHandle", "Function", "FunctionCtx", "grad", "register_hook",
    "float8_e4m3fn", "float8_e5m2", "FInfo", "IInfo", "finfo", "iinfo",
    "scaled_mm", "_scaled_mm", "Float8Linear", "Float8LinearConfig", "convert_to_float8_training",
    "tensor", "empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like", "full", "full_like",
    "arange", "linspace", "rand", "randn", "randint", "bernoulli",
    "from_bytes", "from_torch", "from_numpy", "from_dlpack", "to_dlpack",
    "amp", "autograd", "autograd_fn", "compile", "data", "distributed", "dlpack",
    "foreach", "fp8", "memory", "nn", "ops", "ops_ext", "optim", "safetensors", "utils",
    "no_grad", "is_grad_enabled", "set_grad_enabled", "inference_mode", "is_inference_mode",
    "memory_stats", "reset_peak_memory", "empty_cache", "clear_kernel_cache", "synchronize",
    "execution_stats", "reset_execution_stats", "igpu_is_available", "cuda_is_available",
    "cuda_device_count", "rocm_is_available", "rocm_device_count", "device_name",
    "add", "sub", "mul", "div", "maximum", "minimum", "neg", "abs", "exp", "log", "sqrt", "rsqrt",
    "silu", "gelu", "relu", "tanh", "sigmoid", "sin", "cos", "square", "reciprocal", "clamp",
    "asin", "arcsin", "acos", "arccos", "atan", "arctan", "sinh", "cosh",
    "erf", "erfc", "expm1", "log1p", "floor", "ceil", "round", "trunc", "sign",
    "atan2", "arctan2", "fmod", "remainder", "lerp", "nan_to_num",
    "cumsum", "cumprod", "roll", "flip", "repeat", "tile", "unbind",
    "movedim", "moveaxis", "diag", "diagonal", "trace", "einsum",
    "one_hot", "nonzero", "unique", "bincount",
    "sum", "mean", "var", "max", "min", "argmax", "argmin", "vector_norm", "softmax", "log_softmax",
    "matmul", "addmm", "outer", "conv1d", "conv2d", "max_pool2d", "avg_pool2d", "pad",
    "rms_norm", "layer_norm", "cross_entropy", "fused_linear_cross_entropy",
    "scaled_dot_product_attention", "sdpa", "apply_rope", "batch_norm2d", "group_norm", "embedding",
    "cat", "stack", "chunk", "split", "repeat_interleave", "triu", "tril",
    "where", "masked_fill", "masked_select", "pow", "index_select", "gather",
    "scatter", "scatter_add", "take_along_dim", "index_add", "index_copy", "index_fill", "index_put",
    "topk", "sort", "argsort", "eq", "ne", "lt", "le", "gt", "ge",
    "any", "all", "isnan", "isinf", "logical_not", "logical_and", "logical_or", "multinomial",
    "_foreach_add", "_foreach_add_", "_foreach_sub", "_foreach_sub_",
    "_foreach_mul", "_foreach_mul_", "_foreach_div", "_foreach_div_",
    "_foreach_lerp", "_foreach_lerp_", "_foreach_copy_", "_foreach_zero_",
    "_foreach_neg", "_foreach_neg_", "_foreach_abs", "_foreach_abs_",
    "_foreach_sqrt", "_foreach_sqrt_", "_foreach_reciprocal", "_foreach_reciprocal_",
    "_foreach_clamp_min", "_foreach_clamp_min_", "_foreach_clamp_max", "_foreach_clamp_max_",
    "_foreach_norm",
]
