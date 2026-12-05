"""Fire: Fast-compiling, memory-efficient deep learning framework in Rust with Python bindings."""

from __future__ import annotations

from . import amp, compile, data, memory, nn, ops, optim, safetensors
from ._ffi import FireError
from .amp import GradScaler, autocast, is_autocast_enabled
from .compile import CompiledGraph, CompiledTrainingGraph, Graph
from .data import DataLoader, TensorDataset, TokenBatchLoader
from .memory import (
    clear_kernel_cache, device_name, empty_cache, execution_stats, igpu_is_available,
    is_grad_enabled, memory_stats, no_grad, reset_execution_stats, reset_peak_memory,
    set_grad_enabled, synchronize,
)
from .ops import (
    abs, add, addmm, all, any, apply_rope, argmax, argmin, argsort, avg_pool2d, batch_norm2d,
    cat, chunk, clamp, conv1d, conv2d, cos, cross_entropy, cuda_device_count, cuda_is_available,
    div, embedding, eq, exp, fused_linear_cross_entropy, gather, ge, gelu, group_norm, gt,
    index_select, inference_mode, is_inference_mode, isinf, isnan, layer_norm, le, log,
    log_softmax, logical_and, logical_not, logical_or, lt, masked_fill, masked_select, matmul,
    max, max_pool2d, maximum, mean, min, minimum, mul, multinomial, ne, neg, outer, pad, pow, reciprocal, relu,
    repeat_interleave, rms_norm, rsqrt, scaled_dot_product_attention, scatter_add, sdpa, sigmoid,
    silu, sin, softmax, sort, split, sqrt, square, stack, sub, sum, tanh, topk, tril, triu, var,
    vector_norm, where,
)
from .tensor import (
    Generator, Tensor, arange, bernoulli, empty, from_bytes, from_torch, full, full_like,
    linspace, ones, ones_like, rand, randint, randn, tensor, zeros, zeros_like,
)

__version__ = "0.2.0"

__all__ = [
    "__version__", "FireError", "Generator", "Tensor", "Graph", "CompiledGraph", "CompiledTrainingGraph",
    "GradScaler", "autocast", "is_autocast_enabled", "TensorDataset", "DataLoader", "TokenBatchLoader",
    "tensor", "empty", "zeros", "zeros_like", "ones", "ones_like", "full", "full_like",
    "arange", "linspace", "rand", "randn", "randint", "bernoulli", "from_bytes", "from_torch",
    "amp", "compile", "data", "memory", "nn", "ops", "optim", "safetensors",
    "no_grad", "is_grad_enabled", "set_grad_enabled", "inference_mode", "is_inference_mode",
    "memory_stats", "reset_peak_memory", "empty_cache", "clear_kernel_cache", "synchronize",
    "execution_stats", "reset_execution_stats", "igpu_is_available", "cuda_is_available",
    "cuda_device_count", "device_name",
    "add", "sub", "mul", "div", "maximum", "minimum", "neg", "abs", "exp", "log", "sqrt", "rsqrt",
    "silu", "gelu", "relu", "tanh", "sigmoid", "sin", "cos", "square", "reciprocal", "clamp",
    "sum", "mean", "var", "max", "min", "argmax", "argmin", "vector_norm", "softmax", "log_softmax",
    "matmul", "addmm", "outer", "conv1d", "conv2d", "max_pool2d", "avg_pool2d", "pad",
    "rms_norm", "layer_norm", "cross_entropy", "fused_linear_cross_entropy",
    "scaled_dot_product_attention", "sdpa", "apply_rope", "batch_norm2d", "group_norm", "embedding",
    "cat", "stack", "chunk", "split", "repeat_interleave", "triu", "tril",
    "where", "masked_fill", "masked_select", "pow", "index_select", "gather", "scatter_add",
    "topk", "sort", "argsort", "eq", "ne", "lt", "le", "gt", "ge",
    "any", "all", "isnan", "isinf", "logical_not", "logical_and", "logical_or", "multinomial",
]
