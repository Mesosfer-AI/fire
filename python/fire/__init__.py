"""Fire: Fast-compiling, memory-efficient deep learning framework in Rust with Python bindings."""

from __future__ import annotations

import sys
from types import ModuleType

from . import (
    _ffi, _ffi_longtail_sys, _ffi_longtail_tensor, _func_dual, _tensor_comp, _tensor_dropin,
    _tensor_ext, _tensor_inplace, _tensor_inplace_ext, _tensor_longtail, _tensor_surface,
    amp, autograd_ext, autograd_fn, compile, compile_ext, data, device_backends, distributed,
    distributed_adv, distributed_moe, distributions, distributions_ext, distributions_tails,
    distributions_transforms, dlpack, factories, fft, foreach, forward_ad, fp8, func, functional,
    functional_longtail, functional_spatial, gpu_async, grid_metric_ops, linalg, linalg_dropin,
    masked, memory, nn, nn_adv_layers, nn_dropin, nn_init, nn_lazy_pad, nn_longtail, nn_losses_act,
    nn_parametrize, nn_rnn_prune, nn_seq, nn_utils_ext, nn_vision, ops, ops_algebra_surface,
    ops_comp, ops_ext, ops_longtail, ops_math_surface, ops_stats_scatter, optim, optim_dropin,
    optim_ext, profiler_export, quantization, safetensors, schedulers_dropin, schedulers_ext,
    serialization_state, signal_windows, sparse, special, testing, types_surface, utils_data,
    utils_data_ext,
)
from ._ffi import FireError
from .amp import GradScaler, autocast, is_autocast_enabled
from .autograd_ext import autograd, enable_grad, no_grad, set_grad_enabled
from .autograd_fn import Function, FunctionCtx, RemovableHandle, grad, register_hook
from .compile import CompiledGraph, CompiledTrainingGraph, Graph, GraphBuilder, TracedTensor
from .device_backends import backends, cuda, igpu, rocm
from .distributions import gumbel_softmax
from .dlpack import from_dlpack, from_numpy, to_dlpack
from .fft import (
    angle, bartlett_window, blackman_window, complex, conj, hamming_window, hann_window,
    imag, istft, polar, real, stft, view_as_complex, view_as_real,
)
from .foreach import (
    _foreach_abs, _foreach_abs_, _foreach_add, _foreach_add_, _foreach_clamp_max,
    _foreach_clamp_max_, _foreach_clamp_min, _foreach_clamp_min_, _foreach_copy_,
    _foreach_div, _foreach_div_, _foreach_lerp, _foreach_lerp_, _foreach_mul, _foreach_mul_,
    _foreach_neg, _foreach_neg_, _foreach_norm, _foreach_reciprocal, _foreach_reciprocal_,
    _foreach_sqrt, _foreach_sqrt_, _foreach_sub, _foreach_sub_, _foreach_zero_,
)
from .fp8 import (
    FInfo, Float8Linear, Float8LinearConfig, IInfo, _scaled_mm,
    convert_to_float8_training, finfo, scaled_mm,
)
from .types_surface import iinfo, promote_types
from .functional import pad
from .functional_longtail import (
    adaptive_max_pool1d, adaptive_max_pool2d, adaptive_max_pool3d,
    max_pool1d, max_pool2d, max_pool3d, scaled_grouped_mm,
)
_scaled_grouped_mm = scaled_grouped_mm
from .grid_metric_ops import (
    adaptive_avg_pool1d, adaptive_avg_pool3d,
    affine_grid, avg_pool1d, avg_pool3d, batch_norm3d, bilinear, channel_shuffle,
    cosine_similarity, gaussian_nll_loss, grid_sample, hinge_embedding_loss, instance_norm3d,
    local_response_norm, margin_ranking_loss, max_unpool2d,
    pairwise_distance, poisson_nll_loss, triplet_margin_loss,
)
from .linalg import cholesky_solve, geqrf, kron, lobpcg, ormqr, pca_lowrank, svd_lowrank
from .memory import (
    clear_kernel_cache, cuda_kernel_names, device_name, empty_cache, execution_stats,
    igpu_is_available, is_grad_enabled, memory_stats, reset_execution_stats,
    reset_peak_memory, rocm_driver_version, rocm_kernel_names, synchronize,
)
from .nn_utils_ext import Buffer, Parameter
from .ops import (
    abs, acos, add, addmm, all, any, apply_rope, arccos, arcsin, arctan, arctan2, argmax,
    argmin, argsort, asin, atan, atan2, avg_pool2d, batch_norm2d, bincount, cat, ceil, chunk,
    clamp, conv1d, conv2d, cos, cosh, cross_entropy, cuda_device_count, cuda_is_available,
    cumprod, cumsum, diag, diagonal, div, einsum, embedding, eq, erf, erfc, exp, expm1, flip,
    floor, fmod, fused_linear_cross_entropy, gather, ge, gelu, group_norm, gt, index_add,
    index_copy, index_fill, index_put, index_select, inference_mode, is_inference_mode, isinf,
    isnan, layer_norm, le, lerp, log, log1p, log_softmax, logical_and, logical_not, logical_or,
    lt, masked_fill, masked_select, matmul, max, maximum, mean, min, minimum,
    moveaxis, movedim, mul, multinomial, nan_to_num, ne, neg, nonzero, one_hot, outer, pow,
    reciprocal, relu, remainder, repeat, repeat_interleave, rms_norm, rocm_device_count,
    rocm_is_available, roll, round, rsqrt, scaled_dot_product_attention, scatter, scatter_add,
    sdpa, sigmoid, sign, silu, sin, sinh, softmax, sort, split, sqrt, square, stack, sub, sum,
    take_along_dim, tanh, tile, topk, trace, tril, triu, trunc, unbind, unique, var,
    vector_norm, where,
)
from .ops_comp import (
    bitwise_and, bitwise_left_shift, bitwise_not, bitwise_or, bitwise_right_shift, bitwise_xor,
    block_diag, broadcast_tensors, bucketize, cartesian_prod, cdist, column_stack, copysign,
    cummax, cummin, cumulative_trapezoid, diff, dstack, einsum_path, frexp, gcd, heaviside,
    histc, histogram, hstack, hypot, isin, lcm, ldexp, logcumsumexp, meshgrid, nextafter, rot90,
    row_stack, searchsorted, tensor_split, tensordot, trapezoid, vander, vstack,
)
from .quantization import fake_quantize_per_channel_affine, fake_quantize_per_tensor_affine
from .signal_windows import kaiser_window
from .sparse import nested_tensor, spdiags, sparse_coo_tensor, sparse_csc_tensor, sparse_csr_tensor
from .special import (
    digamma, erfcx, erfinv, exp2, expit, gammainc, gammaincc, i0, lgamma, logit, multigammaln,
    polygamma, sinc, xlog1py, xlogy, zeta,
)
from .tensor import (
    Generator, Tensor, arange, bernoulli, empty, empty_like, from_bytes, from_torch, full,
    full_like, linspace, ones, ones_like, rand, randint, randn, zeros, zeros_like,
)
from .types_surface import Size, device, dtype
from .utils_data import DataLoader, TensorDataset, TokenBatchLoader

# Register Wave 13 longtail FFI bindings lazily whenever `_ffi.get_lib()` initializes the native DLL.
_orig_ffi_get_lib = _ffi.get_lib
_w13_ffi_bound_id: int | None = None


def _get_lib_with_wave13() -> object:
    global _w13_ffi_bound_id
    lib = _orig_ffi_get_lib()
    if _w13_ffi_bound_id != id(lib):
        if hasattr(lib, "fire_dtype_is_signed"):
            _ffi_longtail_tensor.register_longtail_tensor_ffi(lib)
        if hasattr(lib, "fire_gpu_stream_new"):
            _ffi_longtail_sys.register_longtail_sys_ffi(lib)
        _w13_ffi_bound_id = id(lib)
    return lib


_ffi.get_lib = _get_lib_with_wave13  # type: ignore[assignment]

# Install Wave 8-13 Tensor methods, DualTensor dispatch, and packed RNN dispatch.
_tensor_ext.install_wave8_tensor_interop()
_tensor_comp.install_wave10_tensor_methods()
_tensor_dropin.install_wave11_tensor_methods()
_tensor_surface.attach_surface_methods(Tensor)
_tensor_inplace.attach_inplace_methods(Tensor)
_tensor_longtail.install_wave13_tensor_methods()
_tensor_inplace_ext.install_wave13_inplace_methods()
_func_dual.install_dual_dispatch(sys.modules[__name__])
nn_rnn_prune.install_packed_rnn_dispatch()
tensor = factories.tensor
F = functional

# Re-export Wave 11-13 top-level functions, predicates, stats, scatter, math, algebra & longtail symbols.
_this_mod = sys.modules[__name__]
for _mod in (serialization_state, ops_stats_scatter, ops_math_surface, ops_algebra_surface, ops_longtail):
    for _name in _mod.__all__:
        setattr(_this_mod, _name, getattr(_mod, _name))
sum, prod = _tensor_longtail._tensor_sum, _tensor_longtail._tensor_prod
cumsum, cumprod = _tensor_longtail._tensor_cumsum, _tensor_longtail._tensor_cumprod

# Attach PyTorch-compatible sub-namespaces and Wave 7-13 nn/optim/distributed exports.
nn.Float8Linear = Float8Linear  # type: ignore[attr-defined]
nn.Float8LinearConfig = Float8LinearConfig  # type: ignore[attr-defined]
nn.convert_to_float8_training = convert_to_float8_training  # type: ignore[attr-defined]
nn.functional = functional  # type: ignore[attr-defined]
nn.F = functional  # type: ignore[attr-defined]
nn.init = nn_init  # type: ignore[attr-defined]
nn.utils = nn_utils_ext.nn_utils  # type: ignore[attr-defined]
for _mod in (nn_losses_act, nn_vision, nn_seq, nn_adv_layers, nn_dropin, nn_lazy_pad, nn_longtail):
    for _name in _mod.__all__:
        setattr(nn, _name, getattr(_mod, _name))
        if _name not in nn.__all__:
            nn.__all__.append(_name)

for _name in (
    "Int4Linear", "Nf4Linear", "LoRALinear", "DoRALinear", "FakeQuantize", "DynamicQuantizedLinear",
):
    setattr(nn, _name, getattr(quantization, _name))
    if _name not in nn.__all__:
        nn.__all__.append(_name)
nn.SyncBatchNorm = distributed_adv.SyncBatchNorm  # type: ignore[attr-defined]
if "SyncBatchNorm" not in nn.__all__:
    nn.__all__.append("SyncBatchNorm")

for _name in (*grid_metric_ops.__all__, "fake_quantize_per_tensor_affine", "fake_quantize_per_channel_affine"):
    _val = getattr(grid_metric_ops, _name, None) or getattr(quantization, _name)
    setattr(functional, _name, _val)
    if _name not in functional.__all__:
        functional.__all__.append(_name)
for _name in functional_longtail.__all__:
    setattr(functional, _name, getattr(functional_longtail, _name))
    if _name not in functional.__all__:
        functional.__all__.append(_name)

for _name in distributed_adv.__all__:
    setattr(distributed, _name, getattr(distributed_adv, _name))
    if _name not in distributed.__all__:
        distributed.__all__.append(_name)

for _mod in (optim_ext, schedulers_ext, optim_dropin, schedulers_dropin):
    for _name in _mod.__all__:
        setattr(optim, _name, getattr(_mod, _name))
        if _name not in optim.__all__:
            optim.__all__.append(_name)


def _make_submodule(full_name: str, **attrs: object) -> ModuleType:
    mod = ModuleType(full_name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[full_name] = mod
    return mod


for _pkg in (nn, optim, distributed, distributions):
    if not hasattr(_pkg, "__path__"):
        _pkg.__path__ = []  # type: ignore[attr-defined]

_tr_attrs = {k: getattr(distributions_transforms, k) for k in distributions_transforms.TRANSFORM_EXPORTS}
_tr_attrs.update({k: getattr(distributions_tails, k) for k in distributions_tails.TRANSFORM_TAIL_EXPORTS})
distributions.transforms = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributions.transforms", __all__=list(_tr_attrs.keys()), **_tr_attrs
)
_cn_attrs = {k: getattr(distributions_transforms, k) for k in distributions_transforms.CONSTRAINT_EXPORTS}
_cn_attrs.update({k: getattr(distributions_tails, k) for k in distributions_tails.CONSTRAINT_TAIL_EXPORTS})
distributions.constraints = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributions.constraints", __all__=list(_cn_attrs.keys()), **_cn_attrs
)
distributions.constraint_registry = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributions.constraint_registry",
    __all__=["biject_to", "transform_to"],
    biject_to=distributions_transforms.biject_to,
    transform_to=distributions_transforms.transform_to,
)
for _dname in ("transforms", "constraints", "constraint_registry"):
    if _dname not in distributions.__all__:
        distributions.__all__.append(_dname)

signal = _make_submodule("fire.signal", windows=signal_windows)
signal.__path__ = []  # type: ignore[attr-defined]
ao = _make_submodule("fire.ao", quantization=quantization)
ao.__path__ = []  # type: ignore[attr-defined]

distributed.checkpoint = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributed.checkpoint",
    save_sharded_checkpoint=distributed_adv.save_sharded_checkpoint,
    load_sharded_checkpoint=distributed_adv.load_sharded_checkpoint,
    consolidate_sharded_checkpoint=distributed_adv.consolidate_sharded_checkpoint,
)
distributed.fsdp = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributed.fsdp",
    ShardingStrategy=distributed_adv.ShardingStrategy,
    FullyShardedDataParallel=distributed_adv.FullyShardedDataParallel,
)
distributed.tensor = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributed.tensor",
    DeviceMesh=distributed_adv.DeviceMesh,
    Placement=distributed_adv.Placement,
    Shard=distributed_adv.Shard,
    Replicate=distributed_adv.Replicate,
    Partial=distributed_adv.Partial,
    DTensor=distributed_adv.DTensor,
    distribute_tensor=distributed_adv.distribute_tensor,
)
distributed.device_mesh = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributed.device_mesh",
    DeviceMesh=distributed_adv.DeviceMesh,
    init_device_mesh=distributed_moe.init_device_mesh,
)
distributed.pipelining = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributed.pipelining",
    PipelineStage=distributed_adv.PipelineStage,
    PipelineStepOutput=distributed_adv.PipelineStepOutput,
    ScheduleGPipe=distributed_adv.ScheduleGPipe,
    Schedule1F1B=distributed_adv.Schedule1F1B,
)
optim.lr_scheduler = _make_submodule(  # type: ignore[attr-defined]
    "fire.optim.lr_scheduler",
    StepLR=optim.StepLR,
    CosineAnnealingLR=optim.CosineAnnealingLR,
    LinearLR=optim.LinearLR,
    OneCycleLR=schedulers_ext.OneCycleLR,
    ReduceLROnPlateau=schedulers_ext.ReduceLROnPlateau,
    ExponentialLR=schedulers_ext.ExponentialLR,
    PolynomialLR=schedulers_ext.PolynomialLR,
    MultiStepLR=schedulers_ext.MultiStepLR,
    LambdaLR=schedulers_ext.LambdaLR,
    ConstantLR=schedulers_dropin.ConstantLR,
    MultiplicativeLR=schedulers_dropin.MultiplicativeLR,
    CosineAnnealingWarmRestarts=schedulers_dropin.CosineAnnealingWarmRestarts,
    CyclicLR=schedulers_dropin.CyclicLR,
    ChainedScheduler=schedulers_dropin.ChainedScheduler,
    SequentialLR=schedulers_dropin.SequentialLR,
)
optim.swa_utils = _make_submodule("fire.optim.swa_utils", AveragedModel=optim_ext.AveragedModel)  # type: ignore[attr-defined]
utils, _utils_data_mod = utils_data.register_utils_submodules(dlpack)

profiler = _make_submodule(
    "fire.profiler",
    ProfilerAction=profiler_export.ProfilerAction,
    schedule=profiler_export.schedule,
    ProfileSession=profiler_export.ProfileSession,
    profile=profiler_export.profile,
    record_function=profiler_export.record_function,
)
export = _make_submodule(
    "fire.export",
    Dim=profiler_export.Dim,
    DimConstraint=profiler_export.DimConstraint,
    TensorSpec=profiler_export.TensorSpec,
    ExportedProgram=profiler_export.ExportedProgram,
    export_program=profiler_export.export_program,
    load=profiler_export.ExportedProgram.load,
)
onnx = _make_submodule(
    "fire.onnx",
    export=profiler_export.export_onnx,
    export_onnx=profiler_export.export_onnx,
    export_onnx_file=profiler_export.export_onnx_file,
    inspect=profiler_export.inspect_onnx,
    inspect_onnx=profiler_export.inspect_onnx,
)

# Register all standard PyTorch drop-in submodules in `sys.modules`.
for _sub_name, _sub_mod in (
    ("fire.nn", nn), ("fire.nn.functional", functional), ("fire.nn.init", nn_init),
    ("fire.nn.utils", nn_utils_ext.nn_utils), ("fire.nn.utils.fusion", nn_utils_ext.nn_utils_fusion),
    ("fire.nn.utils.parametrize", nn_parametrize),
    ("fire.optim", optim), ("fire.optim.lr_scheduler", optim.lr_scheduler),
    ("fire.linalg", linalg), ("fire.fft", fft), ("fire.special", special),
    ("fire.distributions", distributions), ("fire.sparse", sparse), ("fire.masked", masked),
    ("fire.func", func), ("fire.autograd", autograd), ("fire.autograd.functional", autograd_ext.functional),
    ("fire.autograd.forward_ad", forward_ad),
    ("fire.amp", amp), ("fire.cuda", cuda), ("fire.rocm", rocm), ("fire.igpu", igpu),
    ("fire.backends", backends), ("fire.backends.cuda", backends.cuda),
    ("fire.backends.cudnn", backends.cudnn), ("fire.backends.mps", backends.mps),
    ("fire.utils", utils), ("fire.utils.data", _utils_data_mod),
    ("fire.utils.data.distributed", _utils_data_mod.distributed), ("fire.utils.dlpack", dlpack),
    ("fire.quantization", quantization), ("fire.signal.windows", signal_windows),
    ("fire.ao.quantization", quantization), ("fire.testing", testing), ("fire.gpu_async", gpu_async),
):
    sys.modules[_sub_name] = _sub_mod

# Export all PyTorch dtype constants/aliases last so builtin names (`float`, `int`, `bool`) stay clean above.
for _dt_name, _dt_val in types_surface.DTYPE_EXPORTS.items():
    setattr(_this_mod, _dt_name, _dt_val)

__version__ = "0.2.0b6"

__all__ = [
    "__version__", "FireError", "Generator", "Tensor", "Parameter", "Buffer",
    "dtype", "device", "Size",
    "Graph", "GraphBuilder", "CompiledGraph", "CompiledTrainingGraph", "TracedTensor",
    "GradScaler", "autocast", "is_autocast_enabled", "TensorDataset", "DataLoader", "TokenBatchLoader",
    "RemovableHandle", "Function", "FunctionCtx", "grad", "register_hook",
    "FInfo", "IInfo", "finfo", "iinfo", "promote_types",
    "scaled_mm", "_scaled_mm", "scaled_grouped_mm", "_scaled_grouped_mm",
    "Float8Linear", "Float8LinearConfig", "convert_to_float8_training",
    "tensor", "empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like", "full", "full_like",
    "arange", "linspace", "rand", "randn", "randint", "bernoulli",
    "from_bytes", "from_torch", "from_numpy", "from_dlpack", "to_dlpack",
    "amp", "ao", "autograd", "autograd_ext", "autograd_fn", "backends", "compile", "compile_ext",
    "cuda", "data", "device_backends", "distributed", "distributed_adv", "distributed_moe",
    "distributions", "distributions_ext", "distributions_tails", "distributions_transforms",
    "dlpack", "export", "F", "fft", "foreach", "forward_ad", "fp8", "func", "functional",
    "functional_longtail", "functional_spatial", "gpu_async", "grid_metric_ops",
    "igpu", "linalg", "linalg_dropin", "masked", "memory", "nn", "nn_adv_layers", "nn_dropin",
    "nn_init", "nn_lazy_pad", "nn_longtail", "nn_losses_act", "nn_parametrize", "nn_rnn_prune",
    "nn_seq", "nn_utils_ext", "nn_vision", "onnx", "ops", "ops_algebra_surface", "ops_comp",
    "ops_ext", "ops_longtail", "ops_math_surface", "ops_stats_scatter", "optim", "optim_dropin",
    "optim_ext", "profiler", "profiler_export", "quantization", "rocm", "safetensors",
    "schedulers_dropin", "schedulers_ext", "serialization_state", "signal", "signal_windows",
    "sparse", "special", "testing", "types_surface", "utils", "utils_data", "utils_data_ext",
    "fake_quantize_per_tensor_affine", "fake_quantize_per_channel_affine",
    "affine_grid", "grid_sample", "cosine_similarity", "pairwise_distance",
    "triplet_margin_loss", "margin_ranking_loss", "hinge_embedding_loss",
    "poisson_nll_loss", "gaussian_nll_loss",
    "max_pool1d", "avg_pool1d", "adaptive_avg_pool1d", "adaptive_max_pool1d", "adaptive_max_pool2d",
    "max_pool3d", "avg_pool3d", "adaptive_avg_pool3d", "adaptive_max_pool3d", "max_unpool2d",
    "batch_norm3d", "instance_norm3d", "local_response_norm", "channel_shuffle", "bilinear",
    "no_grad", "enable_grad", "is_grad_enabled", "set_grad_enabled", "inference_mode", "is_inference_mode",
    "memory_stats", "reset_peak_memory", "empty_cache", "clear_kernel_cache", "synchronize",
    "execution_stats", "reset_execution_stats", "igpu_is_available", "cuda_is_available",
    "cuda_device_count", "cuda_kernel_names", "rocm_is_available", "rocm_device_count",
    "rocm_kernel_names", "rocm_driver_version", "device_name",
    "add", "sub", "mul", "div", "maximum", "minimum", "neg", "abs", "exp", "log", "sqrt", "rsqrt",
    "silu", "gelu", "relu", "tanh", "sigmoid", "sin", "cos", "square", "reciprocal", "clamp",
    "asin", "arcsin", "acos", "arccos", "atan", "arctan", "sinh", "cosh",
    "erf", "erfc", "expm1", "log1p", "floor", "ceil", "round", "trunc", "sign",
    "atan2", "arctan2", "fmod", "remainder", "lerp", "nan_to_num",
    "cumsum", "cumprod", "roll", "flip", "repeat", "tile", "unbind",
    "movedim", "moveaxis", "diag", "diagonal", "trace", "einsum", "kron",
    "complex", "polar", "view_as_real", "view_as_complex", "real", "imag", "conj", "angle",
    "stft", "istft", "hann_window", "hamming_window", "blackman_window", "bartlett_window",
    "kaiser_window",
    "lgamma", "digamma", "polygamma", "multigammaln", "erfinv", "logit", "expit", "exp2", "erfcx",
    "sinc", "i0", "xlogy", "xlog1py", "gammainc", "gammaincc", "zeta",
    "cdist", "tensordot", "einsum_path", "searchsorted", "bucketize", "histc", "histogram", "isin",
    "meshgrid", "cartesian_prod", "block_diag", "vander",
    "cummax", "cummin", "logcumsumexp", "diff", "trapezoid", "cumulative_trapezoid",
    "hypot", "copysign", "nextafter", "heaviside", "frexp", "ldexp",
    "gcd", "lcm", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
    "bitwise_left_shift", "bitwise_right_shift",
    "hstack", "vstack", "row_stack", "dstack", "column_stack",
    "tensor_split", "rot90", "broadcast_tensors",
    "gumbel_softmax", "sparse_coo_tensor", "sparse_csr_tensor", "nested_tensor",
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
    "geqrf", "ormqr", "cholesky_solve", "svd_lowrank", "pca_lowrank", "lobpcg",
    "sparse_csc_tensor", "spdiags",
    *types_surface.DTYPE_EXPORTS.keys(),
]
for _mod in (serialization_state, ops_stats_scatter, ops_math_surface, ops_algebra_surface, ops_longtail):
    for _name in _mod.__all__:
        if _name not in __all__:
            __all__.append(_name)

from . import _wave14_attach as _w14_attach
_w14_attach.attach_all_wave14(_this_mod, Tensor)
from . import _dropin_nanochat as _dropin_nc
_dropin_nc.attach_nanochat_dropin(_this_mod, Tensor)
