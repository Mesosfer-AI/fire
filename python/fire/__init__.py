"""Fire: Fast-compiling, memory-efficient deep learning framework in Rust with Python bindings."""

from __future__ import annotations

import sys
from types import ModuleType

from . import (
    _func_dual, _tensor_comp, _tensor_dropin, _tensor_ext, amp, autograd_fn, compile, data,
    distributed, distributed_adv, distributions, distributions_ext, distributions_transforms,
    dlpack, factories, fft, foreach, fp8, func, functional, functional_spatial, grid_metric_ops,
    linalg, linalg_dropin, masked, memory, nn, nn_adv_layers, nn_dropin, nn_lazy_pad,
    nn_losses_act, nn_rnn_prune, nn_seq, nn_vision, ops, ops_comp, ops_ext, ops_stats_scatter,
    optim, optim_dropin, optim_ext, profiler_export, quantization, safetensors,
    schedulers_dropin, schedulers_ext, serialization_state, signal_windows, sparse, special,
)
from ._ffi import FireError
from .amp import GradScaler, autocast, is_autocast_enabled
from .autograd_fn import Function, FunctionCtx, RemovableHandle, grad, register_hook
from .compile import CompiledGraph, CompiledTrainingGraph, Graph
from .data import DataLoader, TensorDataset, TokenBatchLoader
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
    convert_to_float8_training, finfo, float8_e4m3fn, float8_e5m2, iinfo, scaled_mm,
)
from .functional import pad
from .grid_metric_ops import (
    adaptive_avg_pool1d, adaptive_avg_pool3d, adaptive_max_pool1d, adaptive_max_pool3d,
    affine_grid, avg_pool1d, avg_pool3d, batch_norm3d, bilinear, channel_shuffle,
    cosine_similarity, gaussian_nll_loss, grid_sample, hinge_embedding_loss, instance_norm3d,
    local_response_norm, margin_ranking_loss, max_pool1d, max_pool3d, max_unpool2d,
    pairwise_distance, poisson_nll_loss, triplet_margin_loss,
)
from .linalg import cholesky_solve, geqrf, kron, lobpcg, ormqr, pca_lowrank, svd_lowrank
from .quantization import fake_quantize_per_channel_affine, fake_quantize_per_tensor_affine
from .memory import (
    clear_kernel_cache, cuda_kernel_names, device_name, empty_cache, execution_stats,
    igpu_is_available, is_grad_enabled, memory_stats, no_grad, reset_execution_stats,
    reset_peak_memory, rocm_driver_version, rocm_kernel_names, set_grad_enabled, synchronize,
)
from .ops_comp import (
    bitwise_and, bitwise_left_shift, bitwise_not, bitwise_or, bitwise_right_shift, bitwise_xor,
    block_diag, broadcast_tensors, bucketize, cartesian_prod, cdist, column_stack, copysign,
    cummax, cummin, cumulative_trapezoid, diff, dstack, einsum_path, frexp, gcd, heaviside,
    histc, histogram, hstack, hypot, isin, lcm, ldexp, logcumsumexp, meshgrid, nextafter, rot90,
    row_stack, searchsorted, tensor_split, tensordot, trapezoid, vander, vstack,
)
from .signal_windows import kaiser_window
from .special import (
    digamma, erfcx, erfinv, exp2, expit, gammainc, gammaincc, i0, lgamma, logit, multigammaln,
    polygamma, sinc, xlog1py, xlogy, zeta,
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
    moveaxis, movedim, mul, multinomial, nan_to_num, ne, neg, nonzero, one_hot, outer, pow,
    reciprocal, relu, remainder, repeat, repeat_interleave, rms_norm, rocm_device_count,
    rocm_is_available, roll, round, rsqrt, scaled_dot_product_attention, scatter, scatter_add,
    sdpa, sigmoid, sign, silu, sin, sinh, softmax, sort, split, sqrt, square, stack, sub, sum,
    take_along_dim, tanh, tile, topk, trace, tril, triu, trunc, unbind, unique, var,
    vector_norm, where,
)
from .sparse import nested_tensor, spdiags, sparse_coo_tensor, sparse_csc_tensor, sparse_csr_tensor
from .tensor import (
    Generator, Tensor, arange, bernoulli, empty, empty_like, from_bytes, from_torch, full,
    full_like, linspace, ones, ones_like, rand, randint, randn, zeros, zeros_like,
)

# Install Wave 8 Complex64/Complex128 interop, Wave 9 DualTensor / packed RNN, Wave 10 & Wave 11 Tensor methods.
_tensor_ext.install_wave8_tensor_interop()
_tensor_comp.install_wave10_tensor_methods()
_tensor_dropin.install_wave11_tensor_methods()
_func_dual.install_dual_dispatch(sys.modules[__name__])
nn_rnn_prune.install_packed_rnn_dispatch()
tensor = factories.tensor

# Re-export Wave 11 serialization, runtime state, factories, predicates, stats, scatter & BLAS top-level symbols.
_this_mod = sys.modules[__name__]
for _mod in (serialization_state, ops_stats_scatter):
    for _name in _mod.__all__:
        setattr(_this_mod, _name, getattr(_mod, _name))

# Dtype aliases
complex64: str = "c64"
complex128: str = "c128"
F = functional

# Attach PyTorch-compatible sub-namespaces, Wave 7 FP8 & Wave 8 nn/optim exports.
nn.Float8Linear = Float8Linear  # type: ignore[attr-defined]
nn.Float8LinearConfig = Float8LinearConfig  # type: ignore[attr-defined]
nn.convert_to_float8_training = convert_to_float8_training  # type: ignore[attr-defined]
nn.functional = functional  # type: ignore[attr-defined]
nn.F = functional  # type: ignore[attr-defined]
for _mod in (nn_losses_act, nn_vision, nn_seq, nn_adv_layers, nn_dropin, nn_lazy_pad):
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


if not hasattr(nn, "__path__"):
    nn.__path__ = []  # type: ignore[attr-defined]
if not hasattr(optim, "__path__"):
    optim.__path__ = []  # type: ignore[attr-defined]
if not hasattr(distributed, "__path__"):
    distributed.__path__ = []  # type: ignore[attr-defined]
if not hasattr(distributions, "__path__"):
    distributions.__path__ = []  # type: ignore[attr-defined]
distributions.transforms = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributions.transforms",
    __all__=list(distributions_transforms.TRANSFORM_EXPORTS),
    **{k: getattr(distributions_transforms, k) for k in distributions_transforms.TRANSFORM_EXPORTS},
)
distributions.constraints = _make_submodule(  # type: ignore[attr-defined]
    "fire.distributions.constraints",
    __all__=list(distributions_transforms.CONSTRAINT_EXPORTS),
    **{k: getattr(distributions_transforms, k) for k in distributions_transforms.CONSTRAINT_EXPORTS},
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
sys.modules["fire.nn.functional"] = functional
sys.modules["fire.func"] = func
sys.modules["fire.quantization"] = quantization
sys.modules["fire.special"] = special
sys.modules["fire.masked"] = masked
signal = _make_submodule("fire.signal", windows=signal_windows)
signal.__path__ = []  # type: ignore[attr-defined]
sys.modules["fire.signal.windows"] = signal_windows
ao = _make_submodule("fire.ao", quantization=quantization)
ao.__path__ = []  # type: ignore[attr-defined]
sys.modules["fire.ao.quantization"] = quantization

_nn_utils_rnn = _make_submodule(
    "fire.nn.utils.rnn",
    PackedSequence=nn_rnn_prune.PackedSequence,
    pad_sequence=nn_rnn_prune.pad_sequence,
    pack_padded_sequence=nn_rnn_prune.pack_padded_sequence,
    pad_packed_sequence=nn_rnn_prune.pad_packed_sequence,
    rnn_forward_packed=nn_rnn_prune.rnn_forward_packed,
    lstm_forward_packed=nn_rnn_prune.lstm_forward_packed,
    gru_forward_packed=nn_rnn_prune.gru_forward_packed,
)
_nn_utils_prune = _make_submodule(
    "fire.nn.utils.prune",
    PruningState=nn_rnn_prune.PruningState,
    l1_unstructured=nn_rnn_prune.l1_unstructured,
    ln_structured=nn_rnn_prune.ln_structured,
    random_unstructured=nn_rnn_prune.random_unstructured,
    remove=nn_rnn_prune.remove,
    remove_prune=nn_rnn_prune.remove_prune,
)
nn.utils = _make_submodule(  # type: ignore[attr-defined]
    "fire.nn.utils",
    clip_grad_norm_=optim.clip_grad_norm_,
    clip_grad_value_=optim_ext.clip_grad_value_,
    weight_norm=nn_vision.weight_norm,
    spectral_norm=nn_vision.spectral_norm,
    rnn=_nn_utils_rnn,
    prune=_nn_utils_prune,
)
nn.utils.__path__ = []  # type: ignore[attr-defined]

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
optim.swa_utils = _make_submodule(  # type: ignore[attr-defined]
    "fire.optim.swa_utils",
    AveragedModel=optim_ext.AveragedModel,
)

autograd = _make_submodule("fire.autograd", Function=Function, FunctionCtx=FunctionCtx, grad=grad)
utils = _make_submodule("fire.utils", dlpack=dlpack)
utils.__path__ = []  # type: ignore[attr-defined]
sys.modules["fire.utils.dlpack"] = dlpack
profiler = _make_submodule(
    "fire.profiler",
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

__version__ = "0.2.0"

__all__ = [
    "__version__", "FireError", "Generator", "Tensor", "Graph", "CompiledGraph", "CompiledTrainingGraph",
    "GradScaler", "autocast", "is_autocast_enabled", "TensorDataset", "DataLoader", "TokenBatchLoader",
    "RemovableHandle", "Function", "FunctionCtx", "grad", "register_hook",
    "float8_e4m3fn", "float8_e5m2", "complex64", "complex128", "FInfo", "IInfo", "finfo", "iinfo",
    "scaled_mm", "_scaled_mm", "Float8Linear", "Float8LinearConfig", "convert_to_float8_training",
    "tensor", "empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like", "full", "full_like",
    "arange", "linspace", "rand", "randn", "randint", "bernoulli",
    "from_bytes", "from_torch", "from_numpy", "from_dlpack", "to_dlpack",
    "amp", "ao", "autograd", "autograd_fn", "compile", "data", "distributed", "distributed_adv",
    "distributions", "dlpack", "export", "F", "fft", "foreach", "fp8", "func", "functional",
    "functional_spatial", "grid_metric_ops", "linalg", "masked", "memory", "nn", "nn_adv_layers",
    "nn_losses_act", "nn_rnn_prune", "nn_seq", "nn_vision", "onnx", "ops", "ops_comp", "ops_ext",
    "optim", "optim_ext", "profiler", "profiler_export", "quantization", "safetensors",
    "schedulers_ext", "signal", "signal_windows", "sparse", "special", "utils",
    "fake_quantize_per_tensor_affine", "fake_quantize_per_channel_affine",
    "affine_grid", "grid_sample", "cosine_similarity", "pairwise_distance",
    "triplet_margin_loss", "margin_ranking_loss", "hinge_embedding_loss",
    "poisson_nll_loss", "gaussian_nll_loss",
    "max_pool1d", "avg_pool1d", "adaptive_avg_pool1d", "adaptive_max_pool1d",
    "max_pool3d", "avg_pool3d", "adaptive_avg_pool3d", "adaptive_max_pool3d", "max_unpool2d",
    "batch_norm3d", "instance_norm3d", "local_response_norm", "channel_shuffle", "bilinear",
    "no_grad", "is_grad_enabled", "set_grad_enabled", "inference_mode", "is_inference_mode",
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
    "serialization_state", "ops_stats_scatter", "linalg_dropin", "nn_dropin", "nn_lazy_pad",
    "optim_dropin", "schedulers_dropin", "distributions_transforms", "distributions_ext",
]
for _mod in (serialization_state, ops_stats_scatter):
    for _name in _mod.__all__:
        if _name not in __all__:
            __all__.append(_name)
