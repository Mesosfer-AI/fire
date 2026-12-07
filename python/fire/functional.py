"""PyTorch-compatible `fire.nn.functional` (`F`) losses, activations, padding, and spatial ops."""

from __future__ import annotations

from ctypes import byref, c_uint64
from typing import Callable, Sequence

from . import _ffi, _ffi_dropin, _ffi_med, grid_metric_ops, memory, ops, ops_stats_scatter, serialization_state
from .functional_spatial import (
    adaptive_avg_pool2d, batch_norm1d, conv3d, conv_transpose1d, conv_transpose2d, conv_transpose3d,
    embedding_bag, fold, instance_norm, interpolate, pixel_shuffle, pixel_unshuffle, unfold,
)
from .functional_longtail import (
    adaptive_max_pool1d, adaptive_max_pool1d_with_indices, adaptive_max_pool2d, adaptive_max_pool2d_with_indices,
    adaptive_max_pool3d, adaptive_max_pool3d_with_indices, feature_alpha_dropout, grouped_mm, hardshrink,
    linear_cross_entropy, max_pool1d, max_pool1d_with_indices, max_pool2d, max_pool2d_with_indices,
    max_pool3d, max_pool3d_with_indices, scaled_grouped_mm,
)
from .ops import (
    avg_pool2d, batch_norm2d, conv1d, conv2d, embedding, gelu, group_norm, layer_norm, log_softmax,
    one_hot, relu, rms_norm, scaled_dot_product_attention, sigmoid, silu, softmax, tanh,
)
from .ops_stats_scatter import pdist
from .tensor import Generator, Tensor


# ============================================================================
# Loss Functions
# ============================================================================

def mse_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_loss_mse(input.handle, target.handle, _ffi_med.parse_loss_reduction(reduction)))

def l1_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_loss_l1(input.handle, target.handle, _ffi_med.parse_loss_reduction(reduction)))

def smooth_l1_loss(input: Tensor, target: Tensor, reduction: str = "mean", beta: float = 1.0) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_loss_smooth_l1(input.handle, target.handle, float(beta), _ffi_med.parse_loss_reduction(reduction)))

def huber_loss(input: Tensor, target: Tensor, reduction: str = "mean", delta: float = 1.0) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_loss_huber(input.handle, target.handle, float(delta), _ffi_med.parse_loss_reduction(reduction)))


def binary_cross_entropy_with_logits(
    input: Tensor,
    target: Tensor,
    weight: Tensor | None = None,
    reduction: str = "mean",
    pos_weight: Tensor | None = None,
) -> Tensor:
    wh = 0 if weight is None else weight.handle
    pwh = 0 if pos_weight is None else pos_weight.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_bce_with_logits(
            input.handle, target.handle, wh, pwh, _ffi_med.parse_loss_reduction(reduction)
        )
    )


def binary_cross_entropy(
    input: Tensor,
    target: Tensor,
    weight: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    wh = 0 if weight is None else weight.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_bce(
            input.handle, target.handle, wh, _ffi_med.parse_loss_reduction(reduction)
        )
    )


def cross_entropy(
    logits: Tensor, target: Tensor, weight: Tensor | None = None, *,
    ignore_index: int = -100, reduction: str = "mean", label_smoothing: float = 0.0,
) -> Tensor:
    if weight is not None:
        return Tensor._from_handle(_ffi.get_lib().fire_nn_cross_entropy_weighted(
            logits.handle, target.handle, weight.handle, int(ignore_index), _ffi.parse_reduction(reduction), float(label_smoothing),
        ))
    return ops.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction, label_smoothing=label_smoothing)


def nll_loss(
    input: Tensor,
    target: Tensor,
    weight: Tensor | None = None,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> Tensor:
    wh = 0 if weight is None else weight.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_nll(
            input.handle, target.handle, wh, int(ignore_index), _ffi_med.parse_loss_reduction(reduction)
        )
    )


def kl_div(
    input: Tensor, target: Tensor, reduction: str = "mean", log_target: bool = False
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_kl_div(
            input.handle, target.handle, _ffi_med.parse_loss_reduction(reduction), int(bool(log_target))
        )
    )


def cosine_embedding_loss(
    input1: Tensor,
    input2: Tensor,
    target: Tensor,
    margin: float = 0.0,
    reduction: str = "mean",
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_cosine_embedding(
            input1.handle, input2.handle, target.handle, float(margin), _ffi_med.parse_loss_reduction(reduction)
        )
    )


def _as_length_list(lengths: Sequence[int] | Tensor, name: str) -> list[int]:
    vals = lengths.tolist() if isinstance(lengths, Tensor) else list(lengths)
    if isinstance(vals, int):
        vals = [vals]
    out = [int(v) for v in vals]
    if any(v < 0 for v in out):
        raise _ffi.FireError(f"ctc_loss {name} must be non-negative", code="INVALID_ARGUMENT")
    return out


def ctc_loss(
    log_probs: Tensor,
    targets: Tensor,
    input_lengths: Sequence[int] | Tensor,
    target_lengths: Sequence[int] | Tensor,
    blank: int = 0,
    reduction: str = "mean",
    zero_infinity: bool = False,
) -> Tensor:
    in_lens = _as_length_list(input_lengths, "input_lengths")
    tgt_lens = _as_length_list(target_lengths, "target_lengths")
    if len(in_lens) != len(tgt_lens):
        raise _ffi.FireError(
            f"ctc_loss input_lengths ({len(in_lens)}) and target_lengths ({len(tgt_lens)}) length mismatch",
            code="INVALID_ARGUMENT",
        )
    in_arr, batch_len = _ffi.shape_array(in_lens)
    tgt_arr, _ = _ffi.shape_array(tgt_lens)
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_ctc(
            log_probs.handle, targets.handle, in_arr, tgt_arr, batch_len,
            int(blank), _ffi_med.parse_loss_reduction(reduction), int(bool(zero_infinity)),
        )
    )


# ============================================================================
# Extended Activations & Non-Constant Padding
# ============================================================================

def _ext_act(name: str, x: Tensor, p0: float = 0.0, p1: float = 0.0) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_ext_activation(_ffi_med.EXT_ACT_OP_CODES[name], x.handle, float(p0), float(p1))
    )


def _dropin_act(
    name: str, x: Tensor, p1: float = 0.0, p2: float = 0.0, dim: int = 0,
    training: bool = False, generator: Generator | None = None,
) -> Tensor:
    gh = 0 if generator is None else generator.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_nn_dropin_act(
            _ffi_dropin.NN_DROPIN_ACT_CODES[name], x.handle, float(p1), float(p2), int(dim), int(bool(training)), gh
        )
    )


def leaky_relu(input: Tensor, negative_slope: float = 0.01) -> Tensor: return _ext_act("leaky_relu", input, negative_slope)
def elu(input: Tensor, alpha: float = 1.0) -> Tensor: return _ext_act("elu", input, alpha)
def selu(input: Tensor) -> Tensor: return _ext_act("selu", input)
def celu(input: Tensor, alpha: float = 1.0) -> Tensor: return _ext_act("celu", input, alpha)
def mish(input: Tensor) -> Tensor: return _ext_act("mish", input)
def hardswish(input: Tensor) -> Tensor: return _ext_act("hardswish", input)
def hardsigmoid(input: Tensor) -> Tensor: return _ext_act("hardsigmoid", input)
def hardtanh(input: Tensor, min_val: float = -1.0, max_val: float = 1.0) -> Tensor: return _ext_act("hardtanh", input, min_val, max_val)
def softplus(input: Tensor, beta: float = 1.0, threshold: float = 20.0) -> Tensor: return _ext_act("softplus", input, beta, threshold)
def softsign(input: Tensor) -> Tensor: return _ext_act("softsign", input)
def logsigmoid(input: Tensor) -> Tensor: return _ext_act("logsigmoid", input)
def prelu(input: Tensor, weight: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_prelu(input.handle, weight.handle))
def glu(input: Tensor, dim: int = -1) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_tensor_glu(input.handle, int(dim)))
def relu6(input: Tensor, inplace: bool = False) -> Tensor: return _dropin_act("relu6", input)
def rrelu(input: Tensor, lower: float = 1.0 / 8.0, upper: float = 1.0 / 3.0, training: bool = False, inplace: bool = False, *, generator: Generator | None = None) -> Tensor:
    return _dropin_act("rrelu", input, lower, upper, 0, training, generator)
def softshrink(input: Tensor, lambd: float = 0.5) -> Tensor: return _dropin_act("softshrink", input, lambd)
def tanhshrink(input: Tensor) -> Tensor: return _dropin_act("tanhshrink", input)
def threshold(input: Tensor, threshold: float, value: float, inplace: bool = False) -> Tensor:
    return _dropin_act("threshold", input, threshold, value)
def softmin(input: Tensor, dim: int | None = None) -> Tensor:
    d = (0 if input.ndim in (0, 1, 3) else 1) if dim is None else int(dim)
    return _dropin_act("softmin", input, dim=d)


def linear(input: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Applies linear transformation `input @ weight.T + bias` matching `torch.nn.functional.linear`."""
    out = input.matmul(weight.transpose(-2, -1))
    return out if bias is None else out + bias


def dropout(
    input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False, *, generator: Generator | None = None
) -> Tensor:
    """Inverted elementwise dropout matching `torch.nn.functional.dropout`."""
    if p < 0.0 or p > 1.0:
        raise _ffi.FireError(f"dropout probability must be in [0, 1], got {p}", code="INVALID_ARGUMENT")
    if not training or p == 0.0:
        return input
    if p == 1.0:
        return input * 0.0
    with memory.no_grad():
        keep = serialization_state.rand_like(input, dtype="f32", generator=generator) >= float(p)
        mask = keep.to(dtype=input.dtype) * (1.0 / (1.0 - float(p)))
    return input * mask


def dropout1d(input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False, *, generator: Generator | None = None) -> Tensor:
    return _dropin_act("dropout1d", input, p, training=training, generator=generator)
def dropout2d(input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False, *, generator: Generator | None = None) -> Tensor:
    return _dropin_act("dropout2d", input, p, training=training, generator=generator)
def dropout3d(input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False, *, generator: Generator | None = None) -> Tensor:
    return _dropin_act("dropout3d", input, p, training=training, generator=generator)
def alpha_dropout(input: Tensor, p: float = 0.5, training: bool = False, inplace: bool = False, *, generator: Generator | None = None) -> Tensor:
    return _dropin_act("alpha_dropout", input, p, training=training, generator=generator)


def batch_norm(
    input: Tensor,
    running_mean: Tensor | None,
    running_var: Tensor | None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    """Dispatches 1D/2D/3D batch normalization by input rank matching `torch.nn.functional.batch_norm`."""
    if input.ndim in (2, 3):
        return batch_norm1d(input, running_mean, running_var, weight, bias, training, momentum, eps)
    if input.ndim == 4:
        return batch_norm2d(input, running_mean, running_var, weight, bias, training, momentum, eps)
    if input.ndim == 5:
        return grid_metric_ops.batch_norm3d(input, running_mean, running_var, weight, bias, training, momentum, eps)
    raise _ffi.FireError(f"batch_norm expects rank 2..5 input, got shape {input.shape}", code="SHAPE_MISMATCH")


def normalize(input: Tensor, p: float = 2.0, dim: int = 1, eps: float = 1e-12) -> Tensor:
    """Performs `L_p` normalization along `dim` matching `torch.nn.functional.normalize`."""
    return _dropin_act("normalize", input, p, eps, dim)


def _ntuple(v: int | Sequence[int], n: int, name: str) -> list[int]:
    if isinstance(v, int) and not isinstance(v, bool):
        return [int(v)] * n
    seq = [int(x) for x in v]
    if len(seq) != n:
        raise _ffi.FireError(f"{name} must be an int or {n}-tuple, got {v}", code="INVALID_ARGUMENT")
    return seq


def _lp_pool(ndim: int, x: Tensor, norm_type: float, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None, ceil_mode: bool) -> Tensor:
    k_arr, _ = _ffi.shape_array(_ntuple(kernel_size, ndim, "kernel_size"))
    s_arr, has_s = (_ffi.shape_array(_ntuple(stride, ndim, "stride"))[0], 1) if stride is not None else (None, 0)
    return Tensor._from_handle(_ffi.get_lib().fire_nn_lp_pool(ndim, x.handle, float(norm_type), k_arr, s_arr, has_s, int(bool(ceil_mode))))


def lp_pool1d(input: Tensor, norm_type: float, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None, ceil_mode: bool = False) -> Tensor:
    return _lp_pool(1, input, norm_type, kernel_size, stride, ceil_mode)
def lp_pool2d(input: Tensor, norm_type: float, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None, ceil_mode: bool = False) -> Tensor:
    return _lp_pool(2, input, norm_type, kernel_size, stride, ceil_mode)
def lp_pool3d(input: Tensor, norm_type: float, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None, ceil_mode: bool = False) -> Tensor:
    return _lp_pool(3, input, norm_type, kernel_size, stride, ceil_mode)


def _frac_max_pool(
    ndim: int, x: Tensor, kernel_size: int | Sequence[int],
    output_size: int | Sequence[int] | None, output_ratio: float | Sequence[float] | None,
    return_indices: bool, _random_samples: Tensor | None,
) -> Tensor | tuple[Tensor, Tensor]:
    if x.ndim < ndim:
        raise _ffi.FireError(f"fractional_max_pool{ndim}d expects rank >= {ndim}, got shape {x.shape}", code="SHAPE_MISMATCH")
    if output_size is not None:
        out_sz = _ntuple(output_size, ndim, "output_size")
    elif output_ratio is not None:
        ratios = [float(output_ratio)] * ndim if isinstance(output_ratio, (int, float)) else [float(r) for r in output_ratio]
        if len(ratios) != ndim:
            raise _ffi.FireError(f"output_ratio must have length {ndim}", code="INVALID_ARGUMENT")
        out_sz = [max(1, int(x.shape[-ndim + i] * ratios[i])) for i in range(ndim)]
    else:
        raise _ffi.FireError("fractional_max_pool requires 'output_size' or 'output_ratio'", code="INVALID_ARGUMENT")
    k_arr, _ = _ffi.shape_array(_ntuple(kernel_size, ndim, "kernel_size"))
    o_arr, _ = _ffi.shape_array(out_sz)
    rsh = 0 if _random_samples is None else _random_samples.handle
    if return_indices:
        idx_h = c_uint64(0)
        h = _ffi.check_handle(_ffi.get_lib().fire_nn_fractional_max_pool(ndim, x.handle, k_arr, o_arr, rsh, byref(idx_h)))
        return (Tensor(h), Tensor(int(idx_h.value)))
    return Tensor._from_handle(_ffi.get_lib().fire_nn_fractional_max_pool(ndim, x.handle, k_arr, o_arr, rsh, None))


def fractional_max_pool2d(
    input: Tensor, kernel_size: int | Sequence[int], output_size: int | Sequence[int] | None = None,
    output_ratio: float | Sequence[float] | None = None, return_indices: bool = False, _random_samples: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    return _frac_max_pool(2, input, kernel_size, output_size, output_ratio, return_indices, _random_samples)


def fractional_max_pool3d(
    input: Tensor, kernel_size: int | Sequence[int], output_size: int | Sequence[int] | None = None,
    output_ratio: float | Sequence[float] | None = None, return_indices: bool = False, _random_samples: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    return _frac_max_pool(3, input, kernel_size, output_size, output_ratio, return_indices, _random_samples)


def _max_unpool(
    ndim: int, x: Tensor, indices: Tensor, kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None, padding: int | Sequence[int], output_size: Sequence[int] | None,
) -> Tensor:
    k_arr, _ = _ffi.shape_array(_ntuple(kernel_size, ndim, "kernel_size"))
    s_arr = _ffi.shape_array(_ntuple(stride, ndim, "stride"))[0] if stride is not None else None
    p_arr, _ = _ffi.shape_array(_ntuple(padding, ndim, "padding"))
    if output_size is not None:
        raw_os = [_ffi.check_size_t(v, "output_size") for v in output_size]
        if len(raw_os) not in (ndim, ndim + 1, ndim + 2):
            raise _ffi.FireError(f"max_unpool{ndim}d invalid output_size {raw_os}", code="INVALID_ARGUMENT")
        o_arr, os_len = _ffi.shape_array(raw_os[-ndim:])
    else:
        o_arr, os_len = None, 0
    return Tensor._from_handle(_ffi.get_lib().fire_nn_max_unpool_nd(ndim, x.handle, indices.handle, k_arr, s_arr, p_arr, o_arr, os_len))


def max_unpool1d(input: Tensor, indices: Tensor, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None, padding: int | Sequence[int] = 0, output_size: Sequence[int] | None = None) -> Tensor:
    return _max_unpool(1, input, indices, kernel_size, stride, padding, output_size)
def max_unpool3d(input: Tensor, indices: Tensor, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None, padding: int | Sequence[int] = 0, output_size: Sequence[int] | None = None) -> Tensor:
    return _max_unpool(3, input, indices, kernel_size, stride, padding, output_size)


def soft_margin_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_nn_margin_loss(0, input.handle, target.handle, 0, 1, 1.0, _ffi_med.parse_loss_reduction(reduction)))
def multi_margin_loss(input: Tensor, target: Tensor, p: int = 1, margin: float = 1.0, weight: Tensor | None = None, reduction: str = "mean") -> Tensor:
    wh = 0 if weight is None else weight.handle
    return Tensor._from_handle(_ffi.get_lib().fire_nn_margin_loss(1, input.handle, target.handle, wh, _ffi.check_size_t(p, "p"), float(margin), _ffi_med.parse_loss_reduction(reduction)))
def multilabel_margin_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_nn_margin_loss(2, input.handle, target.handle, 0, 1, 1.0, _ffi_med.parse_loss_reduction(reduction)))
def multilabel_soft_margin_loss(input: Tensor, target: Tensor, weight: Tensor | None = None, reduction: str = "mean") -> Tensor:
    wh = 0 if weight is None else weight.handle
    return Tensor._from_handle(_ffi.get_lib().fire_nn_margin_loss(3, input.handle, target.handle, wh, 1, 1.0, _ffi_med.parse_loss_reduction(reduction)))


def triplet_margin_with_distance_loss(
    anchor: Tensor, positive: Tensor, negative: Tensor, *,
    distance_function: Callable[[Tensor, Tensor], Tensor] | None = None,
    margin: float = 1.0, swap: bool = False, reduction: str = "mean",
) -> Tensor:
    """Triplet margin loss with custom differentiable `distance_function`."""
    dist_fn = distance_function if distance_function is not None else (lambda a, b: grid_metric_ops.pairwise_distance(a, b, p=2.0, eps=1e-6))
    d_pos, d_neg = dist_fn(anchor, positive), dist_fn(anchor, negative)
    if swap:
        d_neg = ops.minimum(d_neg, dist_fn(positive, negative))
    losses = (d_pos - d_neg + float(margin)).clamp(min=0.0)
    red = reduction.strip().lower()
    if red == "none":
        return losses
    if red == "mean":
        return losses.mean()
    if red == "sum":
        return losses.sum()
    raise _ffi.FireError(f"Invalid reduction '{reduction}'", code="INVALID_ARGUMENT")


def pad(
    input: Tensor,
    pad: Sequence[int],
    mode: str = "constant",
    value: float | None = None,
) -> Tensor:
    key = mode.strip().lower()
    if key not in _ffi_med.PAD_MODE_CODES:
        raise _ffi.FireError(f"Unsupported pad mode '{mode}'", code="INVALID_ARGUMENT")
    pad_list = [int(p) for p in pad]
    arr, n = _ffi.signed_shape_array(pad_list)
    val = 0.0 if value is None else float(value)
    if n == 6 and input.ndim in (4, 5):
        return Tensor._from_handle(_ffi.get_lib().fire_nn_pad3d_mode(input.handle, arr, key.encode("utf-8"), val))
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_pad_mode(input.handle, arr, n, _ffi_med.PAD_MODE_CODES[key], val)
    )


__all__ = [
    "mse_loss", "l1_loss", "smooth_l1_loss", "huber_loss",
    "binary_cross_entropy_with_logits", "binary_cross_entropy",
    "nll_loss", "kl_div", "cosine_embedding_loss", "ctc_loss",
    "soft_margin_loss", "multi_margin_loss", "multilabel_margin_loss",
    "multilabel_soft_margin_loss", "triplet_margin_with_distance_loss",
    "leaky_relu", "elu", "selu", "celu", "mish", "hardswish", "hardsigmoid",
    "hardtanh", "softplus", "softsign", "logsigmoid", "prelu", "glu",
    "relu6", "rrelu", "hardshrink", "softshrink", "tanhshrink", "threshold", "softmin",
    "linear", "grouped_mm", "scaled_grouped_mm", "linear_cross_entropy",
    "dropout", "dropout1d", "dropout2d", "dropout3d", "alpha_dropout", "feature_alpha_dropout",
    "batch_norm", "normalize", "pad", "pdist",
    "lp_pool1d", "lp_pool2d", "lp_pool3d", "fractional_max_pool2d", "fractional_max_pool3d",
    "max_pool1d", "max_pool2d", "max_pool3d", "max_pool1d_with_indices", "max_pool2d_with_indices", "max_pool3d_with_indices",
    "adaptive_max_pool1d", "adaptive_max_pool2d", "adaptive_max_pool3d",
    "adaptive_max_pool1d_with_indices", "adaptive_max_pool2d_with_indices", "adaptive_max_pool3d_with_indices",
    "max_unpool1d", "max_unpool3d",
    "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "adaptive_avg_pool2d", "interpolate",
    "unfold", "fold", "pixel_shuffle", "pixel_unshuffle",
    "batch_norm1d", "instance_norm", "embedding_bag",
    "relu", "gelu", "silu", "sigmoid", "tanh", "softmax", "log_softmax", "cross_entropy",
    "conv1d", "conv2d", "avg_pool2d", "layer_norm", "rms_norm",
    "batch_norm2d", "group_norm", "embedding", "scaled_dot_product_attention", "one_hot",
]
