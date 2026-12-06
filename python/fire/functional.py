"""PyTorch-compatible `fire.nn.functional` (`F`) losses, activations, padding, and spatial ops."""

from __future__ import annotations

from typing import Sequence

from . import _ffi, _ffi_med, ops
from .functional_spatial import (
    adaptive_avg_pool2d,
    adaptive_max_pool2d,
    batch_norm1d,
    conv3d,
    conv_transpose1d,
    conv_transpose2d,
    conv_transpose3d,
    embedding_bag,
    fold,
    instance_norm,
    interpolate,
    pixel_shuffle,
    pixel_unshuffle,
    unfold,
)
from .ops import (
    avg_pool2d,
    batch_norm2d,
    conv1d,
    conv2d,
    cross_entropy,
    embedding,
    gelu,
    group_norm,
    layer_norm,
    log_softmax,
    max_pool2d,
    one_hot,
    relu,
    rms_norm,
    scaled_dot_product_attention,
    sigmoid,
    silu,
    softmax,
    tanh,
)
from .tensor import Tensor


# ============================================================================
# Loss Functions
# ============================================================================

def mse_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_mse(input.handle, target.handle, _ffi_med.parse_loss_reduction(reduction))
    )


def l1_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_l1(input.handle, target.handle, _ffi_med.parse_loss_reduction(reduction))
    )


def smooth_l1_loss(
    input: Tensor, target: Tensor, reduction: str = "mean", beta: float = 1.0
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_smooth_l1(
            input.handle, target.handle, float(beta), _ffi_med.parse_loss_reduction(reduction)
        )
    )


def huber_loss(
    input: Tensor, target: Tensor, reduction: str = "mean", delta: float = 1.0
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_loss_huber(
            input.handle, target.handle, float(delta), _ffi_med.parse_loss_reduction(reduction)
        )
    )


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


def leaky_relu(input: Tensor, negative_slope: float = 0.01) -> Tensor:
    return _ext_act("leaky_relu", input, negative_slope)


def elu(input: Tensor, alpha: float = 1.0) -> Tensor:
    return _ext_act("elu", input, alpha)


def selu(input: Tensor) -> Tensor:
    return _ext_act("selu", input)


def celu(input: Tensor, alpha: float = 1.0) -> Tensor:
    return _ext_act("celu", input, alpha)


def mish(input: Tensor) -> Tensor:
    return _ext_act("mish", input)


def hardswish(input: Tensor) -> Tensor:
    return _ext_act("hardswish", input)


def hardsigmoid(input: Tensor) -> Tensor:
    return _ext_act("hardsigmoid", input)


def hardtanh(input: Tensor, min_val: float = -1.0, max_val: float = 1.0) -> Tensor:
    return _ext_act("hardtanh", input, min_val, max_val)


def softplus(input: Tensor, beta: float = 1.0, threshold: float = 20.0) -> Tensor:
    return _ext_act("softplus", input, beta, threshold)


def softsign(input: Tensor) -> Tensor:
    return _ext_act("softsign", input)


def logsigmoid(input: Tensor) -> Tensor:
    return _ext_act("logsigmoid", input)


def prelu(input: Tensor, weight: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_prelu(input.handle, weight.handle))


def glu(input: Tensor, dim: int = -1) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_glu(input.handle, int(dim)))


def pad(
    input: Tensor,
    pad: Sequence[int],
    mode: str = "constant",
    value: float | None = None,
) -> Tensor:
    key = mode.strip().lower()
    if key not in _ffi_med.PAD_MODE_CODES:
        raise _ffi.FireError(f"Unsupported pad mode '{mode}'", code="INVALID_ARGUMENT")
    arr, n = _ffi.signed_shape_array(list(pad))
    val = 0.0 if value is None else float(value)
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_pad_mode(input.handle, arr, n, _ffi_med.PAD_MODE_CODES[key], val)
    )


__all__ = [
    "mse_loss", "l1_loss", "smooth_l1_loss", "huber_loss",
    "binary_cross_entropy_with_logits", "binary_cross_entropy",
    "nll_loss", "kl_div", "cosine_embedding_loss", "ctc_loss",
    "leaky_relu", "elu", "selu", "celu", "mish", "hardswish", "hardsigmoid",
    "hardtanh", "softplus", "softsign", "logsigmoid", "prelu", "glu", "pad",
    "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "adaptive_avg_pool2d", "adaptive_max_pool2d", "interpolate",
    "unfold", "fold", "pixel_shuffle", "pixel_unshuffle",
    "batch_norm1d", "instance_norm", "embedding_bag",
    "relu", "gelu", "silu", "sigmoid", "tanh", "softmax", "log_softmax", "cross_entropy",
    "conv1d", "conv2d", "max_pool2d", "avg_pool2d", "layer_norm", "rms_norm",
    "batch_norm2d", "group_norm", "embedding", "scaled_dot_product_attention", "one_hot",
]
