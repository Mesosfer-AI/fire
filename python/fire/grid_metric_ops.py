"""Wave 9 functional ops: 4D/5D `affine_grid`/`grid_sample`, metric/NLL losses, 1D/3D pool/unpool, 3D norms, LRN, shuffle, bilinear."""

from __future__ import annotations

from ctypes import byref, c_uint64
from typing import Sequence

from . import _ffi, _ffi_adv, _ffi_med
from .tensor import Tensor


def _ntuple(val: int | Sequence[int], n: int, name: str) -> tuple[int, ...]:
    if isinstance(val, int) and not isinstance(val, bool):
        return (int(val),) * n
    if isinstance(val, (list, tuple)) and len(val) == n:
        return tuple(int(v) for v in val)
    raise _ffi.FireError(f"'{name}' must be an int or {n}-element sequence", code="INVALID_ARGUMENT")


def _single_int(val: int | Sequence[int], name: str) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, (list, tuple)) and len(val) == 1:
        return int(val[0])
    raise _ffi.FireError(f"'{name}' must be an int or 1-element sequence", code="INVALID_ARGUMENT")


# ============================================================================
# 4D / 5D Spatial Grid Sampling
# ============================================================================

def affine_grid(theta: Tensor, size: Sequence[int], align_corners: bool | None = None) -> Tensor:
    """Generates a 2D (`[N, H, W, 2]`) or 3D (`[N, D, H, W, 3]`) sampling grid matching `F.affine_grid`."""
    arr, n = _ffi.shape_array([int(d) for d in size])
    ac = False if align_corners is None else bool(align_corners)
    return Tensor._from_handle(_ffi.get_lib().fire_affine_grid(theta.handle, arr, n, int(ac)))


def grid_sample(
    input: Tensor,
    grid: Tensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool | None = None,
) -> Tensor:
    """Differentiable 4D/5D spatial grid sampling matching `torch.nn.functional.grid_sample`."""
    m = _ffi_adv.parse_grid_sample_mode(mode)
    pm = _ffi_adv.parse_grid_sample_padding(padding_mode)
    ac = False if align_corners is None else bool(align_corners)
    return Tensor._from_handle(_ffi.get_lib().fire_grid_sample(input.handle, grid.handle, m, pm, int(ac)))


# ============================================================================
# Metric, Ranking & NLL Losses
# ============================================================================

def cosine_similarity(x1: Tensor, x2: Tensor, dim: int = 1, eps: float = 1e-8) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_cosine_similarity(x1.handle, x2.handle, int(dim), float(eps)))


def pairwise_distance(
    x1: Tensor, x2: Tensor, p: float = 2.0, eps: float = 1e-6, keepdim: bool = False
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_pairwise_distance(x1.handle, x2.handle, float(p), float(eps), int(bool(keepdim)))
    )


def triplet_margin_loss(
    anchor: Tensor,
    positive: Tensor,
    negative: Tensor,
    margin: float = 1.0,
    p: float = 2.0,
    eps: float = 1e-6,
    swap: bool = False,
    reduction: str = "mean",
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_triplet_margin_loss(
            anchor.handle, positive.handle, negative.handle,
            float(margin), float(p), float(eps), int(bool(swap)), _ffi_med.parse_loss_reduction(reduction),
        )
    )


def margin_ranking_loss(
    input1: Tensor, input2: Tensor, target: Tensor, margin: float = 0.0, reduction: str = "mean"
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_margin_ranking_loss(
            input1.handle, input2.handle, target.handle, float(margin), _ffi_med.parse_loss_reduction(reduction)
        )
    )


def hinge_embedding_loss(
    input: Tensor, target: Tensor, margin: float = 1.0, reduction: str = "mean"
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_hinge_embedding_loss(
            input.handle, target.handle, float(margin), _ffi_med.parse_loss_reduction(reduction)
        )
    )


def poisson_nll_loss(
    input: Tensor,
    target: Tensor,
    log_input: bool = True,
    full: bool = False,
    eps: float = 1e-8,
    reduction: str = "mean",
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_poisson_nll_loss(
            input.handle, target.handle, int(bool(log_input)), int(bool(full)),
            float(eps), _ffi_med.parse_loss_reduction(reduction),
        )
    )


def gaussian_nll_loss(
    input: Tensor,
    target: Tensor,
    var: Tensor,
    full: bool = False,
    eps: float = 1e-6,
    reduction: str = "mean",
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_gaussian_nll_loss(
            input.handle, target.handle, var.handle, int(bool(full)),
            float(eps), _ffi_med.parse_loss_reduction(reduction),
        )
    )


# ============================================================================
# 1D & 3D Pooling + 2D Max Unpooling
# ============================================================================

def max_pool1d(
    input: Tensor,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
    ceil_mode: bool = False,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    k = _single_int(kernel_size, "kernel_size")
    s = 0 if stride is None else _single_int(stride, "stride")
    if stride is not None and s <= 0:
        raise _ffi.FireError(f"max_pool1d stride must be > 0, got {s}", code="INVALID_ARGUMENT")
    p = _single_int(padding, "padding")
    d = _single_int(dilation, "dilation")
    if k <= 0 or d <= 0 or p < 0:
        raise _ffi.FireError("Invalid max_pool1d hyperparameters", code="INVALID_ARGUMENT")
    if return_indices:
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(_ffi.get_lib().fire_max_pool1d(input.handle, k, s, p, d, int(bool(ceil_mode)), byref(idx_h)))
        return (Tensor(val_h), Tensor(int(idx_h.value)))
    return Tensor._from_handle(_ffi.get_lib().fire_max_pool1d(input.handle, k, s, p, d, int(bool(ceil_mode)), None))


def avg_pool1d(
    input: Tensor,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
) -> Tensor:
    k = _single_int(kernel_size, "kernel_size")
    s = 0 if stride is None else _single_int(stride, "stride")
    if stride is not None and s <= 0:
        raise _ffi.FireError(f"avg_pool1d stride must be > 0, got {s}", code="INVALID_ARGUMENT")
    p = _single_int(padding, "padding")
    if k <= 0 or p < 0:
        raise _ffi.FireError("Invalid avg_pool1d hyperparameters", code="INVALID_ARGUMENT")
    return Tensor._from_handle(
        _ffi.get_lib().fire_avg_pool1d(input.handle, k, s, p, int(bool(ceil_mode)), int(bool(count_include_pad)))
    )


def adaptive_avg_pool1d(input: Tensor, output_size: int | Sequence[int]) -> Tensor:
    o = _single_int(output_size, "output_size")
    if o < 0:
        raise _ffi.FireError(f"adaptive_avg_pool1d output_size must be >= 0, got {o}", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_adaptive_avg_pool1d(input.handle, o))


def adaptive_max_pool1d(
    input: Tensor, output_size: int | Sequence[int], return_indices: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    o = _single_int(output_size, "output_size")
    if o < 0:
        raise _ffi.FireError(f"adaptive_max_pool1d output_size must be >= 0, got {o}", code="INVALID_ARGUMENT")
    if return_indices:
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(_ffi.get_lib().fire_adaptive_max_pool1d(input.handle, o, byref(idx_h)))
        return (Tensor(val_h), Tensor(int(idx_h.value)))
    return Tensor._from_handle(_ffi.get_lib().fire_adaptive_max_pool1d(input.handle, o, None))


def max_pool3d(
    input: Tensor,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
    ceil_mode: bool = False,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    kd, kh, kw = _ntuple(kernel_size, 3, "kernel_size")
    sd, sh, sw = (0, 0, 0) if stride is None else _ntuple(stride, 3, "stride")
    if stride is not None and (sd <= 0 or sh <= 0 or sw <= 0):
        raise _ffi.FireError(f"max_pool3d stride must be > 0, got {(sd, sh, sw)}", code="INVALID_ARGUMENT")
    pd, ph, pw = _ntuple(padding, 3, "padding")
    dd, dh, dw = _ntuple(dilation, 3, "dilation")
    if min(kd, kh, kw, dd, dh, dw) <= 0 or min(pd, ph, pw) < 0:
        raise _ffi.FireError("Invalid max_pool3d hyperparameters", code="INVALID_ARGUMENT")
    if return_indices:
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(
            _ffi.get_lib().fire_max_pool3d(input.handle, kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw, int(bool(ceil_mode)), byref(idx_h))
        )
        return (Tensor(val_h), Tensor(int(idx_h.value)))
    return Tensor._from_handle(
        _ffi.get_lib().fire_max_pool3d(input.handle, kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw, int(bool(ceil_mode)), None)
    )


def avg_pool3d(
    input: Tensor,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
) -> Tensor:
    kd, kh, kw = _ntuple(kernel_size, 3, "kernel_size")
    sd, sh, sw = (0, 0, 0) if stride is None else _ntuple(stride, 3, "stride")
    if stride is not None and (sd <= 0 or sh <= 0 or sw <= 0):
        raise _ffi.FireError(f"avg_pool3d stride must be > 0, got {(sd, sh, sw)}", code="INVALID_ARGUMENT")
    pd, ph, pw = _ntuple(padding, 3, "padding")
    if min(kd, kh, kw) <= 0 or min(pd, ph, pw) < 0:
        raise _ffi.FireError("Invalid avg_pool3d hyperparameters", code="INVALID_ARGUMENT")
    return Tensor._from_handle(
        _ffi.get_lib().fire_avg_pool3d(input.handle, kd, kh, kw, sd, sh, sw, pd, ph, pw, int(bool(ceil_mode)), int(bool(count_include_pad)))
    )


def adaptive_avg_pool3d(input: Tensor, output_size: int | Sequence[int]) -> Tensor:
    od, oh, ow = _ntuple(output_size, 3, "output_size")
    if min(od, oh, ow) < 0:
        raise _ffi.FireError("adaptive_avg_pool3d output_size must be >= 0", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_adaptive_avg_pool3d(input.handle, od, oh, ow))


def adaptive_max_pool3d(
    input: Tensor, output_size: int | Sequence[int], return_indices: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    od, oh, ow = _ntuple(output_size, 3, "output_size")
    if min(od, oh, ow) < 0:
        raise _ffi.FireError("adaptive_max_pool3d output_size must be >= 0", code="INVALID_ARGUMENT")
    if return_indices:
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(_ffi.get_lib().fire_adaptive_max_pool3d(input.handle, od, oh, ow, byref(idx_h)))
        return (Tensor(val_h), Tensor(int(idx_h.value)))
    return Tensor._from_handle(_ffi.get_lib().fire_adaptive_max_pool3d(input.handle, od, oh, ow, None))


def max_unpool2d(
    input: Tensor,
    indices: Tensor,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0,
    output_size: Sequence[int] | None = None,
) -> Tensor:
    kh, kw = _ntuple(kernel_size, 2, "kernel_size")
    sh, sw = (0, 0) if stride is None else _ntuple(stride, 2, "stride")
    if stride is not None and (sh <= 0 or sw <= 0):
        raise _ffi.FireError(f"max_unpool2d stride must be > 0, got {(sh, sw)}", code="INVALID_ARGUMENT")
    ph, pw = _ntuple(padding, 2, "padding")
    if min(kh, kw) <= 0 or min(ph, pw) < 0:
        raise _ffi.FireError("Invalid max_unpool2d hyperparameters", code="INVALID_ARGUMENT")
    if output_size is None:
        has_os, oh, ow = 0, 0, 0
    else:
        os_seq = [int(d) for d in output_size]
        if len(os_seq) == 2:
            oh, ow = os_seq[0], os_seq[1]
        elif len(os_seq) in (3, 4):
            oh, ow = os_seq[-2], os_seq[-1]
        else:
            raise _ffi.FireError(f"max_unpool2d invalid output_size {os_seq}", code="INVALID_ARGUMENT")
        if oh < 0 or ow < 0:
            raise _ffi.FireError("max_unpool2d output_size must be non-negative", code="INVALID_ARGUMENT")
        has_os = 1
    return Tensor._from_handle(
        _ffi.get_lib().fire_max_unpool2d(input.handle, indices.handle, kh, kw, sh, sw, ph, pw, has_os, oh, ow)
    )


# ============================================================================
# 3D Normalization, LRN, Channel Shuffle & Bilinear
# ============================================================================

def batch_norm3d(
    input: Tensor,
    running_mean: Tensor | None,
    running_var: Tensor | None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_batch_norm3d(
            input.handle,
            0 if running_mean is None else running_mean.handle,
            0 if running_var is None else running_var.handle,
            0 if weight is None else weight.handle,
            0 if bias is None else bias.handle,
            int(bool(training)), float(momentum), float(eps),
        )
    )


def instance_norm3d(
    input: Tensor,
    running_mean: Tensor | None = None,
    running_var: Tensor | None = None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    use_input_stats: bool = True,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_instance_norm3d(
            input.handle,
            0 if running_mean is None else running_mean.handle,
            0 if running_var is None else running_var.handle,
            0 if weight is None else weight.handle,
            0 if bias is None else bias.handle,
            int(bool(use_input_stats)), float(momentum), float(eps),
        )
    )


def local_response_norm(
    input: Tensor, size: int, alpha: float = 1e-4, beta: float = 0.75, k: float = 1.0
) -> Tensor:
    sz = int(size)
    if sz <= 0:
        raise _ffi.FireError(f"local_response_norm size must be > 0, got {sz}", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_local_response_norm(input.handle, sz, float(alpha), float(beta), float(k)))


def channel_shuffle(input: Tensor, groups: int) -> Tensor:
    g = int(groups)
    if g <= 0:
        raise _ffi.FireError(f"channel_shuffle groups must be > 0, got {g}", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_channel_shuffle(input.handle, g))


def bilinear(input1: Tensor, input2: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    bh = 0 if bias is None else bias.handle
    return Tensor._from_handle(_ffi.get_lib().fire_bilinear(input1.handle, input2.handle, weight.handle, bh))


__all__ = [
    "affine_grid", "grid_sample",
    "cosine_similarity", "pairwise_distance",
    "triplet_margin_loss", "margin_ranking_loss", "hinge_embedding_loss",
    "poisson_nll_loss", "gaussian_nll_loss",
    "max_pool1d", "avg_pool1d", "adaptive_avg_pool1d", "adaptive_max_pool1d",
    "max_pool3d", "avg_pool3d", "adaptive_avg_pool3d", "adaptive_max_pool3d", "max_unpool2d",
    "batch_norm3d", "instance_norm3d", "local_response_norm", "channel_shuffle", "bilinear",
]
