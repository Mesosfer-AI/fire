"""Functional spatial vision, normalization, and `embedding_bag` operations (`fire.nn.functional`)."""

from __future__ import annotations

from ctypes import byref, c_size_t, c_uint64
import math
from typing import Any, Sequence

from . import _ffi, _ffi_med
from .tensor import Tensor


def _ntuple(val: int | Sequence[int], n: int, name: str) -> list[int]:
    if isinstance(val, int) and not isinstance(val, bool):
        return [int(val)] * n
    if isinstance(val, (list, tuple)) and len(val) == n:
        return [int(v) for v in val]
    raise _ffi.FireError(f"'{name}' must be an int or {n}-element sequence", code="INVALID_ARGUMENT")


def _sz_array(vals: Sequence[int]) -> Any:
    return (c_size_t * len(vals))(*[int(v) for v in vals])


def conv3d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
    groups: int = 1,
) -> Tensor:
    s = _ntuple(stride, 3, "stride")
    p = _ntuple(padding, 3, "padding")
    d = _ntuple(dilation, 3, "dilation")
    if any(v < 1 for v in s) or any(v < 1 for v in d) or any(v < 0 for v in p) or int(groups) < 1:
        raise _ffi.FireError("Invalid conv3d hyperparameters", code="INVALID_ARGUMENT")
    bh = 0 if bias is None else bias.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_conv3d(input.handle, weight.handle, bh, _sz_array(s), _sz_array(p), _sz_array(d), int(groups))
    )


def conv_transpose1d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
    output_padding: int = 0,
    groups: int = 1,
    dilation: int = 1,
) -> Tensor:
    s, p, op, d, g = int(stride), int(padding), int(output_padding), int(dilation), int(groups)
    if s < 1 or d < 1 or g < 1 or p < 0 or op < 0:
        raise _ffi.FireError("Invalid conv_transpose1d hyperparameters", code="INVALID_ARGUMENT")
    bh = 0 if bias is None else bias.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_conv_transpose1d(input.handle, weight.handle, bh, s, p, op, d, g)
    )


def conv_transpose2d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    output_padding: int | Sequence[int] = 0,
    groups: int = 1,
    dilation: int | Sequence[int] = 1,
) -> Tensor:
    s = _ntuple(stride, 2, "stride")
    p = _ntuple(padding, 2, "padding")
    op = _ntuple(output_padding, 2, "output_padding")
    d = _ntuple(dilation, 2, "dilation")
    g = int(groups)
    if any(v < 1 for v in s) or any(v < 1 for v in d) or any(v < 0 for v in p) or any(v < 0 for v in op) or g < 1:
        raise _ffi.FireError("Invalid conv_transpose2d hyperparameters", code="INVALID_ARGUMENT")
    bh = 0 if bias is None else bias.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_conv_transpose2d(
            input.handle, weight.handle, bh, _sz_array(s), _sz_array(p), _sz_array(op), _sz_array(d), g
        )
    )


def conv_transpose3d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    output_padding: int | Sequence[int] = 0,
    groups: int = 1,
    dilation: int | Sequence[int] = 1,
) -> Tensor:
    s = _ntuple(stride, 3, "stride")
    p = _ntuple(padding, 3, "padding")
    op = _ntuple(output_padding, 3, "output_padding")
    d = _ntuple(dilation, 3, "dilation")
    g = int(groups)
    if any(v < 1 for v in s) or any(v < 1 for v in d) or any(v < 0 for v in p) or any(v < 0 for v in op) or g < 1:
        raise _ffi.FireError("Invalid conv_transpose3d hyperparameters", code="INVALID_ARGUMENT")
    bh = 0 if bias is None else bias.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_conv_transpose3d(
            input.handle, weight.handle, bh, _sz_array(s), _sz_array(p), _sz_array(op), _sz_array(d), g
        )
    )


def adaptive_avg_pool2d(input: Tensor, output_size: int | Sequence[int]) -> Tensor:
    oh, ow = _ntuple(output_size, 2, "output_size")
    if oh < 0 or ow < 0:
        raise _ffi.FireError("adaptive_avg_pool2d output_size must be non-negative", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_adaptive_avg_pool2d(input.handle, oh, ow))


def adaptive_max_pool2d(
    input: Tensor, output_size: int | Sequence[int], return_indices: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    oh, ow = _ntuple(output_size, 2, "output_size")
    if oh < 0 or ow < 0:
        raise _ffi.FireError("adaptive_max_pool2d output_size must be non-negative", code="INVALID_ARGUMENT")
    if return_indices:
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(_ffi.get_lib().fire_adaptive_max_pool2d(input.handle, oh, ow, byref(idx_h)))
        return (Tensor(val_h), Tensor(int(idx_h.value)))
    return Tensor._from_handle(_ffi.get_lib().fire_adaptive_max_pool2d(input.handle, oh, ow, None))


def interpolate(
    input: Tensor,
    size: int | Sequence[int] | None = None,
    scale_factor: float | Sequence[float] | None = None,
    mode: str = "nearest",
    align_corners: bool | None = None,
) -> Tensor:
    if (size is None) == (scale_factor is None):
        raise _ffi.FireError("interpolate requires exactly one of 'size' or 'scale_factor'", code="INVALID_ARGUMENT")
    m_key = mode.strip().lower()
    if m_key not in _ffi_med.INTERP_MODE_CODES:
        raise _ffi.FireError(f"Unsupported interpolate mode '{mode}'", code="INVALID_ARGUMENT")
    spatial_rank = max(0, input.ndim - 2)
    if size is not None:
        out_sizes = [int(size)] * spatial_rank if isinstance(size, int) and not isinstance(size, bool) else [int(v) for v in size]
    else:
        assert scale_factor is not None
        if isinstance(scale_factor, (int, float)) and not isinstance(scale_factor, bool):
            factors = [float(scale_factor)] * spatial_rank
        else:
            factors = [float(v) for v in scale_factor]
        if len(factors) != spatial_rank:
            raise _ffi.FireError(
                f"interpolate scale_factor length {len(factors)} != spatial rank {spatial_rank}", code="INVALID_ARGUMENT"
            )
        in_spatial = input.shape[2:]
        out_sizes = [int(math.floor(d * f)) for d, f in zip(in_spatial, factors)]
    arr, n = _ffi.shape_array(out_sizes)
    ac = -1 if align_corners is None else int(bool(align_corners))
    return Tensor._from_handle(_ffi.get_lib().fire_interpolate(input.handle, arr, n, _ffi_med.INTERP_MODE_CODES[m_key], ac))


def unfold(
    input: Tensor,
    kernel_size: int | Sequence[int],
    dilation: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    stride: int | Sequence[int] = 1,
) -> Tensor:
    k = _ntuple(kernel_size, 2, "kernel_size")
    d = _ntuple(dilation, 2, "dilation")
    p = _ntuple(padding, 2, "padding")
    s = _ntuple(stride, 2, "stride")
    return Tensor._from_handle(
        _ffi.get_lib().fire_unfold(input.handle, _sz_array(k), _sz_array(s), _sz_array(p), _sz_array(d))
    )


def fold(
    input: Tensor,
    output_size: int | Sequence[int],
    kernel_size: int | Sequence[int],
    dilation: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    stride: int | Sequence[int] = 1,
) -> Tensor:
    o = _ntuple(output_size, 2, "output_size")
    k = _ntuple(kernel_size, 2, "kernel_size")
    d = _ntuple(dilation, 2, "dilation")
    p = _ntuple(padding, 2, "padding")
    s = _ntuple(stride, 2, "stride")
    return Tensor._from_handle(
        _ffi.get_lib().fire_fold(input.handle, _sz_array(o), _sz_array(k), _sz_array(s), _sz_array(p), _sz_array(d))
    )


def pixel_shuffle(input: Tensor, upscale_factor: int) -> Tensor:
    f = int(upscale_factor)
    if f < 1:
        raise _ffi.FireError(f"pixel_shuffle upscale_factor must be >= 1, got {f}", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_pixel_shuffle(input.handle, f))


def pixel_unshuffle(input: Tensor, downscale_factor: int) -> Tensor:
    f = int(downscale_factor)
    if f < 1:
        raise _ffi.FireError(f"pixel_unshuffle downscale_factor must be >= 1, got {f}", code="INVALID_ARGUMENT")
    return Tensor._from_handle(_ffi.get_lib().fire_pixel_unshuffle(input.handle, f))


def batch_norm1d(
    input: Tensor,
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
        _ffi.get_lib().fire_batch_norm1d(input.handle, w, b, rm, rv, int(bool(training)), float(momentum), float(eps))
    )


def instance_norm(
    input: Tensor,
    running_mean: Tensor | None = None,
    running_var: Tensor | None = None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    use_input_stats: bool = True,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    rm = 0 if running_mean is None else running_mean.handle
    rv = 0 if running_var is None else running_var.handle
    w = 0 if weight is None else weight.handle
    b = 0 if bias is None else bias.handle
    return Tensor._from_handle(
        _ffi.get_lib().fire_instance_norm(
            input.handle, w, b, rm, rv, int(bool(use_input_stats)), float(momentum), float(eps)
        )
    )


def embedding_bag(
    input: Tensor,
    weight: Tensor,
    offsets: Tensor | None = None,
    mode: str = "mean",
    per_sample_weights: Tensor | None = None,
    padding_idx: int | None = None,
) -> Tensor:
    key = mode.strip().lower()
    if key not in _ffi_med.EMBBAG_MODE_CODES:
        raise _ffi.FireError(f"Unsupported embedding_bag mode '{mode}'", code="INVALID_ARGUMENT")
    off_h = 0 if offsets is None else offsets.handle
    psw_h = 0 if per_sample_weights is None else per_sample_weights.handle
    pidx = -1 if padding_idx is None else int(padding_idx)
    return Tensor._from_handle(
        _ffi.get_lib().fire_embedding_bag(
            weight.handle, input.handle, off_h, _ffi_med.EMBBAG_MODE_CODES[key], psw_h, pidx
        )
    )


__all__ = [
    "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "adaptive_avg_pool2d", "adaptive_max_pool2d", "interpolate",
    "unfold", "fold", "pixel_shuffle", "pixel_unshuffle",
    "batch_norm1d", "instance_norm", "embedding_bag",
]
