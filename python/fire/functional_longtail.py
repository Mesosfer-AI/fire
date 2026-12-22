"""Wave 13 long-tail functional ops: grouped GEMM, fused linear CE, hardshrink, feature alpha dropout, and pool indices."""

from __future__ import annotations

from ctypes import byref, c_uint64
from typing import Any, Sequence

from . import _ffi, _ffi_longtail_tensor as _lt_ffi, functional_spatial as _fs, grid_metric_ops as _gm, types_surface
from ._fused_transformer import (
    embedding_cast, flash_attn_with_kvcache, fp8_linear, fp8_qkv_linear, fp8_quantize, install_fp32_linear_weights, linear_fp32_grad, logit_softcap,
    matmul_fp32_out, mix_rms_norm, mlp_residual4, qk_rope_rms_norm, qkv_linear_fp32_grad,
    relu2, residual_rms_norm, rope_rms_norm, scaled_relu2, sigmoid_gated_add, softcap_cross_entropy,
)
from .tensor import Tensor

_LCE_REDUCTION_CODES: dict[str, int] = {"mean": 0, "sum": 1, "none": 2}


def _lib() -> Any:
    return _lt_ffi.get_lib()


def _check_t(t: Any, name: str, op: str) -> Tensor:
    if not isinstance(t, Tensor):
        raise _ffi.FireError(f"{op}: '{name}' must be a Tensor, got {type(t).__name__}", code="INVALID_ARGUMENT")
    return t


def _opt_h(t: Tensor | None, name: str, op: str) -> int:
    return 0 if t is None else _check_t(t, name, op).handle


def _out_dt(out_dtype: Any) -> int:
    return -1 if out_dtype is None else _ffi.parse_dtype(str(types_surface.normalize_dtype(out_dtype)))


def _ntuple(val: int | Sequence[int], n: int, name: str) -> tuple[int, ...]:
    if isinstance(val, int) and not isinstance(val, bool):
        return (int(val),) * n
    if isinstance(val, (list, tuple)) and len(val) == n:
        return tuple(int(v) for v in val)
    raise _ffi.FireError(f"'{name}' must be an int or {n}-element sequence, got {val!r}", code="INVALID_ARGUMENT")


def _resolve_adaptive_size(x: Tensor, output_size: int | Sequence[int | None], ndim: int) -> tuple[int, ...]:
    if isinstance(output_size, int) and not isinstance(output_size, bool):
        return (int(output_size),) * ndim
    if isinstance(output_size, (list, tuple)) and len(output_size) == ndim:
        if x.ndim < ndim:
            raise _ffi.FireError(f"Expected input rank >= {ndim}, got shape {x.shape}", code="SHAPE_MISMATCH")
        return tuple(int(x.shape[-ndim + i]) if v is None else int(v) for i, v in enumerate(output_size))
    raise _ffi.FireError(f"'output_size' must be an int or {ndim}-element sequence, got {output_size!r}", code="INVALID_ARGUMENT")


def _as_i64(idx: Tensor) -> Tensor:
    return idx if idx.dtype == "i64" else idx.to(dtype="i64")


# ============================================================================
# MoE Grouped Matrix Multiplication, Fused Linear Cross-Entropy & Activations
# ============================================================================

def grouped_mm(
    mat_a: Tensor, mat_b: Tensor, *, offs: Tensor | None = None, bias: Tensor | None = None, out_dtype: Any = None
) -> Tensor:
    """Grouped matrix multiplication matching `torch.nn.functional.grouped_mm`."""
    a, b = _check_t(mat_a, "mat_a", "grouped_mm"), _check_t(mat_b, "mat_b", "grouped_mm")
    return Tensor._from_handle(
        _lib().fire_grouped_mm(a.handle, b.handle, _opt_h(offs, "offs", "grouped_mm"), _opt_h(bias, "bias", "grouped_mm"), _out_dt(out_dtype))
    )


def scaled_grouped_mm(
    mat_a: Tensor, mat_b: Tensor, scale_a: Tensor, scale_b: Tensor, *,
    offs: Tensor | None = None, bias: Tensor | None = None, out_dtype: Any = None,
) -> Tensor:
    """Scaled grouped matrix multiplication matching `torch._scaled_grouped_mm`."""
    op = "scaled_grouped_mm"
    a, b = _check_t(mat_a, "mat_a", op), _check_t(mat_b, "mat_b", op)
    sa, sb = _check_t(scale_a, "scale_a", op), _check_t(scale_b, "scale_b", op)
    return Tensor._from_handle(
        _lib().fire_scaled_grouped_mm(a.handle, b.handle, sa.handle, sb.handle, _opt_h(offs, "offs", op), _opt_h(bias, "bias", op), _out_dt(out_dtype))
    )


def linear_cross_entropy(
    input: Tensor, weight: Tensor, target: Tensor, bias: Tensor | None = None,
    ignore_index: int | None = -100, reduction: str = "mean", label_smoothing: float = 0.0,
    chunk_size: int = 1024, *, linear_bias: Tensor | None = None,
) -> Tensor:
    """Chunked fused `Linear + CrossEntropy` loss matching `torch.nn.functional.linear_cross_entropy`."""
    op = "linear_cross_entropy"
    if bias is not None and linear_bias is not None:
        raise _ffi.FireError(f"{op}: specify at most one of 'bias' or 'linear_bias'", code="INVALID_ARGUMENT")
    eff_bias = linear_bias if bias is None else bias
    x, w, tgt = _check_t(input, "input", op), _check_t(weight, "weight", op), _check_t(target, "target", op)
    red_key = str(reduction).strip().lower()
    if red_key not in _LCE_REDUCTION_CODES:
        raise _ffi.FireError(f"{op}: invalid reduction '{reduction}'", code="INVALID_ARGUMENT")
    cs = _ffi.check_size_t(chunk_size, "chunk_size")
    if cs < 1:
        raise _ffi.FireError(f"{op}: chunk_size must be >= 1, got {cs}", code="INVALID_ARGUMENT")
    has_ign, ign_val = (0, -100) if ignore_index is None else (1, int(ignore_index))
    return Tensor._from_handle(
        _lib().fire_linear_cross_entropy(
            x.handle, w.handle, _opt_h(eff_bias, "bias", op), tgt.handle,
            has_ign, ign_val, float(label_smoothing), _LCE_REDUCTION_CODES[red_key], cs,
        )
    )


def hardshrink(input: Tensor, lambd: float = 0.5) -> Tensor:
    """Elementwise hard shrinkage activation matching `torch.nn.functional.hardshrink`."""
    return Tensor._from_handle(_lib().fire_hardshrink(_check_t(input, "input", "hardshrink").handle, float(lambd)))


def feature_alpha_dropout(input: Tensor, p: float = 0.5, training: bool = False, inplace: bool = False) -> Tensor:
    """Channel-wise SELU alpha dropout matching `torch.nn.functional.feature_alpha_dropout`."""
    x = _check_t(input, "input", "feature_alpha_dropout")
    out = Tensor._from_handle(_lib().fire_feature_alpha_dropout(x.handle, float(p), int(bool(training))))
    if inplace:
        if not training or float(p) == 0.0:
            return x
        if not x.requires_grad:
            x.copy_(out)
            return x
    return out


# ============================================================================
# 1D / 2D / 3D Max Pooling & Adaptive Max Pooling with PyTorch int64 Indices
# ============================================================================

def _max_pool2d_core(
    input: Tensor, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None,
    padding: int | Sequence[int], dilation: int | Sequence[int], ceil_mode: bool, return_indices: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    x = _check_t(input, "input", "max_pool2d")
    kh, kw = _ntuple(kernel_size, 2, "kernel_size")
    sh, sw = (kh, kw) if stride is None else _ntuple(stride, 2, "stride")
    ph, pw = _ntuple(padding, 2, "padding")
    dh, dw = _ntuple(dilation, 2, "dilation")
    if min(kh, kw, sh, sw, dh, dw) < 1 or min(ph, pw) < 0:
        raise _ffi.FireError("Invalid max_pool2d hyperparameters", code="INVALID_ARGUMENT")
    if return_indices:
        idx_h = c_uint64(0)
        val_h = _ffi.check_handle(
            _lib().fire_max_pool2d_with_indices(x.handle, kh, kw, sh, sw, ph, pw, dh, dw, int(bool(ceil_mode)), byref(idx_h))
        )
        return (Tensor(val_h), _as_i64(Tensor(int(idx_h.value))))
    return Tensor._from_handle(
        _lib().fire_max_pool2d_with_indices(x.handle, kh, kw, sh, sw, ph, pw, dh, dw, int(bool(ceil_mode)), None)
    )


def max_pool1d_with_indices(
    input: Tensor, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1, ceil_mode: bool = False, return_indices: bool = True,
) -> tuple[Tensor, Tensor]:
    """1D max pooling returning `(values, int64_indices)` compatible with `F.max_unpool1d`."""
    _ = return_indices
    v, i = _gm.max_pool1d(input, kernel_size, stride=stride, padding=padding, dilation=dilation, ceil_mode=ceil_mode, return_indices=True)
    return (v, _as_i64(i))


def max_pool2d_with_indices(
    input: Tensor, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1, ceil_mode: bool = False, return_indices: bool = True,
) -> tuple[Tensor, Tensor]:
    """2D max pooling returning `(values, int64_indices)` compatible with `F.max_unpool2d`."""
    _ = return_indices
    res = _max_pool2d_core(input, kernel_size, stride, padding, dilation, ceil_mode, True)
    assert isinstance(res, tuple)
    return res


def max_pool3d_with_indices(
    input: Tensor, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1, ceil_mode: bool = False, return_indices: bool = True,
) -> tuple[Tensor, Tensor]:
    """3D max pooling returning `(values, int64_indices)` compatible with `F.max_unpool3d`."""
    _ = return_indices
    v, i = _gm.max_pool3d(input, kernel_size, stride=stride, padding=padding, dilation=dilation, ceil_mode=ceil_mode, return_indices=True)
    return (v, _as_i64(i))


def adaptive_max_pool1d_with_indices(
    input: Tensor, output_size: int | Sequence[int | None], return_indices: bool = True
) -> tuple[Tensor, Tensor]:
    """1D adaptive max pooling returning `(values, int64_indices)`."""
    _ = return_indices
    (o,) = _resolve_adaptive_size(input, output_size, 1)
    v, i = _gm.adaptive_max_pool1d(input, o, return_indices=True)
    return (v, _as_i64(i))


def adaptive_max_pool2d_with_indices(
    input: Tensor, output_size: int | Sequence[int | None], return_indices: bool = True
) -> tuple[Tensor, Tensor]:
    """2D adaptive max pooling returning `(values, int64_indices)`."""
    _ = return_indices
    v, i = _fs.adaptive_max_pool2d(input, _resolve_adaptive_size(input, output_size, 2), return_indices=True)
    return (v, _as_i64(i))


def adaptive_max_pool3d_with_indices(
    input: Tensor, output_size: int | Sequence[int | None], return_indices: bool = True
) -> tuple[Tensor, Tensor]:
    """3D adaptive max pooling returning `(values, int64_indices)`."""
    _ = return_indices
    v, i = _gm.adaptive_max_pool3d(input, _resolve_adaptive_size(input, output_size, 3), return_indices=True)
    return (v, _as_i64(i))


def max_pool1d(
    input: Tensor, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1, ceil_mode: bool = False, return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """1D max pooling; returns `(values, int64_indices)` when `return_indices=True`."""
    if return_indices:
        return max_pool1d_with_indices(input, kernel_size, stride=stride, padding=padding, dilation=dilation, ceil_mode=ceil_mode)
    return _gm.max_pool1d(input, kernel_size, stride=stride, padding=padding, dilation=dilation, ceil_mode=ceil_mode, return_indices=False)


def max_pool2d(
    input: Tensor, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1, ceil_mode: bool = False, return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """2D max pooling; returns `(values, int64_indices)` when `return_indices=True`."""
    return _max_pool2d_core(input, kernel_size, stride, padding, dilation, ceil_mode, bool(return_indices))


def max_pool3d(
    input: Tensor, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None,
    padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1, ceil_mode: bool = False, return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """3D max pooling; returns `(values, int64_indices)` when `return_indices=True`."""
    if return_indices:
        return max_pool3d_with_indices(input, kernel_size, stride=stride, padding=padding, dilation=dilation, ceil_mode=ceil_mode)
    return _gm.max_pool3d(input, kernel_size, stride=stride, padding=padding, dilation=dilation, ceil_mode=ceil_mode, return_indices=False)


def adaptive_max_pool1d(
    input: Tensor, output_size: int | Sequence[int | None], return_indices: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """1D adaptive max pooling; returns `(values, int64_indices)` when `return_indices=True`."""
    if return_indices:
        return adaptive_max_pool1d_with_indices(input, output_size)
    (o,) = _resolve_adaptive_size(input, output_size, 1)
    return _gm.adaptive_max_pool1d(input, o, return_indices=False)


def adaptive_max_pool2d(
    input: Tensor, output_size: int | Sequence[int | None], return_indices: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """2D adaptive max pooling; returns `(values, int64_indices)` when `return_indices=True`."""
    if return_indices:
        return adaptive_max_pool2d_with_indices(input, output_size)
    return _fs.adaptive_max_pool2d(input, _resolve_adaptive_size(input, output_size, 2), return_indices=False)


def adaptive_max_pool3d(
    input: Tensor, output_size: int | Sequence[int | None], return_indices: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """3D adaptive max pooling; returns `(values, int64_indices)` when `return_indices=True`."""
    if return_indices:
        return adaptive_max_pool3d_with_indices(input, output_size)
    return _gm.adaptive_max_pool3d(input, _resolve_adaptive_size(input, output_size, 3), return_indices=False)


__all__ = [
    "grouped_mm", "scaled_grouped_mm", "linear_cross_entropy", "hardshrink", "feature_alpha_dropout",
    "max_pool1d_with_indices", "max_pool2d_with_indices", "max_pool3d_with_indices",
    "adaptive_max_pool1d_with_indices", "adaptive_max_pool2d_with_indices", "adaptive_max_pool3d_with_indices",
    "max_pool1d", "max_pool2d", "max_pool3d",
    "adaptive_max_pool1d", "adaptive_max_pool2d", "adaptive_max_pool3d",
    "linear_fp32_grad", "matmul_fp32_out", "relu2", "scaled_relu2", "mlp_residual4",
    "residual_rms_norm", "mix_rms_norm", "logit_softcap", "rope_rms_norm",
    "sigmoid_gated_add", "install_fp32_linear_weights",
    "softcap_cross_entropy", "embedding_cast", "qkv_linear_fp32_grad", "qk_rope_rms_norm", "flash_attn_with_kvcache", "fp8_quantize", "fp8_linear", "fp8_qkv_linear",
]
