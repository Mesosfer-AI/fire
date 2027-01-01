"""Wave-2 fused transformer primitives with automatic CUDA fast-path dispatch and Tensor methods."""

from __future__ import annotations

from ctypes import byref, c_uint64
import math
from typing import Any

from . import _ffi, ops, types_surface
from .tensor import Tensor


def _check_tensor(val: Any, name: str, op: str) -> Tensor:
    if not isinstance(val, Tensor):
        raise _ffi.FireError(f"{op}: '{name}' must be a Tensor, got {type(val).__name__}", code="INVALID_ARGUMENT")
    return val


def _is_cuda(t: Tensor) -> bool:
    dev = str(t.device)
    return dev == "cuda" or dev.startswith("cuda:")


def _is_contiguous(t: Tensor) -> bool:
    c = t.is_contiguous
    return bool(c() if callable(c) else c)


def _check_finite(val: Any, name: str, op: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise _ffi.FireError(f"{op}: {name} must be finite, got {val!r}", code="INVALID_ARGUMENT")
    return float(val)


def _add_bias(out: Tensor, bias: Tensor | None) -> Tensor:
    if bias is None:
        return out
    b = bias if str(bias.dtype) == str(out.dtype) else bias.to(dtype=str(out.dtype))
    return out + b


def softcap_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    cap: float = 15.0,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> Tensor:
    """Computes `cross_entropy(cap * tanh(logits / cap), targets)` with fused CUDA `cap=15` dispatch."""
    op = "softcap_cross_entropy"
    x = _check_tensor(logits, "logits", op)
    tgt = _check_tensor(targets, "targets", op)
    c = _check_finite(cap, "cap", op)
    if c <= 0.0:
        raise _ffi.FireError(f"{op}: cap must be finite and > 0, got {cap!r}", code="INVALID_ARGUMENT")
    if not _ffi.is_exact_int(ignore_index):
        raise _ffi.FireError(f"{op}: ignore_index must be an int, got {ignore_index!r}", code="INVALID_ARGUMENT")
    if not isinstance(reduction, str):
        raise _ffi.FireError(f"{op}: invalid reduction {reduction!r}", code="INVALID_ARGUMENT")
    red_code = _ffi.parse_reduction(reduction)
    ls = _check_finite(label_smoothing, "label_smoothing", op)
    if ls < 0.0 or ls > 1.0:
        raise _ffi.FireError(f"{op}: label_smoothing must be in [0.0, 1.0], got {label_smoothing!r}", code="INVALID_ARGUMENT")
    if str(tgt.dtype) not in ("i32", "i64"):
        raise _ffi.FireError(f"{op}: targets must be i32 or i64, got {tgt.dtype}", code="DTYPE_MISMATCH")
    if x.ndim < 2 or x.shape[-1] < 1 or tuple(tgt.shape) != tuple(x.shape[:-1]):
        raise _ffi.FireError(
            f"{op}: incompatible shapes logits={tuple(x.shape)} targets={tuple(tgt.shape)}",
            code="SHAPE_MISMATCH",
        )

    lead = tuple(x.shape[:-1])
    if x.ndim == 2:
        logits_2d, targets_1d = x, tgt
    else:
        n = math.prod(lead)
        logits_2d = (x if _is_contiguous(x) else x.contiguous()).reshape(n, x.shape[-1])
        targets_1d = (tgt if _is_contiguous(tgt) else tgt.contiguous()).reshape(n)

    if _is_cuda(x) and _is_cuda(tgt) and str(x.device) == str(tgt.device) and str(x.dtype) in ("f16", "bf16") and c == 15.0:
        fn = getattr(_ffi.get_lib(), "fire_softcap15_cross_entropy", None)
        if fn is not None:
            out = Tensor._from_handle(fn(logits_2d._handle, targets_1d._handle, int(ignore_index), red_code, ls))
            return out.reshape(*lead) if (red_code == 0 and len(lead) > 1) else out

    from ._fused_transformer import logit_softcap

    capped = logit_softcap(logits_2d, cap=c)
    out = ops.cross_entropy(capped, targets_1d, ignore_index=int(ignore_index), reduction=reduction, label_smoothing=ls)
    return out.reshape(*lead) if (red_code == 0 and len(lead) > 1) else out


def embedding_cast(indices: Tensor, weight: Tensor, out_dtype: Any = None) -> Tensor:
    """Fused embedding lookup with optional output dtype cast, using CUDA fast path when eligible."""
    op = "embedding_cast"
    idx = _check_tensor(indices, "indices", op)
    w = _check_tensor(weight, "weight", op)
    if w.ndim != 2:
        raise _ffi.FireError(f"{op}: weight must be 2D [V, D], got {tuple(w.shape)}", code="SHAPE_MISMATCH")
    if str(idx.dtype) not in ("i32", "i64"):
        raise _ffi.FireError(f"{op}: indices must be i32 or i64, got {idx.dtype}", code="DTYPE_MISMATCH")
    w_dt = str(w.dtype)
    tgt_dt = w_dt if out_dtype is None else str(types_surface.normalize_dtype(out_dtype))
    if tgt_dt not in ("f16", "bf16", "f32", "f64"):
        raise _ffi.FireError(f"{op}: out_dtype must be a floating dtype, got {tgt_dt!r}", code="DTYPE_MISMATCH")

    if (
        _is_cuda(idx) and _is_cuda(w) and str(idx.device) == str(w.device)
        and w_dt in ("f32", "f16", "bf16") and tgt_dt in ("f32", "f16", "bf16")
    ):
        fn = getattr(_ffi.get_lib(), "fire_embedding_cast", None)
        if fn is not None:
            return Tensor._from_handle(fn(w._handle, idx._handle, _ffi.parse_dtype(tgt_dt)))

    out = ops.embedding(w, idx)
    return out if str(out.dtype) == tgt_dt else out.to(dtype=tgt_dt)


def _autocast_input(x: Tensor, *weights: Tensor) -> Tensor:
    """Casts an f32 CUDA input to the active f16/bf16 autocast dtype when every weight is f32 on its device.

    Autocast matmul would cast it anyway; casting first keeps norm-upcast activations on the fused fast path.
    Like native autocast, the device type of the active region is ignored.
    """
    if not (_is_cuda(x) and str(x.dtype) == "f32"):
        return x
    if any(str(w.device) != str(x.device) or str(w.dtype) != "f32" for w in weights):
        return x
    from . import amp

    # `amp.autocast` is the only native enter/exit caller and pushes this stack in lockstep.
    stack = amp._autocast_stack()
    if not stack or not stack[-1][2]:
        return x
    dt = str(stack[-1][1])
    return x.to(dtype=dt) if dt in ("f16", "bf16") else x


def qkv_linear_fp32_grad(
    input: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    bias_q: Tensor | None = None,
    bias_k: Tensor | None = None,
    bias_v: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused Q/K/V linear projections preserving FP32 master weights and gradients."""
    op = "qkv_linear_fp32_grad"
    x = _check_tensor(input, "input", op)
    wq = _check_tensor(w_q, "w_q", op)
    wk = _check_tensor(w_k, "w_k", op)
    wv = _check_tensor(w_v, "w_v", op)
    bq = None if bias_q is None else _check_tensor(bias_q, "bias_q", op)
    bk = None if bias_k is None else _check_tensor(bias_k, "bias_k", op)
    bv = None if bias_v is None else _check_tensor(bias_v, "bias_v", op)

    if x.ndim < 1 or any(w.ndim != 2 or x.shape[-1] != w.shape[1] for w in (wq, wk, wv)):
        raise _ffi.FireError(
            f"{op}: incompatible shapes input={tuple(x.shape)} w_q={tuple(wq.shape)} w_k={tuple(wk.shape)} w_v={tuple(wv.shape)}",
            code="SHAPE_MISMATCH",
        )

    x = _autocast_input(x, wq, wk, wv)
    dev = str(x.device)
    if (
        _is_cuda(x) and str(wq.device) == dev and str(wk.device) == dev and str(wv.device) == dev
        and str(x.dtype) in ("f16", "bf16")
        and str(wq.dtype) == "f32" and str(wk.dtype) == "f32" and str(wv.dtype) == "f32"
    ):
        fn = getattr(_ffi.get_lib(), "fire_qkv_linear_fp32_grad", None)
        if fn is not None:
            out_k, out_v = c_uint64(0), c_uint64(0)
            h_q = fn(x._handle, wq._handle, wk._handle, wv._handle, byref(out_k), byref(out_v))
            q, k, v = _ffi.wrap_handles_safe((h_q, out_k.value, out_v.value), Tensor._from_handle)
            return (_add_bias(q, bq), _add_bias(k, bk), _add_bias(v, bv))

    from ._fused_transformer import _linear_general

    return (
        _linear_general(x, wq, bq, fp32_out=False),
        _linear_general(x, wk, bk, fp32_out=False),
        _linear_general(x, wv, bv, fp32_out=False),
    )


def qk_rope_rms_norm(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    eps: float = 1e-6,
    *,
    scale: float = 1.0,
    scale_q: float | None = None,
    scale_k: float | None = None,
    conj: bool = False,
    cache_seqlens: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Applies fused half-split RoPE + unweighted RMSNorm to `(q, k)` in a single CUDA launch."""
    if cache_seqlens is not None:
        from ._fused_decode import qk_rope_rms_norm_with_seqlens

        return qk_rope_rms_norm_with_seqlens(
            q, k, cos, sin, cache_seqlens, eps, scale=scale, scale_q=scale_q, scale_k=scale_k, conj=conj
        )
    op = "qk_rope_rms_norm"
    qt = _check_tensor(q, "q", op)
    kt = _check_tensor(k, "k", op)
    c = _check_tensor(cos, "cos", op)
    s = _check_tensor(sin, "sin", op)
    eps_f = _check_finite(eps, "eps", op)
    if eps_f < 0.0:
        raise _ffi.FireError(f"{op}: eps must be finite and >= 0, got {eps!r}", code="INVALID_ARGUMENT")
    base_scale = _check_finite(scale, "scale", op)
    sq = base_scale if scale_q is None else _check_finite(scale_q, "scale_q", op)
    sk = base_scale if scale_k is None else _check_finite(scale_k, "scale_k", op)

    if qt.ndim != 4 or qt.shape[3] < 2 or (qt.shape[3] % 2) != 0 or kt.ndim != 4 or kt.shape[3] != qt.shape[3]:
        raise _ffi.FireError(
            f"{op}: expected 4D q and k with matching positive even last dim, got q={tuple(qt.shape)} k={tuple(kt.shape)}",
            code="SHAPE_MISMATCH",
        )
    if tuple(c.shape) != tuple(s.shape) or c.ndim < 1 or c.ndim > 4 or c.shape[-1] != qt.shape[3] // 2:
        raise _ffi.FireError(
            f"{op}: incompatible cos={tuple(c.shape)} sin={tuple(s.shape)} for q={tuple(qt.shape)}",
            code="SHAPE_MISMATCH",
        )

    q_dt = str(qt.dtype)
    conj_b = bool(conj)
    dev = str(qt.device)

    if (
        _is_cuda(qt) and str(kt.device) == dev and str(c.device) == dev and str(s.device) == dev
        and str(kt.dtype) == q_dt and qt.shape[0] == kt.shape[0] and qt.shape[1] == kt.shape[1]
        and sq != 0.0 and sk != 0.0 and not c.requires_grad and not s.requires_grad
    ):
        fn = getattr(_ffi.get_lib(), "fire_qk_rope_rms_norm", None)
        if fn is not None:
            c_q = c if str(c.dtype) == q_dt else c.to(dtype=q_dt)
            s_q = s if str(s.dtype) == q_dt else s.to(dtype=q_dt)
            out_k = c_uint64(0)
            h_q = fn(qt._handle, kt._handle, c_q._handle, s_q._handle, eps_f, sq, sk, int(conj_b), byref(out_k))
            q_out, k_out = _ffi.wrap_handles_safe((h_q, out_k.value), Tensor._from_handle)
            return (q_out, k_out)

    from ._fused_transformer import rope_rms_norm

    return (
        rope_rms_norm(qt, c, s, eps=eps_f, scale=sq, conj=conj_b),
        rope_rms_norm(kt, c, s, eps=eps_f, scale=sk, conj=conj_b),
    )


def fp8_quantize(input: Tensor, fp8_dtype: Any, *, transpose: bool = False) -> tuple[Tensor, Tensor]:
    """Quantizes `input` into `(fp8_tensor, inv_scale)` via native `fire_fp8_quantize`."""
    op = "fp8_quantize"
    x = _check_tensor(input, "input", op)
    canon_dt = str(types_surface.normalize_dtype(fp8_dtype))
    if canon_dt not in ("f8e4m3fn", "f8e5m2"):
        raise _ffi.FireError(f"{op}: fp8_dtype must be float8_e4m3fn or float8_e5m2, got {fp8_dtype!r}", code="DTYPE_MISMATCH")
    dt_code = _ffi.parse_dtype(canon_dt)
    fn = getattr(_ffi.get_lib(), "fire_fp8_quantize", None)
    if fn is None:
        raise _ffi.FireError(f"{op}: native symbol 'fire_fp8_quantize' is unavailable", code="BACKEND_UNAVAILABLE")
    out_inv = c_uint64(0)
    h_fp8 = fn(x._handle, dt_code, int(bool(transpose)), byref(out_inv))
    q_out, inv_out = _ffi.wrap_handles_safe((h_fp8, out_inv.value), Tensor._from_handle)
    return (q_out, inv_out)


def fp8_linear(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    out_dtype: Any = None,
) -> Tensor:
    """Dynamic tensorwise FP8 linear transform via native `fire_fp8_linear`."""
    op = "fp8_linear"
    x = _check_tensor(input, "input", op)
    w = _check_tensor(weight, "weight", op)
    b = None if bias is None else _check_tensor(bias, "bias", op)
    if x.ndim < 1 or w.ndim != 2 or x.shape[-1] != w.shape[1]:
        raise _ffi.FireError(
            f"{op}: incompatible shapes input={tuple(x.shape)} weight={tuple(w.shape)}",
            code="SHAPE_MISMATCH",
        )
    if b is not None and (b.ndim != 1 or b.shape[0] != w.shape[0]):
        raise _ffi.FireError(
            f"{op}: bias must be 1D [{w.shape[0]}], got {tuple(b.shape)}",
            code="SHAPE_MISMATCH",
        )
    if out_dtype is None:
        dt_code = -1
    else:
        canon_dt = str(types_surface.normalize_dtype(out_dtype))
        if canon_dt not in ("f16", "bf16", "f32"):
            raise _ffi.FireError(
                f"{op}: out_dtype must be float16, bfloat16, or float32, got {out_dtype!r}",
                code="DTYPE_MISMATCH",
            )
        dt_code = _ffi.parse_dtype(canon_dt)
    fn = getattr(_ffi.get_lib(), "fire_fp8_linear", None)
    if fn is None:
        raise _ffi.FireError(f"{op}: native symbol 'fire_fp8_linear' is unavailable", code="BACKEND_UNAVAILABLE")
    return Tensor._from_handle(fn(x._handle, w._handle, 0 if b is None else b._handle, dt_code))


def fp8_qkv_linear(
    input: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    bias_q: Tensor | None = None,
    bias_k: Tensor | None = None,
    bias_v: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused Q/K/V dynamic FP8 linear projections via native `fire_fp8_qkv_linear`."""
    op = "fp8_qkv_linear"
    x = _check_tensor(input, "input", op)
    wq = _check_tensor(w_q, "w_q", op)
    wk = _check_tensor(w_k, "w_k", op)
    wv = _check_tensor(w_v, "w_v", op)
    bq = None if bias_q is None else _check_tensor(bias_q, "bias_q", op)
    bk = None if bias_k is None else _check_tensor(bias_k, "bias_k", op)
    bv = None if bias_v is None else _check_tensor(bias_v, "bias_v", op)
    if x.ndim < 1 or any(w.ndim != 2 or w.shape[1] != x.shape[-1] for w in (wq, wk, wv)):
        raise _ffi.FireError(
            f"{op}: incompatible shapes input={tuple(x.shape)} w_q={tuple(wq.shape)} w_k={tuple(wk.shape)} w_v={tuple(wv.shape)}",
            code="SHAPE_MISMATCH",
        )
    for b_name, b_t, w_t in (("bias_q", bq, wq), ("bias_k", bk, wk), ("bias_v", bv, wv)):
        if b_t is None:
            continue
        if b_t.ndim != 1 or b_t.shape[0] != w_t.shape[0]:
            raise _ffi.FireError(
                f"{op}: {b_name} must be 1D [{w_t.shape[0]}], got {tuple(b_t.shape)}",
                code="SHAPE_MISMATCH",
            )
        if not types_surface.normalize_dtype(b_t.dtype).is_floating_point:
            raise _ffi.FireError(
                f"{op}: '{b_name}' must have a floating-point dtype, got {b_t.dtype}",
                code="DTYPE_MISMATCH",
            )
        if str(b_t.device) != str(x.device):
            raise _ffi.FireError(
                f"{op}: '{b_name}' device {b_t.device} does not match input device {x.device}",
                code="DEVICE_MISMATCH",
            )
    fn = getattr(_ffi.get_lib(), "fire_fp8_qkv_linear", None)
    if fn is None:
        raise _ffi.FireError(f"{op}: native symbol 'fire_fp8_qkv_linear' is unavailable", code="BACKEND_UNAVAILABLE")
    out_k, out_v = c_uint64(0), c_uint64(0)
    h_q = fn(x._handle, wq._handle, wk._handle, wv._handle, byref(out_k), byref(out_v))
    q, k, v = _ffi.wrap_handles_safe((h_q, out_k.value, out_v.value), Tensor._from_handle)
    return (_add_bias(q, bq), _add_bias(k, bk), _add_bias(v, bv))


Tensor.softcap_cross_entropy = softcap_cross_entropy  # type: ignore[attr-defined]
Tensor.qkv_linear_fp32_grad = qkv_linear_fp32_grad  # type: ignore[attr-defined]
Tensor.fp8_quantize = fp8_quantize  # type: ignore[attr-defined]
Tensor.fp8_linear = fp8_linear  # type: ignore[attr-defined]
Tensor.fp8_qkv_linear = fp8_qkv_linear  # type: ignore[attr-defined]

from ._fused_decode import flash_attn_with_kvcache

__all__ = [
    "softcap_cross_entropy",
    "embedding_cast",
    "qkv_linear_fp32_grad",
    "qk_rope_rms_norm",
    "flash_attn_with_kvcache",
    "fp8_quantize",
    "fp8_linear",
    "fp8_qkv_linear",
]
