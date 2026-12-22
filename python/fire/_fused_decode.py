"""Device-cursor QK RoPE+RMSNorm and FA3-compatible KV-cache attention Python SDK wrappers."""

from __future__ import annotations

from ctypes import byref, c_uint64
import math
from typing import Any

from . import _ffi, memory, ops, types_surface
from .tensor import Tensor


def _check_tensor(val: Any, name: str, op: str) -> Tensor:
    if not isinstance(val, Tensor):
        raise _ffi.FireError(f"{op}: '{name}' must be a Tensor, got {type(val).__name__}", code="INVALID_ARGUMENT")
    return val


def _check_finite(val: Any, name: str, op: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise _ffi.FireError(f"{op}: {name} must be finite, got {val!r}", code="INVALID_ARGUMENT")
    return float(val)


def _zeros_typed(shape: tuple[int, ...], dtype: str, device: str) -> Tensor:
    sh_arr, rank = _ffi.shape_array(shape)
    h = _ffi.get_lib().fire_tensor_full_dtype(sh_arr, rank, 0.0, _ffi.parse_dtype(dtype), _ffi.parse_device(device))
    return Tensor._from_handle(h)


def _parse_window_left(window_size: Any, op: str) -> int:
    if window_size is None:
        return -1
    if _ffi.is_exact_int(window_size):
        return int(window_size)
    if isinstance(window_size, (tuple, list)) and len(window_size) == 2:
        left, right = window_size
        if not (_ffi.is_exact_int(left) and _ffi.is_exact_int(right)):
            raise _ffi.FireError(f"{op}: window_size pair must contain ints, got {window_size!r}", code="INVALID_ARGUMENT")
        if int(right) not in (-1, 0):
            raise _ffi.FireError(
                f"{op}: right window_size must be 0 or -1 for causal KV attention, got {right!r}",
                code="INVALID_ARGUMENT",
            )
        return int(left)
    raise _ffi.FireError(
        f"{op}: window_size must be None, int, or (left, right) tuple, got {window_size!r}",
        code="INVALID_ARGUMENT",
    )


def qk_rope_rms_norm_with_seqlens(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    cache_seqlens: Tensor,
    eps: float = 1e-6,
    *,
    scale: float = 1.0,
    scale_q: float | None = None,
    scale_k: float | None = None,
    conj: bool = False,
) -> tuple[Tensor, Tensor]:
    """Inference-only dual `(Q, K)` RoPE + RMSNorm indexed by device `cache_seqlens` (`[B]`, `i32`)."""
    op = "qk_rope_rms_norm"
    qt = _check_tensor(q, "q", op)
    kt = _check_tensor(k, "k", op)
    c = _check_tensor(cos, "cos", op)
    s = _check_tensor(sin, "sin", op)
    pos = _check_tensor(cache_seqlens, "cache_seqlens", op)

    eps_f = _check_finite(eps, "eps", op)
    if eps_f < 0.0:
        raise _ffi.FireError(f"{op}: eps must be finite and >= 0, got {eps!r}", code="INVALID_ARGUMENT")
    base_scale = _check_finite(scale, "scale", op)
    sq = base_scale if scale_q is None else _check_finite(scale_q, "scale_q", op)
    sk = base_scale if scale_k is None else _check_finite(scale_k, "scale_k", op)
    if memory.is_grad_enabled() and (qt.requires_grad or kt.requires_grad or c.requires_grad or s.requires_grad):
        raise _ffi.FireError(
            f"{op}: cache_seqlens path is inference-only and does not support autograd",
            code="INVALID_ARGUMENT",
        )
    if qt.ndim != 4 or kt.ndim != 4 or qt.shape[0] != kt.shape[0] or qt.shape[1] != kt.shape[1] or qt.shape[3] != kt.shape[3] or qt.shape[3] < 2 or (qt.shape[3] % 2) != 0:
        raise _ffi.FireError(
            f"{op}: expected 4D [B, T, H_q/H_k, D] with positive even D, got q={tuple(qt.shape)} k={tuple(kt.shape)}",
            code="SHAPE_MISMATCH",
        )
    b_dim, t_dim, h_q, d_dim = (int(v) for v in qt.shape)
    h_k = int(kt.shape[2])
    if pos.ndim != 1 or int(pos.shape[0]) != b_dim:
        raise _ffi.FireError(f"{op}: cache_seqlens must be 1D [{b_dim}], got {tuple(pos.shape)}", code="SHAPE_MISMATCH")
    if str(pos.dtype) != "i32":
        raise _ffi.FireError(f"{op}: cache_seqlens must have dtype int32, got {pos.dtype}", code="DTYPE_MISMATCH")
    if tuple(c.shape) != tuple(s.shape) or c.ndim < 2 or c.ndim > 4 or int(c.shape[-1]) != d_dim // 2:
        raise _ffi.FireError(f"{op}: incompatible cos={tuple(c.shape)} sin={tuple(s.shape)} for q={tuple(qt.shape)}", code="SHAPE_MISMATCH")
    if c.ndim == 2:
        t_rot = int(c.shape[0])
    elif c.ndim == 3 and int(c.shape[0]) in (1, b_dim):
        t_rot = int(c.shape[1])
    elif c.ndim == 4 and int(c.shape[0]) in (1, b_dim) and int(c.shape[2]) == 1:
        t_rot = int(c.shape[1])
    else:
        raise _ffi.FireError(f"{op}: incompatible cos/sin shape {tuple(c.shape)} for batch {b_dim}", code="SHAPE_MISMATCH")

    dev, q_dt = str(qt.device), str(qt.dtype)
    if any(str(t.device) != dev for t in (kt, c, s, pos)):
        raise _ffi.FireError(f"{op}: all tensors must reside on the same device", code="DEVICE_MISMATCH")
    if str(kt.dtype) != q_dt or not types_surface.normalize_dtype(q_dt).is_floating_point:
        raise _ffi.FireError(f"{op}: q and k must have matching floating-point dtype, got {qt.dtype} and {kt.dtype}", code="DTYPE_MISMATCH")

    c_q = c if str(c.dtype) == q_dt else c.to(dtype=q_dt)
    s_q = s if str(s.dtype) == q_dt else s.to(dtype=q_dt)
    conj_b = bool(conj)

    fn = getattr(_ffi.get_lib(), "fire_qk_rope_rms_norm_pos", None)
    if fn is not None:
        out_k = c_uint64(0)
        h_q_out = fn(qt._handle, kt._handle, c_q._handle, s_q._handle, pos._handle, eps_f, sq, sk, int(conj_b), byref(out_k))
        q_out, k_out = _ffi.wrap_handles_safe((h_q_out, out_k.value), Tensor._from_handle)
        return (q_out, k_out)

    if dev == "meta" or b_dim == 0 or t_dim == 0 or (h_q == 0 and h_k == 0):
        return (_zeros_typed(tuple(qt.shape), q_dt, dev), _zeros_typed(tuple(kt.shape), q_dt, dev))
    if t_rot == 0:
        raise _ffi.FireError(f"{op}: cos/sin rotary length T_rot must be > 0", code="OUT_OF_BOUNDS")

    from ._fused_transformer import rope_rms_norm

    seqlens = [int(v) for v in pos.tolist()]
    q_rows: list[Tensor] = []
    k_rows: list[Tensor] = []
    for b, pos_b in enumerate(seqlens):
        if pos_b < 0 or pos_b + t_dim > t_rot:
            raise _ffi.FireError(f"{op}: cache_seqlens[{b}]={pos_b} + T={t_dim} out of range for T_rot={t_rot}", code="OUT_OF_BOUNDS")
        if c_q.ndim == 2:
            c_b = c_q.narrow(0, pos_b, t_dim).unsqueeze(0).unsqueeze(2)
            s_b = s_q.narrow(0, pos_b, t_dim).unsqueeze(0).unsqueeze(2)
        elif c_q.ndim == 3:
            row_b = 0 if int(c_q.shape[0]) == 1 else b
            c_b = c_q.narrow(0, row_b, 1).narrow(1, pos_b, t_dim).unsqueeze(2)
            s_b = s_q.narrow(0, row_b, 1).narrow(1, pos_b, t_dim).unsqueeze(2)
        else:
            row_b = 0 if int(c_q.shape[0]) == 1 else b
            c_b = c_q.narrow(0, row_b, 1).narrow(1, pos_b, t_dim)
            s_b = s_q.narrow(0, row_b, 1).narrow(1, pos_b, t_dim)
        q_rows.append(rope_rms_norm(qt.narrow(0, b, 1), c_b, s_b, eps=eps_f, scale=sq, conj=conj_b))
        k_rows.append(rope_rms_norm(kt.narrow(0, b, 1), c_b, s_b, eps=eps_f, scale=sk, conj=conj_b))
    return (ops.cat(q_rows, dim=0), ops.cat(k_rows, dim=0))


def flash_attn_with_kvcache(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    k: Tensor | None = None,
    v: Tensor | None = None,
    *,
    cache_seqlens: Tensor,
    causal: bool = True,
    window_size: int | tuple[int, int] | None = None,
    scale: float | None = None,
) -> Tensor:
    """FA3-compatible KV-cache attention in `[B, T, H, D]` layout with optional in-place KV append."""
    op = "flash_attn_with_kvcache"
    if (k is None) != (v is None):
        raise _ffi.FireError(f"{op}: k and v must either both be provided or both be None", code="INVALID_ARGUMENT")
    qt = _check_tensor(q, "q", op)
    kc = _check_tensor(k_cache, "k_cache", op)
    vc = _check_tensor(v_cache, "v_cache", op)
    pos = _check_tensor(cache_seqlens, "cache_seqlens", op)
    kn = None if k is None else _check_tensor(k, "k", op)
    vn = None if v is None else _check_tensor(v, "v", op)
    window_left = _parse_window_left(window_size, op)
    scale_f = None if scale is None else _check_finite(scale, "scale", op)
    if memory.is_grad_enabled() and any(t is not None and t.requires_grad for t in (qt, kc, vc, kn, vn)):
        raise _ffi.FireError(f"{op}: KV-cache attention is inference-only and does not support autograd", code="INVALID_ARGUMENT")

    if qt.ndim != 4 or kc.ndim != 4 or vc.ndim != 4:
        raise _ffi.FireError(
            f"{op}: expected 4D [B, T, H, D] tensors, got q={tuple(qt.shape)} k_cache={tuple(kc.shape)} v_cache={tuple(vc.shape)}",
            code="SHAPE_MISMATCH",
        )
    b_dim, t_q, h_q, d_dim = (int(x) for x in qt.shape)
    t_max, h_kv = int(kc.shape[1]), int(kc.shape[2])
    if tuple(kc.shape) != tuple(vc.shape) or int(kc.shape[0]) != b_dim or int(kc.shape[3]) != d_dim:
        raise _ffi.FireError(f"{op}: incompatible cache shapes q={tuple(qt.shape)} k_cache={tuple(kc.shape)} v_cache={tuple(vc.shape)}", code="SHAPE_MISMATCH")
    if d_dim == 0 or h_kv == 0 or (h_q % h_kv) != 0:
        raise _ffi.FireError(f"{op}: invalid head layout H_q={h_q}, H_kv={h_kv}, D={d_dim}", code="SHAPE_MISMATCH")
    if pos.ndim != 1 or int(pos.shape[0]) != b_dim:
        raise _ffi.FireError(f"{op}: cache_seqlens must be 1D [{b_dim}], got {tuple(pos.shape)}", code="SHAPE_MISMATCH")
    if str(pos.dtype) != "i32":
        raise _ffi.FireError(f"{op}: cache_seqlens must have dtype int32, got {pos.dtype}", code="DTYPE_MISMATCH")

    dev, q_dt = str(qt.device), str(qt.dtype)
    if not types_surface.normalize_dtype(q_dt).is_floating_point or str(kc.dtype) != q_dt or str(vc.dtype) != q_dt:
        raise _ffi.FireError(f"{op}: q, k_cache, v_cache must share floating-point dtype", code="DTYPE_MISMATCH")
    if any(t is not None and str(t.device) != dev for t in (kc, vc, pos, kn, vn)):
        raise _ffi.FireError(f"{op}: all tensors must reside on the same device", code="DEVICE_MISMATCH")
    if kn is not None and vn is not None:
        if tuple(kn.shape) != (b_dim, t_q, h_kv, d_dim) or tuple(vn.shape) != (b_dim, t_q, h_kv, d_dim):
            raise _ffi.FireError(f"{op}: k/v must have shape {(b_dim, t_q, h_kv, d_dim)}, got {tuple(kn.shape)} and {tuple(vn.shape)}", code="SHAPE_MISMATCH")
        if str(kn.dtype) != q_dt or str(vn.dtype) != q_dt:
            raise _ffi.FireError(f"{op}: k and v dtypes must match q ({q_dt})", code="DTYPE_MISMATCH")

    fn = getattr(_ffi.get_lib(), "fire_flash_attn_with_kvcache", None)
    if fn is not None:
        return Tensor._from_handle(
            fn(
                qt._handle, kc._handle, vc._handle,
                0 if kn is None else kn._handle,
                0 if vn is None else vn._handle,
                pos._handle, int(bool(causal)), int(window_left),
                0 if scale_f is None else 1, 0.0 if scale_f is None else scale_f,
            )
        )

    if dev == "meta" or 0 in qt.shape or t_max == 0:
        return _zeros_typed(tuple(qt.shape), q_dt, dev)
    eff_scale = (1.0 / math.sqrt(d_dim)) if scale_f is None else scale_f
    seqlens = [int(x) for x in pos.tolist()]
    gqa = h_q != h_kv
    win_tokens = (window_left + 1) if (causal and window_left >= 0 and window_left < t_max) else None
    batch_outs: list[Tensor] = []
    for b, pos_b in enumerate(seqlens):
        end_pos = (pos_b + t_q) if kn is not None else pos_b
        if pos_b < 0 or end_pos > t_max:
            raise _ffi.FireError(f"{op}: cache range [{pos_b}, {end_pos}) exceeds capacity {t_max}", code="OUT_OF_BOUNDS")
        if kn is not None and vn is not None:
            kc.narrow(0, b, 1).narrow(1, pos_b, t_q).copy_(kn.narrow(0, b, 1))
            vc.narrow(0, b, 1).narrow(1, pos_b, t_q).copy_(vn.narrow(0, b, 1))
        if end_pos == 0:
            batch_outs.append(_zeros_typed((1, t_q, h_q, d_dim), q_dt, dev))
            continue
        q_b = qt.narrow(0, b, 1).transpose(1, 2)
        k_b = kc.narrow(0, b, 1).narrow(1, 0, end_pos).transpose(1, 2)
        v_b = vc.narrow(0, b, 1).narrow(1, 0, end_pos).transpose(1, 2)
        if not causal:
            out_b = ops.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=False, enable_gqa=gqa, scale=eff_scale)
        elif t_q == 1:
            start_k = 0 if win_tokens is None else max(0, end_pos - win_tokens)
            out_b = ops.scaled_dot_product_attention(
                q_b, k_b.narrow(2, start_k, end_pos - start_k), v_b.narrow(2, start_k, end_pos - start_k),
                is_causal=False, enable_gqa=gqa, scale=eff_scale,
            )
        elif pos_b == 0 and kn is not None:
            out_b = ops.scaled_dot_product_attention(
                q_b, k_b, v_b, is_causal=True, enable_gqa=gqa, window_size=win_tokens, scale=eff_scale,
            )
        else:
            steps: list[Tensor] = []
            for qi in range(t_q):
                key_end = min(pos_b + qi + 1, end_pos)
                if key_end == 0:
                    steps.append(_zeros_typed((1, h_q, 1, d_dim), q_dt, dev))
                    continue
                start_k = 0 if win_tokens is None else max(0, key_end - win_tokens)
                steps.append(ops.scaled_dot_product_attention(
                    q_b.narrow(2, qi, 1), k_b.narrow(2, start_k, key_end - start_k), v_b.narrow(2, start_k, key_end - start_k),
                    is_causal=False, enable_gqa=gqa, scale=eff_scale,
                ))
            out_b = ops.cat(steps, dim=2)
        batch_outs.append(out_b.transpose(1, 2))
    return ops.cat(batch_outs, dim=0)


__all__ = ["flash_attn_with_kvcache", "qk_rope_rms_norm_with_seqlens"]
