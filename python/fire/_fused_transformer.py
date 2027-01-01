"""Device-agnostic fused transformer primitives with automatic CUDA fast-path dispatch."""

from __future__ import annotations

import collections
import functools
import math
from typing import Any, Iterable, Iterator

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

def _linear_general(input: Tensor, weight: Tensor, bias: Tensor | None, *, fp32_out: bool) -> Tensor:
    in_dt = str(input.dtype)
    if fp32_out or (in_dt in ("f16", "bf16") and str(weight.dtype) == "f32"):
        x_m = input if in_dt == "f32" else input.float()
        w_m = weight if str(weight.dtype) == "f32" else weight.float()
        out = x_m.matmul(w_m.transpose(-2, -1))
        if not fp32_out and str(out.dtype) != in_dt:
            out = out.to(dtype=in_dt)
    else:
        w_act = weight if str(weight.dtype) == in_dt else weight.to(dtype=in_dt)
        out = input.matmul(w_act.transpose(-2, -1))
    if bias is not None:
        b = bias if str(bias.dtype) == str(out.dtype) else bias.to(dtype=str(out.dtype))
        out = out + b
    return out

def linear_fp32_grad(
    input: Tensor, weight: Tensor, bias: Tensor | None = None, *, fp32_out: bool = False
) -> Tensor:
    """Linear transform preserving FP32 master weights and gradients, using fused CUDA kernels when eligible."""
    x = _check_tensor(input, "input", "linear_fp32_grad")
    w = _check_tensor(weight, "weight", "linear_fp32_grad")
    if bias is not None:
        bias = _check_tensor(bias, "bias", "linear_fp32_grad")
    if w.ndim != 2 or x.ndim < 1 or x.shape[-1] != w.shape[1]:
        raise _ffi.FireError(
            f"linear_fp32_grad: incompatible shapes input={tuple(x.shape)} weight={tuple(w.shape)}",
            code="SHAPE_MISMATCH",
        )
    cast = _autocast_input(x, w)
    if cast is not x:  # Float8Linear rule: under autocast fp32_out promotes only f16 outputs
        fp32_out, x = fp32_out and str(cast.dtype) == "f16", cast
    if _is_cuda(x) and _is_cuda(w) and str(x.device) == str(w.device) and str(x.dtype) in ("f16", "bf16") and str(w.dtype) == "f32":
        out = x.linear_fp32_grad(w, bool(fp32_out))
        if bias is not None:
            b = bias if str(bias.dtype) == str(out.dtype) else bias.to(dtype=str(out.dtype))
            out = out + b
        return out
    return _linear_general(x, w, bias, fp32_out=bool(fp32_out))

def matmul_fp32_out(input: Tensor, other: Tensor) -> Tensor:
    """Matrix multiplication with FP32 accumulation and output, using CUDA FP16/BF16 tensor cores when eligible."""
    a = _check_tensor(input, "input", "matmul_fp32_out")
    b = _check_tensor(other, "other", "matmul_fp32_out")
    if _is_cuda(a) and _is_cuda(b) and str(a.device) == str(b.device) and str(a.dtype) in ("f16", "bf16") and str(a.dtype) == str(b.dtype):
        if a.ndim == 2 and b.ndim == 2:
            return a.matmul_fp32_out(b)
        if a.ndim >= 3 and b.ndim == 2 and a.shape[-1] == b.shape[0]:
            src = a if _is_contiguous(a) else a.contiguous()
            flat = src.reshape(math.prod(a.shape[:-1]), a.shape[-1])
            return flat.matmul_fp32_out(b).reshape(*a.shape[:-1], b.shape[1])
    return a.float() @ b.float()

def relu2(input: Tensor) -> Tensor:
    """Computes `ReLU(input)^2` with CUDA fusion when eligible."""
    x = _check_tensor(input, "input", "relu2")
    if _is_cuda(x) and str(x.dtype) in ("f16", "bf16", "f32"):
        return x.relu2()
    if str(x.dtype) == "f16":
        return ops.relu(x.float()).square().to(dtype="f16")
    return ops.relu(x).square()

def scaled_relu2(input: Tensor) -> Tensor:
    """Computes `(ReLU(input) * 0.5)^2` with FP16-safe scaling and CUDA fusion when eligible."""
    x = _check_tensor(input, "input", "scaled_relu2")
    if _is_cuda(x) and str(x.dtype) in ("f16", "bf16", "f32"):
        return x.scaled_relu2()
    if str(x.dtype) == "f16":
        return (ops.relu(x.float()) * 0.5).square().to(dtype="f16")
    return (ops.relu(x) * 0.5).square()

def mlp_residual4(stream: Tensor, projection: Tensor) -> Tensor:
    """Adds `4.0 * projection` to `stream`, using fused CUDA residual accumulation when eligible."""
    s = _check_tensor(stream, "stream", "mlp_residual4")
    p = _check_tensor(projection, "projection", "mlp_residual4")
    if tuple(s.shape) != tuple(p.shape):
        raise _ffi.FireError(
            f"mlp_residual4: shape mismatch stream={tuple(s.shape)} projection={tuple(p.shape)}",
            code="SHAPE_MISMATCH",
        )
    if _is_cuda(s) and _is_cuda(p) and str(s.device) == str(p.device) and str(s.dtype) in ("f32", "bf16", "f16") and str(p.dtype) in ("f16", "bf16", "f32"):
        return s.mlp_residual4(p)
    proj = p if str(p.dtype) == str(s.dtype) else p.to(dtype=str(s.dtype))
    return s + proj * 4.0

def residual_rms_norm(
    stream: Tensor, branch: Tensor, eps: float = 1e-5, *, out_dtype: Any = None
) -> tuple[Tensor, Tensor]:
    """Computes `(stream + branch, rms_norm(stream + branch, eps))` with fused CUDA dispatch when eligible."""
    s = _check_tensor(stream, "stream", "residual_rms_norm")
    br = _check_tensor(branch, "branch", "residual_rms_norm")
    if tuple(s.shape) != tuple(br.shape) or s.ndim < 1 or s.shape[-1] < 1:
        raise _ffi.FireError(
            f"residual_rms_norm: invalid shapes stream={tuple(s.shape)} branch={tuple(br.shape)}",
            code="SHAPE_MISMATCH",
        )
    s_dt, br_dt = str(s.dtype), str(br.dtype)
    tgt_dt = None if out_dtype is None else str(types_surface.normalize_dtype(out_dtype))
    eff_dt = br_dt if (tgt_dt is None and s_dt == "f32" and br_dt in ("f16", "bf16")) else tgt_dt
    if _is_cuda(s) and _is_cuda(br) and str(s.device) == str(br.device) and (
        (s_dt == "f32" and br_dt in ("f16", "f32") and eff_dt == "f16")
        or (s_dt == "f32" and br_dt == "bf16" and eff_dt == "bf16")
        or (s_dt == "bf16" and br_dt in ("bf16", "f32") and eff_dt in (None, "bf16"))
        or (s_dt == "f16" and br_dt in ("f16", "f32") and eff_dt in (None, "f16"))
    ):
        return s.residual_rms768(br, float(eps))
    b = br if br_dt == s_dt else br.to(dtype=s_dt)
    res = s + b
    normed = ops.rms_norm(res, None, eps=float(eps))
    if eff_dt is not None and str(normed.dtype) != eff_dt:
        normed = normed.to(dtype=eff_dt)
    return res, normed

def mix_rms_norm(
    stream: Tensor, branch: Tensor, scale_stream: Tensor | float, scale_branch: Tensor | float,
    eps: float = 1e-5, *, out_dtype: Any = None,
) -> tuple[Tensor, Tensor]:
    """Computes `(scale_stream * stream + scale_branch * branch, rms_norm(..., eps))` with CUDA fusion."""
    s = _check_tensor(stream, "stream", "mix_rms_norm")
    br = _check_tensor(branch, "branch", "mix_rms_norm")
    if tuple(s.shape) != tuple(br.shape) or s.ndim < 1 or s.shape[-1] < 1:
        raise _ffi.FireError(
            f"mix_rms_norm: invalid shapes stream={tuple(s.shape)} branch={tuple(br.shape)}",
            code="SHAPE_MISMATCH",
        )
    s_dt, br_dt = str(s.dtype), str(br.dtype)
    tgt_dt = None if out_dtype is None else str(types_surface.normalize_dtype(out_dtype))
    if (
        _is_cuda(s) and _is_cuda(br)
        and isinstance(scale_stream, Tensor) and isinstance(scale_branch, Tensor)
        and str(s.device) == str(br.device) == str(scale_stream.device) == str(scale_branch.device)
        and scale_stream.ndim == 0 and scale_branch.ndim == 0
        and str(scale_stream.dtype) in ("f32", "bf16", "f16") and str(scale_branch.dtype) in ("f32", "bf16", "f16")
        and (
            (s_dt == "f32" and br_dt == "f32" and tgt_dt in (None, "f16"))
            or (s_dt == "bf16" and br_dt in ("bf16", "f32") and tgt_dt in (None, "bf16"))
            or (s_dt == "f16" and br_dt in ("f16", "f32") and tgt_dt in (None, "f16"))
        )
    ):
        return s.mix_rms768(br, scale_stream, scale_branch, float(eps))
    b = br if br_dt == s_dt else br.to(dtype=s_dt)
    sa = scale_stream.to(dtype=s_dt) if isinstance(scale_stream, Tensor) and str(scale_stream.dtype) != s_dt else scale_stream
    sb = scale_branch.to(dtype=s_dt) if isinstance(scale_branch, Tensor) and str(scale_branch.dtype) != s_dt else scale_branch
    res = s * sa + b * sb
    normed = ops.rms_norm(res, None, eps=float(eps))
    eff_dt = "f16" if (tgt_dt is None and s_dt == "f32" and br_dt in ("f16", "f32")) else tgt_dt
    if eff_dt is not None and str(normed.dtype) != eff_dt:
        normed = normed.to(dtype=eff_dt)
    return res, normed

def logit_softcap(logits: Tensor, cap: float = 15.0) -> Tensor:
    """Applies `cap * tanh(logits.float() / cap)`, using fused CUDA `softcap15` for FP16/BF16 cap=15."""
    x = _check_tensor(logits, "logits", "logit_softcap")
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(float(cap)) or float(cap) <= 0.0:
        raise _ffi.FireError(f"logit_softcap: cap must be finite and > 0, got {cap!r}", code="INVALID_ARGUMENT")
    c = float(cap)
    if _is_cuda(x) and str(x.dtype) in ("f16", "bf16") and c == 15.0:
        return x.softcap15()
    return (x.float() / c).tanh() * c

def rope_rms_norm(
    input: Tensor, cos: Tensor, sin: Tensor, weight: Tensor | None = None,
    eps: float = 1e-6, *, scale: float = 1.0, conj: bool = False,
) -> Tensor:
    """Applies fused half-split RoPE followed by RMSNorm and scalar `scale`."""
    x = _check_tensor(input, "input", "rope_rms_norm")
    c = _check_tensor(cos, "cos", "rope_rms_norm")
    s = _check_tensor(sin, "sin", "rope_rms_norm")
    if weight is not None:
        weight = _check_tensor(weight, "weight", "rope_rms_norm")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise _ffi.FireError(f"rope_rms_norm: eps must be finite and >= 0, got {eps!r}", code="INVALID_ARGUMENT")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
        raise _ffi.FireError(f"rope_rms_norm: scale must be finite, got {scale!r}", code="INVALID_ARGUMENT")
    if x.ndim != 4 or x.shape[3] < 2 or (x.shape[3] % 2) != 0:
        raise _ffi.FireError(
            f"rope_rms_norm: expected 4D input with positive even last dim, got {tuple(x.shape)}",
            code="SHAPE_MISMATCH",
        )
    if tuple(c.shape) != tuple(s.shape) or c.ndim < 1 or c.ndim > 4 or c.shape[-1] != x.shape[3] // 2:
        raise _ffi.FireError(
            f"rope_rms_norm: incompatible cos={tuple(c.shape)} sin={tuple(s.shape)} for input={tuple(x.shape)}",
            code="SHAPE_MISMATCH",
        )
    if str(c.dtype) != str(x.dtype):
        c = c.to(dtype=str(x.dtype))
    if str(s.dtype) != str(x.dtype):
        s = s.to(dtype=str(x.dtype))
    eps_f, scale_f, conj_b = float(eps), float(scale), bool(conj)
    if weight is None and not c.requires_grad and not s.requires_grad and scale_f != 0.0:
        return x.rope_rms_norm(c, s, eps_f, scale_f, conj_b)
    half = x.shape[3] // 2
    x1, x2 = x[..., :half], x[..., half:]
    if conj_b:
        r1, r2 = x1 * c + x2 * s, x2 * c - x1 * s
    else:
        r1, r2 = x1 * c - x2 * s, x1 * s + x2 * c
    rot = ops.cat([r1, r2], dim=3)
    w = None if weight is None else (weight if str(weight.dtype) == str(x.dtype) else weight.to(dtype=str(x.dtype)))
    normed = ops.rms_norm(rot, w, eps=eps_f)
    return normed if scale_f == 1.0 else normed * scale_f

def sigmoid_gated_add(input: Tensor, value_embed: Tensor, gate_logits: Tensor, scale: float = 3.0) -> Tensor:
    """Computes `input + (scale * sigmoid(gate_logits)).unsqueeze(-1) * value_embed` with CUDA fusion."""
    v = _check_tensor(input, "input", "sigmoid_gated_add")
    ve = _check_tensor(value_embed, "value_embed", "sigmoid_gated_add")
    gl = _check_tensor(gate_logits, "gate_logits", "sigmoid_gated_add")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
        raise _ffi.FireError(f"sigmoid_gated_add: scale must be finite, got {scale!r}", code="INVALID_ARGUMENT")
    if tuple(v.shape) != tuple(ve.shape) or v.ndim < 2 or v.shape[-1] < 1 or tuple(gl.shape) != tuple(v.shape[:-1]):
        raise _ffi.FireError(f"sigmoid_gated_add: invalid shapes input={tuple(v.shape)} value_embed={tuple(ve.shape)} gate_logits={tuple(gl.shape)}", code="SHAPE_MISMATCH")
    s, v_dt, ve_dt, g_dt = float(scale), str(v.dtype), str(ve.dtype), str(gl.dtype)
    if _is_cuda(v) and _is_cuda(ve) and _is_cuda(gl) and str(v.device) == str(ve.device) == str(gl.device) and v_dt == ve_dt and v_dt in ("f16", "bf16", "f32") and g_dt in ("f16", "bf16", "f32"):
        return v.sigmoid_gated_add(ve, gl, s)
    g = ops.sigmoid(gl)
    g = g if s == 1.0 else g * s
    g = g if str(g.dtype) == v_dt else g.to(dtype=v_dt)
    ve_c = ve if ve_dt == v_dt else ve.to(dtype=v_dt)
    return v + g.unsqueeze(-1) * ve_c

def _iter_modules(root: Any) -> Iterator[Any]:
    seen: set[int] = set()
    modules_fn = getattr(root, "modules", None)
    if callable(modules_fn):
        for layer in modules_fn():
            if id(layer) not in seen:
                seen.add(id(layer))
                yield layer
        return
    queue = collections.deque([root])
    while queue:
        cur = queue.popleft()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        yield cur
        iter_children = getattr(cur, "_iter_children", None)
        if callable(iter_children):
            for _, child in iter_children():
                queue.append(child)

def _fp32_weight_linear_forward(layer: Any, x: Tensor, *, fp32_out: bool) -> Tensor:
    # Its own fallback is _linear_general, so f32 inputs can reach the autocast fast path.
    return linear_fp32_grad(x, layer.weight, getattr(layer, "bias", None), fp32_out=fp32_out)

def install_fp32_linear_weights(module: Any, *, fp32_out_modules: Iterable[Any] = ()) -> int:
    """Patches `nn.Linear` submodules with FP32 weights to route inputs through `linear_fp32_grad`."""
    from . import nn

    fp32_ids = {id(m) for m in fp32_out_modules}
    patched = 0
    for layer in _iter_modules(module):
        if isinstance(layer, nn.Linear):
            w = getattr(layer, "weight", None)
            if isinstance(w, Tensor) and str(w.dtype) == "f32":
                layer.forward = functools.partial(
                    _fp32_weight_linear_forward, layer, fp32_out=(id(layer) in fp32_ids)
                )
                patched += 1
    return patched

from ._fused_transformer_v2 import (
    _autocast_input,
    embedding_cast, flash_attn_with_kvcache, fp8_linear, fp8_qkv_linear, fp8_quantize, qk_rope_rms_norm, qkv_linear_fp32_grad, softcap_cross_entropy,
)

__all__ = [
    "linear_fp32_grad", "matmul_fp32_out", "relu2", "scaled_relu2", "mlp_residual4",
    "residual_rms_norm", "mix_rms_norm", "logit_softcap", "rope_rms_norm",
    "sigmoid_gated_add", "install_fp32_linear_weights",
    "softcap_cross_entropy", "embedding_cast", "qkv_linear_fp32_grad", "qk_rope_rms_norm", "flash_attn_with_kvcache", "fp8_quantize", "fp8_linear", "fp8_qkv_linear",
]
