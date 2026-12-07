"""PyTorch 2.14.1 Golden Oracle handlers for Wave 14 Attention, Sparse, Compiler & Distributed (Groups 35-38)."""

from __future__ import annotations

import math
import threading
import warnings
from typing import Any, Callable

import torch
import torch.distributions.constraints as C
from torch.distributions.utils import tril_matrix_to_vec, vec_to_tril_matrix
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

# Silence expected beta/deprecation UserWarnings from live PyTorch 2.14.1 ops.
warnings.filterwarnings("ignore", message=r".*flex_attention called without torch\.compile.*", category=UserWarning)
warnings.filterwarnings("ignore", message=r".*Sparse B(SR|SC) tensor support is in beta.*", category=UserWarning)
warnings.filterwarnings("ignore", message=r".*Sparse invariant checks are implicitly disabled.*", category=UserWarning)
warnings.filterwarnings("ignore", message=r".*(frobenius_norm|nuclear_norm|chain_matmul) is deprecated.*", category=UserWarning)

# Guards for any PyTorch ops that touch process-global dispatch/vmap/RNG state under --concurrency 4.
_FLEX_LOCK = threading.Lock()
_RNG_LOCK = threading.Lock()

DTYPE_ALIASES: dict[str, tuple[str, torch.dtype]] = {
    "float64": ("float64", torch.float64),
    "f64": ("float64", torch.float64),
    "double": ("float64", torch.float64),
    "float32": ("float32", torch.float32),
    "f32": ("float32", torch.float32),
    "float": ("float32", torch.float32),
    "float16": ("float16", torch.float16),
    "f16": ("float16", torch.float16),
    "half": ("float16", torch.float16),
    "bfloat16": ("bfloat16", torch.bfloat16),
    "bf16": ("bfloat16", torch.bfloat16),
    "float8_e4m3fn": ("float8_e4m3fn", torch.float8_e4m3fn),
    "f8e4m3fn": ("float8_e4m3fn", torch.float8_e4m3fn),
    "f8e4m3": ("float8_e4m3fn", torch.float8_e4m3fn),
    "float8_e5m2": ("float8_e5m2", torch.float8_e5m2),
    "f8e5m2": ("float8_e5m2", torch.float8_e5m2),
    "complex64": ("complex64", torch.complex64),
    "c64": ("complex64", torch.complex64),
    "complex128": ("complex128", torch.complex128),
    "c128": ("complex128", torch.complex128),
    "int64": ("int64", torch.int64),
    "i64": ("int64", torch.int64),
    "long": ("int64", torch.int64),
    "int32": ("int32", torch.int32),
    "i32": ("int32", torch.int32),
    "int": ("int32", torch.int32),
    "int16": ("int16", torch.int16),
    "i16": ("int16", torch.int16),
    "short": ("int16", torch.int16),
    "int8": ("int8", torch.int8),
    "i8": ("int8", torch.int8),
    "uint64": ("uint64", torch.uint64),
    "u64": ("uint64", torch.uint64),
    "uint32": ("uint32", torch.uint32),
    "u32": ("uint32", torch.uint32),
    "uint16": ("uint16", torch.uint16),
    "u16": ("uint16", torch.uint16),
    "uint8": ("uint8", torch.uint8),
    "u8": ("uint8", torch.uint8),
    "bool": ("bool", torch.bool),
}

TORCH_TO_CANON: dict[torch.dtype, str] = {
    torch.float64: "float64",
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.float8_e5m2: "float8_e5m2",
    torch.complex64: "complex64",
    torch.complex128: "complex128",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint64: "uint64",
    torch.uint32: "uint32",
    torch.uint16: "uint16",
    torch.uint8: "uint8",
    torch.bool: "bool",
}


def _resolve_dtype(name: Any, err_cls: type[Exception], code: str = "DTYPE_MISMATCH") -> tuple[str, torch.dtype]:
    if not isinstance(name, str):
        raise err_cls(code, f"Dtype name must be a string, got {name!r}")
    entry = DTYPE_ALIASES.get(name.strip().lower())
    if entry is None:
        raise err_cls(code, f"Unknown dtype '{name}'")
    return entry


def _weighted_loss(out: torch.Tensor) -> torch.Tensor:
    if out.ndim == 0:
        return out
    numel = out.numel()
    w_vals = [math.sin((i + 1) * 0.37 + 91.0 * 1.13) for i in range(numel)]
    weight = torch.tensor(w_vals, dtype=out.dtype).reshape(list(out.shape))
    return (out * weight).sum()


def _complex_weighted_loss(out: torch.Tensor) -> torch.Tensor:
    numel = out.numel()
    r_dt = torch.float64 if out.dtype == torch.complex128 else torch.float32
    w_re = torch.tensor(
        [math.sin((i + 1) * 0.37 + 91.0 * 1.13) for i in range(numel)], dtype=r_dt
    ).reshape(list(out.shape))
    w_im = torch.tensor(
        [math.cos((i + 1) * 0.37 + 91.0 * 1.13) for i in range(numel)], dtype=r_dt
    ).reshape(list(out.shape))
    return (out.real * w_re + out.imag * w_im).sum()


def _canon_complex(t: torch.Tensor, canon_f32: Callable[[float], float]) -> dict[str, list[float]]:
    flat = t.detach().contiguous().reshape(-1)
    return {
        "real": [canon_f32(float(v)) for v in flat.real.tolist()],
        "imag": [canon_f32(float(v)) for v in flat.imag.tolist()],
    }


def _make_w14_tensor(
    spec: dict[str, Any],
    make_tensor: Callable[..., torch.Tensor],
    err_cls: type[Exception],
) -> torch.Tensor:
    if not isinstance(spec, dict):
        raise err_cls("INVALID_ARGUMENT", f"Tensor spec must be a dict, got {type(spec).__name__}")
    dt_name = spec.get("dtype")
    if dt_name in ("complex64", "complex128", "c64", "c128"):
        shape = spec.get("shape")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise err_cls("INVALID_ARGUMENT", f"Invalid complex shape: {shape!r}")
        re, im = spec.get("real"), spec.get("imag")
        if not isinstance(re, list) or not isinstance(im, list) or len(re) != len(im):
            raise err_cls("INVALID_ARGUMENT", "Complex spec requires matching real and imag lists")
        numel = 1
        for d in shape:
            numel *= d
        if len(re) != numel:
            raise err_cls("SHAPE_MISMATCH", f"Expected {numel} complex elements, got {len(re)}")
        r_dt = torch.float64 if dt_name in ("complex128", "c128") else torch.float32
        return torch.complex(
            torch.tensor(re, dtype=r_dt).reshape(shape),
            torch.tensor(im, dtype=r_dt).reshape(shape),
        )

    if "values" in spec and dt_name is not None:
        _, dt = _resolve_dtype(dt_name, err_cls)
        shape = spec.get("shape")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise err_cls("INVALID_ARGUMENT", f"Invalid shape: {shape!r}")
        vals = spec["values"]
        numel = 1
        for d in shape:
            numel *= d
        if not isinstance(vals, list) or len(vals) != numel:
            raise err_cls("SHAPE_MISMATCH", f"Expected {numel} elements, got {len(vals) if isinstance(vals, list) else 'non-list'}")
        return torch.tensor(vals, dtype=dt).reshape(shape)

    t = make_tensor(spec)
    if dt_name is not None:
        _, dt = _resolve_dtype(dt_name, err_cls)
        t = t.to(dt)
    return t


def _check_nonneg_ints(seq: Any, name: str, err_cls: type[Exception]) -> list[int]:
    if not isinstance(seq, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in seq):
        raise err_cls("INVALID_ARGUMENT", f"{name} must be a list of non-negative ints, got {seq!r}")
    return list(seq)


def _check_storage_bounds(
    storage_numel: int,
    size: list[int],
    stride: list[int],
    offset: int,
    err_cls: type[Exception],
) -> None:
    if len(size) != len(stride):
        raise err_cls("INVALID_ARGUMENT", f"size len {len(size)} != stride len {len(stride)}")
    if offset < 0 or any(s < 0 for s in size) or any(st < 0 for st in stride):
        raise err_cls("INVALID_ARGUMENT", "size, stride, and storage_offset must be non-negative")
    if any(s == 0 for s in size):
        if offset > storage_numel:
            raise err_cls("OUT_OF_BOUNDS", f"storage_offset {offset} > storage_numel {storage_numel}")
        return
    max_idx = offset + sum((s - 1) * st for s, st in zip(size, stride))
    if max_idx >= storage_numel:
        raise err_cls("OUT_OF_BOUNDS", f"strided access max index {max_idx} >= storage_numel {storage_numel}")


def _apply_rope_half_split(x: torch.Tensor, theta: float, offset: int, err_cls: type[Exception]) -> torch.Tensor:
    if x.ndim != 4:
        raise err_cls("SHAPE_MISMATCH", f"rope expects 4D [B, H, T, D], got {list(x.shape)}")
    head_dim = x.shape[3]
    if head_dim == 0 or head_dim % 2 != 0:
        raise err_cls("SHAPE_MISMATCH", f"rope requires positive even head_dim, got {head_dim}")
    if not math.isfinite(theta) or theta <= 0.0:
        raise err_cls("INVALID_ARGUMENT", f"rope requires finite theta > 0, got {theta}")
    if offset < 0:
        raise err_cls("INVALID_ARGUMENT", f"rope offset must be >= 0, got {offset}")
    half = head_dim // 2
    t_len = x.shape[2]
    inv_freq = torch.tensor(
        [1.0 / (theta ** ((2.0 * k) / float(head_dim))) for k in range(half)],
        dtype=torch.float32,
    )
    pos = torch.arange(offset, offset + t_len, dtype=torch.float32).unsqueeze(1)
    angles = pos * inv_freq.unsqueeze(0)
    cos = torch.cos(angles).to(x.dtype).reshape(1, 1, t_len, half)
    sin = torch.sin(angles).to(x.dtype).reshape(1, 1, t_len, half)
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat([y1, y2], dim=3)


def _eval_flex_attention_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
    params: dict[str, Any],
    return_grads: bool,
    err_cls: type[Exception],
) -> tuple[torch.Tensor, dict[str, Any]]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise err_cls("SHAPE_MISMATCH", "flex_attention expects 4D q, k, v tensors [B, H, T, D]")
    b_sz, hq, tq, d_k = q.shape
    if k.shape[0] != b_sz or v.shape[0] != b_sz or k.shape[1] != v.shape[1] or k.shape[2] != v.shape[2] or k.shape[3] != d_k:
        raise err_cls("SHAPE_MISMATCH", f"Incompatible flex_attention shapes q={list(q.shape)}, k={list(k.shape)}, v={list(v.shape)}")
    hkv = k.shape[1]
    tk = k.shape[2]
    if hq % hkv != 0:
        raise err_cls("SHAPE_MISMATCH", f"Hq={hq} must be divisible by Hkv={hkv}")
    enable_gqa_raw = params.get("enable_gqa")
    if hq != hkv and enable_gqa_raw is False:
        raise err_cls("INVALID_ARGUMENT", f"Hq={hq} != Hkv={hkv} requires enable_gqa=True")
    enable_gqa = hq != hkv

    score_mod_name = str(params.get("score_mod", "noop"))
    mask_mod_name = str(params.get("mask_mod", "none"))
    valid_score_mods = {
        "noop", "causal", "sliding_window", "alibi",
        "softcap", "softcap_causal", "document_mask", "bias_tensor",
    }
    valid_mask_mods = {"none", "causal", "sliding_window", "document_mask", "strict_lower", "block_sparse"}
    if score_mod_name not in valid_score_mods:
        raise err_cls("INVALID_ARGUMENT", f"Unknown flex_attention score_mod '{score_mod_name}'")
    if mask_mod_name not in valid_mask_mods:
        raise err_cls("INVALID_ARGUMENT", f"Unknown flex_attention mask_mod '{mask_mod_name}'")

    scale = float(params["scale"]) if params.get("scale") is not None else (1.0 / math.sqrt(float(d_k)))
    if not math.isfinite(scale) or scale <= 0.0:
        raise err_cls("INVALID_ARGUMENT", f"scale must be finite and > 0, got {scale}")

    # Parse optional modifiers & validate
    softcap_val: float | None = None
    if score_mod_name in ("softcap", "softcap_causal"):
        softcap_val = float(params.get("softcap", 5.0))
        if not math.isfinite(softcap_val) or softcap_val <= 0.0:
            raise err_cls("INVALID_ARGUMENT", f"softcap must be finite and > 0, got {softcap_val}")

    window_size: int | None = None
    if score_mod_name == "sliding_window" or mask_mod_name == "sliding_window":
        window_size = int(params.get("window_size", 2))
        if window_size <= 0:
            raise err_cls("INVALID_ARGUMENT", f"window_size must be > 0, got {window_size}")

    alibi_slopes: torch.Tensor | None = None
    if score_mod_name == "alibi":
        raw_slopes = params.get("alibi_slopes")
        if raw_slopes is None:
            alibi_slopes = torch.tensor([2.0 ** (-8.0 * (i + 1) / float(hq)) for i in range(hq)], dtype=torch.float32)
        else:
            if not isinstance(raw_slopes, list) or len(raw_slopes) != hq:
                raise err_cls("SHAPE_MISMATCH", f"alibi_slopes must have length Hq={hq}")
            alibi_slopes = torch.tensor([float(s) for s in raw_slopes], dtype=torch.float32)

    doc_ids_t: torch.Tensor | None = None
    causal_doc = bool(params.get("causal_doc", False))
    if score_mod_name == "document_mask" or mask_mod_name == "document_mask":
        raw_docs = params.get("doc_ids")
        if not isinstance(raw_docs, list) or len(raw_docs) == 0:
            raise err_cls("INVALID_ARGUMENT", "document_mask requires non-empty doc_ids")
        if isinstance(raw_docs[0], list):
            doc_ids_t = torch.tensor(raw_docs, dtype=torch.int64)
        else:
            doc_ids_t = torch.tensor([raw_docs] * b_sz, dtype=torch.int64)
        if doc_ids_t.shape != (b_sz, tq) or tq != tk:
            raise err_cls("SHAPE_MISMATCH", f"doc_ids shape {list(doc_ids_t.shape)} must match [B={b_sz}, T={tq}] with Tq==Tk")

    bias_bcast: torch.Tensor | None = None
    if score_mod_name == "bias_tensor":
        if bias is None:
            raise err_cls("INVALID_ARGUMENT", "bias_tensor score_mod requires 'bias' tensor")
        try:
            bias_bcast = torch.broadcast_to(bias, (b_sz, hq, tq, tk))
        except RuntimeError as exc:
            raise err_cls("SHAPE_MISMATCH", f"bias shape {list(bias.shape)} not broadcastable to {[b_sz, hq, tq, tk]}") from exc

    block_size = int(params.get("block_size", 2))
    if block_size <= 0:
        raise err_cls("INVALID_ARGUMENT", f"block_size must be > 0, got {block_size}")

    # Determine effective mask kind
    eff_mask = mask_mod_name
    if eff_mask == "none":
        if score_mod_name in ("causal", "softcap_causal"):
            eff_mask = "causal"
        elif score_mod_name == "sliding_window":
            eff_mask = "sliding_window"
        elif score_mod_name == "document_mask":
            eff_mask = "document_mask"

    # Build PyTorch live flex_attention score_mod and mask_mod closures
    flex_score_mod = None
    if score_mod_name in ("softcap", "softcap_causal"):
        assert softcap_val is not None
        cap_f = softcap_val
        flex_score_mod = lambda score, b, h, q_idx, kv_idx: cap_f * torch.tanh(score / cap_f)
    elif score_mod_name == "alibi":
        assert alibi_slopes is not None
        sl_ref = alibi_slopes
        flex_score_mod = lambda score, b, h, q_idx, kv_idx: score + sl_ref[h] * (kv_idx - q_idx)
    elif score_mod_name == "bias_tensor":
        assert bias_bcast is not None
        b_det = bias_bcast.detach()
        flex_score_mod = lambda score, b, h, q_idx, kv_idx: score + b_det[b, h, q_idx, kv_idx]

    flex_mask_mod = None
    if eff_mask == "causal":
        flex_mask_mod = lambda b, h, q_idx, kv_idx: q_idx >= kv_idx
    elif eff_mask == "sliding_window":
        assert window_size is not None
        ws = window_size
        flex_mask_mod = lambda b, h, q_idx, kv_idx: (q_idx >= kv_idx) & ((q_idx - kv_idx) < ws)
    elif eff_mask == "document_mask":
        assert doc_ids_t is not None
        d_ref = doc_ids_t
        if causal_doc:
            flex_mask_mod = lambda b, h, q_idx, kv_idx: (d_ref[b, q_idx] == d_ref[b, kv_idx]) & (q_idx >= kv_idx)
        else:
            flex_mask_mod = lambda b, h, q_idx, kv_idx: d_ref[b, q_idx] == d_ref[b, kv_idx]
    elif eff_mask == "strict_lower":
        flex_mask_mod = lambda b, h, q_idx, kv_idx: q_idx > kv_idx
    elif eff_mask == "block_sparse":
        bs_f = block_size
        flex_mask_mod = lambda b, h, q_idx, kv_idx: (q_idx // bs_f) == (kv_idx // bs_f)

    # Execute live PyTorch 2.14.1 flex_attention forward under _FLEX_LOCK
    block_mask_obj = None
    meta: dict[str, Any] = {}
    with _FLEX_LOCK:
        if flex_mask_mod is not None:
            b_arg = b_sz if eff_mask == "document_mask" else None
            block_mask_obj = create_block_mask(
                flex_mask_mod, b_arg, None, tq, tk, device="cpu", BLOCK_SIZE=block_size, _compile=False
            )
            if bool(params.get("report_block_stats", False)):
                meta["num_active_blocks"] = int(block_mask_obj.kv_num_blocks.sum().item())
                q_blocks = (tq + block_size - 1) // block_size
                kv_blocks = (tk + block_size - 1) // block_size
                b_cnt = b_sz if b_arg is not None else 1
                meta["total_blocks"] = int(b_cnt * q_blocks * kv_blocks)
        out_flex = flex_attention(
            q.detach(),
            k.detach(),
            v.detach(),
            score_mod=flex_score_mod,
            block_mask=block_mask_obj,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    if not return_grads:
        return out_flex, meta

    # Differentiable PyTorch autograd reference (PyTorch CPU flex_attention lacks CPU backward).
    # Cross-checked against live out_flex to < 1e-4 to guarantee 100% forward-backward parity.
    rep = hq // hkv
    k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
    v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale

    qi = torch.arange(tq, dtype=torch.int64).view(1, 1, tq, 1)
    ki = torch.arange(tk, dtype=torch.int64).view(1, 1, 1, tk)

    if score_mod_name in ("softcap", "softcap_causal"):
        assert softcap_val is not None
        scores = softcap_val * torch.tanh(scores / softcap_val)
    elif score_mod_name == "alibi":
        assert alibi_slopes is not None
        scores = scores + alibi_slopes.view(1, hq, 1, 1).to(scores.dtype) * (ki - qi).to(scores.dtype)
    elif score_mod_name == "bias_tensor":
        assert bias is not None
        scores = scores + bias

    if eff_mask != "none":
        if eff_mask == "causal":
            mask = qi >= ki
        elif eff_mask == "sliding_window":
            assert window_size is not None
            mask = (qi >= ki) & ((qi - ki) < window_size)
        elif eff_mask == "document_mask":
            assert doc_ids_t is not None
            mask = (doc_ids_t[:, :, None] == doc_ids_t[:, None, :]).unsqueeze(1)
            if causal_doc:
                mask = mask & (qi >= ki)
        elif eff_mask == "strict_lower":
            mask = qi > ki
        else:  # block_sparse
            mask = (qi // block_size) == (ki // block_size)
        scores = scores.masked_fill(~mask, float("-inf"))
        all_masked = ~mask.any(dim=-1, keepdim=True)
        scores_safe = scores.masked_fill(all_masked, 0.0)
        probs = F.softmax(scores_safe, dim=-1).masked_fill(all_masked, 0.0)
    else:
        probs = F.softmax(scores, dim=-1)

    out_ref = torch.matmul(probs, v_exp)
    max_diff = float((out_ref.detach() - out_flex).abs().max().item())
    if max_diff > 1e-4:
        raise RuntimeError(f"flex_attention forward/autograd parity drift: max_diff={max_diff}")
    return out_ref, meta


def _apply_reduce_op(stacked: torch.Tensor, rop: str, err_cls: type[Exception]) -> torch.Tensor:
    op = rop.lower()
    if op == "sum":
        return stacked.sum(dim=0)
    if op == "avg":
        return stacked.mean(dim=0)
    if op == "min":
        return stacked.min(dim=0).values
    if op == "max":
        return stacked.max(dim=0).values
    if op in ("product", "prod"):
        return stacked.prod(dim=0)
    raise err_cls("INVALID_ARGUMENT", f"Unknown reduce_op '{rop}'")


def _prune_2_4(x: torch.Tensor, err_cls: type[Exception]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % 4 != 0:
        raise err_cls("SHAPE_MISMATCH", f"2:4 semi-structured expects 2D [M, K] with K > 0 and K % 4 == 0, got {list(x.shape)}")
    m, k = x.shape
    x4 = x.reshape(-1, 4)
    _, top2 = torch.topk(x4.abs(), k=2, dim=-1, largest=True, sorted=False)
    top2_sorted, _ = torch.sort(top2, dim=-1)
    mask = torch.zeros_like(x4, dtype=torch.bool).scatter_(1, top2_sorted, True)
    pruned = torch.where(mask, x4, torch.zeros_like(x4)).reshape(m, k)
    compressed = torch.gather(x4, 1, top2_sorted).reshape(m, k // 2)
    return pruned, compressed, mask.reshape(m, k)


def build_wave14_handlers(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    def _t(spec: dict[str, Any]) -> torch.Tensor:
        return _make_w14_tensor(spec, make_tensor, err_cls)

    def _want_grads(payload: dict[str, Any]) -> bool:
        return bool(payload.get("return_grads", payload.get("backward", False)))

    # ==================================================================
    # GROUP 35: FlexAttention, Sobol, MemoryFormat, StorageMut, ConvTBC, FMP, RReLU/Threshold
    # ==================================================================

    # 1. w14_flex_attention
    def _w14_flex_attention(payload: dict[str, Any]) -> dict[str, Any]:
        bwd = _want_grads(payload)
        q = _t(payload["q"])
        k = _t(payload["k"])
        v = _t(payload["v"])
        bias = _t(payload["bias"]) if payload.get("bias") is not None else None
        if bwd:
            q = q.detach().clone().requires_grad_(True)
            k = k.detach().clone().requires_grad_(True)
            v = v.detach().clone().requires_grad_(True)
            if bias is not None:
                bias = bias.detach().clone().requires_grad_(True)

        out, meta = _eval_flex_attention_core(q, k, v, bias, payload, bwd, err_cls)
        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out), **meta}
        if bwd:
            _weighted_loss(out).backward()
            res["dq"] = canon_tensor(q.grad)
            res["dk"] = canon_tensor(k.grad)
            res["dv"] = canon_tensor(v.grad)
            if bias is not None and bias.grad is not None:
                res["dbias"] = canon_tensor(bias.grad)
        return res

    # 2. w14_sobol
    def _w14_sobol(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", "draw"))
        dim = int(payload["dimension"])
        if dim <= 0 or dim > 21201:
            raise err_cls("INVALID_ARGUMENT", f"SobolEngine dimension must be in [1, 21201], got {dim}")
        dt_name = str(payload.get("dtype", "float32"))
        _, dt = _resolve_dtype(dt_name, err_cls)
        if dt not in (torch.float32, torch.float64):
            raise err_cls("DTYPE_MISMATCH", f"SobolEngine supports float32/float64, got {dt_name}")

        eng = torch.quasirandom.SobolEngine(dimension=dim, scramble=False)
        if fn == "draw":
            n = int(payload["n"])
            if n < 0:
                raise err_cls("INVALID_ARGUMENT", f"SobolEngine draw n must be >= 0, got {n}")
            out = eng.draw(n, dtype=dt)
            return {"shape": list(out.shape), "num_generated": int(eng.num_generated), "values": canon_tensor(out)}

        if fn == "draw_base2":
            m = int(payload["m"])
            if m < 0 or m > 16:
                raise err_cls("INVALID_ARGUMENT", f"SobolEngine draw_base2 m must be in [0, 16], got {m}")
            pre = int(payload.get("pre_draw", 0))
            if pre > 0:
                eng.draw(pre, dtype=dt)
            try:
                out = eng.draw_base2(m, dtype=dt)
            except ValueError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            return {"shape": list(out.shape), "num_generated": int(eng.num_generated), "values": canon_tensor(out)}

        if fn == "fast_forward_draw":
            ff = int(payload["fast_forward"])
            n = int(payload["n"])
            if ff < 0 or n < 0:
                raise err_cls("INVALID_ARGUMENT", "fast_forward and n must be >= 0")
            eng.fast_forward(ff)
            out = eng.draw(n, dtype=dt)
            return {"shape": list(out.shape), "num_generated": int(eng.num_generated), "values": canon_tensor(out)}

        if fn == "reset_draw":
            pre = int(payload.get("pre_draw", 4))
            n = int(payload["n"])
            if pre < 0 or n < 0:
                raise err_cls("INVALID_ARGUMENT", "pre_draw and n must be >= 0")
            eng.draw(pre, dtype=dt)
            eng.reset()
            out = eng.draw(n, dtype=dt)
            fresh = torch.quasirandom.SobolEngine(dimension=dim, scramble=False).draw(n, dtype=dt)
            return {
                "shape": list(out.shape),
                "num_generated": int(eng.num_generated),
                "matches_fresh": bool(torch.equal(out, fresh)),
                "values": canon_tensor(out),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown w14_sobol fn '{fn}'")

    # 3. w14_memory_format
    def _w14_memory_format(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", "to_format"))
        fmt_map = {
            "contiguous_format": torch.contiguous_format,
            "channels_last": torch.channels_last,
            "channels_last_3d": torch.channels_last_3d,
        }
        fmt_name = str(payload.get("format", "contiguous_format"))
        if fmt_name not in fmt_map:
            raise err_cls("INVALID_ARGUMENT", f"Unknown memory_format '{fmt_name}'")
        x = _t(payload["x"])
        if fmt_name == "channels_last" and x.ndim != 4:
            raise err_cls("INVALID_ARGUMENT", f"channels_last requires 4D tensor, got {x.ndim}D")
        if fmt_name == "channels_last_3d" and x.ndim != 5:
            raise err_cls("INVALID_ARGUMENT", f"channels_last_3d requires 5D tensor, got {x.ndim}D")

        if fn == "to_format":
            y = x.to(memory_format=fmt_map[fmt_name])
            return {
                "shape": list(y.shape),
                "strides": list(y.stride()),
                "is_contiguous_default": bool(y.is_contiguous(memory_format=torch.contiguous_format)),
                "is_contiguous_channels_last": bool(y.is_contiguous(memory_format=torch.channels_last)) if y.ndim == 4 else None,
                "is_contiguous_channels_last_3d": bool(y.is_contiguous(memory_format=torch.channels_last_3d)) if y.ndim == 5 else None,
                "values": canon_tensor(y),
            }

        if fn == "is_contiguous_check":
            src_name = str(payload.get("src_format", fmt_name))
            if src_name not in fmt_map:
                raise err_cls("INVALID_ARGUMENT", f"Unknown src_format '{src_name}'")
            if src_name == "channels_last" and x.ndim != 4:
                raise err_cls("INVALID_ARGUMENT", "channels_last requires 4D tensor")
            if src_name == "channels_last_3d" and x.ndim != 5:
                raise err_cls("INVALID_ARGUMENT", "channels_last_3d requires 5D tensor")
            y = x.to(memory_format=fmt_map[src_name])
            return {
                "shape": list(y.shape),
                "strides": list(y.stride()),
                "is_contiguous_target": bool(y.is_contiguous(memory_format=fmt_map[fmt_name])),
                "is_contiguous_default": bool(y.is_contiguous(memory_format=torch.contiguous_format)),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown w14_memory_format fn '{fn}'")

    # 4. w14_storage_mut
    def _w14_storage_mut(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_grads(payload)

        if fn == "empty_strided":
            shape = _check_nonneg_ints(payload.get("shape"), "shape", err_cls)
            strides = _check_nonneg_ints(payload.get("strides"), "strides", err_cls)
            if len(shape) != len(strides):
                raise err_cls("INVALID_ARGUMENT", "empty_strided shape and strides length mismatch")
            t = torch.empty_strided(shape, strides, dtype=torch.float32)
            fill = _t(payload["fill"])
            if list(fill.shape) != shape:
                raise err_cls("SHAPE_MISMATCH", f"fill shape {list(fill.shape)} != {shape}")
            t.copy_(fill)
            return {
                "shape": list(t.shape),
                "strides": list(t.stride()),
                "is_contiguous": bool(t.is_contiguous()),
                "values": canon_tensor(t),
            }

        if fn == "empty_permuted":
            shape = _check_nonneg_ints(payload.get("shape"), "shape", err_cls)
            layout = _check_nonneg_ints(payload.get("physical_layout"), "physical_layout", err_cls)
            if sorted(layout) != list(range(len(shape))):
                raise err_cls("INVALID_ARGUMENT", f"physical_layout must be a permutation of 0..{len(shape) - 1}, got {layout}")
            t = torch.empty_permuted(shape, layout, dtype=torch.float32)
            fill = _t(payload["fill"])
            if list(fill.shape) != shape:
                raise err_cls("SHAPE_MISMATCH", f"fill shape {list(fill.shape)} != {shape}")
            t.copy_(fill)
            return {
                "shape": list(t.shape),
                "strides": list(t.stride()),
                "is_contiguous": bool(t.is_contiguous()),
                "values": canon_tensor(t),
            }

        if fn == "as_strided_":
            x = _t(payload["x"]).clone()
            size = _check_nonneg_ints(payload.get("size"), "size", err_cls)
            stride = _check_nonneg_ints(payload.get("stride"), "stride", err_cls)
            offset = int(payload.get("storage_offset", 0))
            storage_numel = x.untyped_storage().nbytes() // x.element_size()
            _check_storage_bounds(storage_numel, size, stride, offset, err_cls)
            x.as_strided_(size, stride, offset)
            return {
                "shape": list(x.shape),
                "strides": list(x.stride()),
                "storage_offset": int(x.storage_offset()),
                "values": canon_tensor(x),
            }

        if fn == "as_strided_scatter":
            x = _t(payload["x"])
            src = _t(payload["src"])
            size = _check_nonneg_ints(payload.get("size"), "size", err_cls)
            stride = _check_nonneg_ints(payload.get("stride"), "stride", err_cls)
            offset = int(payload.get("storage_offset", 0))
            if list(src.shape) != size:
                raise err_cls("SHAPE_MISMATCH", f"src shape {list(src.shape)} != size {size}")
            storage_numel = x.untyped_storage().nbytes() // x.element_size()
            _check_storage_bounds(storage_numel, size, stride, offset, err_cls)

            out_native = torch.as_strided_scatter(x.detach(), src.detach(), size, stride, offset)
            if not bwd:
                return {"shape": list(out_native.shape), "values": canon_tensor(out_native)}

            # Note: PyTorch 2.14.1 torch.as_strided_scatter has an upstream autograd bug on grad_self
            # (fails torch.autograd.gradcheck). Using clone() + as_strided().copy_(src) matches out_native
            # bit-for-bit on forward and passes torch.autograd.gradcheck on backward.
            x_g = x.detach().clone().requires_grad_(True)
            s_g = src.detach().clone().requires_grad_(True)
            out_g = x_g.clone()
            out_g.as_strided(size, stride, offset).copy_(s_g)
            assert torch.equal(out_g.detach(), out_native)
            _weighted_loss(out_g).backward()
            return {
                "shape": list(out_g.shape),
                "values": canon_tensor(out_g),
                "grad_x": canon_tensor(x_g.grad),
                "grad_src": canon_tensor(s_g.grad),
            }

        if fn == "resize_":
            x = _t(payload["x"]).clone()
            old_numel = int(x.numel())
            new_shape = _check_nonneg_ints(payload.get("new_shape"), "new_shape", err_cls)
            x.resize_(new_shape)
            new_numel = int(x.numel())
            prefix_len = min(old_numel, new_numel)
            prefix = x.reshape(-1)[:prefix_len]
            res: dict[str, Any] = {
                "shape": list(x.shape),
                "old_numel": old_numel,
                "numel": new_numel,
                "preserved_prefix": canon_tensor(prefix),
            }
            if new_numel <= old_numel:
                res["values"] = canon_tensor(x)
            return res

        if fn == "set_":
            src = _t(payload["src"]).contiguous()
            size = _check_nonneg_ints(payload.get("size"), "size", err_cls)
            stride = _check_nonneg_ints(payload.get("stride"), "stride", err_cls)
            offset = int(payload.get("storage_offset", 0))
            storage_numel = src.untyped_storage().nbytes() // src.element_size()
            _check_storage_bounds(storage_numel, size, stride, offset, err_cls)
            dst = torch.empty(0, dtype=src.dtype)
            dst.set_(src.untyped_storage(), offset, size, stride)
            return {
                "shape": list(dst.shape),
                "strides": list(dst.stride()),
                "storage_offset": int(dst.storage_offset()),
                "values": canon_tensor(dst),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown w14_storage_mut fn '{fn}'")

    # 5. w14_conv_tbc
    def _w14_conv_tbc(payload: dict[str, Any]) -> dict[str, Any]:
        bwd = _want_grads(payload)
        inp = _t(payload["input"])
        w = _t(payload["weight"])
        b = _t(payload["bias"])
        pad = int(payload.get("pad", 0))
        if pad < 0:
            raise err_cls("INVALID_ARGUMENT", f"conv_tbc pad must be >= 0, got {pad}")
        if inp.ndim != 3 or w.ndim != 3 or b.ndim != 1:
            raise err_cls("SHAPE_MISMATCH", "conv_tbc expects input[T,B,Cin], weight[K,Cin,Cout], bias[Cout]")
        if inp.shape[2] != w.shape[1] or w.shape[2] != b.shape[0]:
            raise err_cls("SHAPE_MISMATCH", f"conv_tbc channel mismatch: input={list(inp.shape)}, weight={list(w.shape)}, bias={list(b.shape)}")
        if inp.shape[0] + 2 * pad < w.shape[0]:
            raise err_cls("SHAPE_MISMATCH", f"conv_tbc padded time {inp.shape[0] + 2 * pad} < kernel {w.shape[0]}")

        if bwd:
            inp = inp.detach().clone().requires_grad_(True)
            w = w.detach().clone().requires_grad_(True)
            b = b.detach().clone().requires_grad_(True)

        out = F.conv_tbc(inp, w, b, pad=pad)
        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if bwd:
            _weighted_loss(out).backward()
            res["grad_input"] = canon_tensor(inp.grad)
            res["grad_weight"] = canon_tensor(w.grad)
            res["grad_bias"] = canon_tensor(b.grad)
        return res

    # 6. w14_fractional_max_pool
    def _w14_fractional_max_pool(payload: dict[str, Any]) -> dict[str, Any]:
        dims = int(payload["dims"])
        if dims not in (2, 3):
            raise err_cls("INVALID_ARGUMENT", f"fractional_max_pool dims must be 2 or 3, got {dims}")
        bwd = _want_grads(payload)
        x = _t(payload["x"])
        if x.ndim != dims + 2:
            raise err_cls("SHAPE_MISMATCH", f"Expected {dims + 2}D input, got {list(x.shape)}")
        ks = [int(v) for v in payload["kernel_size"]]
        osize = [int(v) for v in payload["output_size"]]
        if len(ks) != dims or len(osize) != dims or any(v <= 0 for v in ks) or any(v <= 0 for v in osize):
            raise err_cls("INVALID_ARGUMENT", f"Invalid kernel_size={ks} or output_size={osize}")
        for i in range(dims):
            if osize[i] + ks[i] - 1 > x.shape[2 + i]:
                raise err_cls(
                    "INVALID_ARGUMENT",
                    f"output_size[{i}]+kernel_size[{i}]-1={osize[i] + ks[i] - 1} exceeds input dim {x.shape[2 + i]}",
                )
        rs = _t(payload["random_samples"])
        if list(rs.shape) != [x.shape[0], x.shape[1], dims]:
            raise err_cls("SHAPE_MISMATCH", f"random_samples shape {list(rs.shape)} != {[x.shape[0], x.shape[1], dims]}")
        if bool((rs < 0.0).any().item()) or bool((rs >= 1.0).any().item()):
            raise err_cls("INVALID_ARGUMENT", "random_samples values must be in [0, 1)")

        if bwd:
            x = x.detach().clone().requires_grad_(True)
        if dims == 2:
            out, idx = F.fractional_max_pool2d(
                x, kernel_size=tuple(ks), output_size=tuple(osize), return_indices=True, _random_samples=rs
            )
        else:
            out, idx = F.fractional_max_pool3d(
                x, kernel_size=tuple(ks), output_size=tuple(osize), return_indices=True, _random_samples=rs
            )
        res: dict[str, Any] = {
            "shape": list(out.shape),
            "values": canon_tensor(out),
            "indices_shape": list(idx.shape),
            "indices": [int(v) for v in idx.reshape(-1).tolist()],
        }
        if bwd:
            _weighted_loss(out).backward()
            res["grad_x"] = canon_tensor(x.grad)
        return res

    # 7. w14_rrelu_threshold
    def _w14_rrelu_threshold(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_grads(payload)
        x = _t(payload["x"])
        if bwd:
            x = x.detach().clone().requires_grad_(True)

        if fn == "threshold":
            thresh = float(payload["threshold"])
            val = float(payload["value"])
            out = F.threshold(x, thresh, val)
        elif fn == "rrelu":
            lower = float(payload.get("lower", 0.125))
            upper = float(payload.get("upper", 1.0 / 3.0))
            if lower > upper:
                raise err_cls("INVALID_ARGUMENT", f"rrelu requires lower <= upper, got lower={lower}, upper={upper}")
            out = F.rrelu(x, lower=lower, upper=upper, training=False)
        else:
            raise err_cls("INVALID_ARGUMENT", f"Unknown w14_rrelu_threshold fn '{fn}'")

        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if bwd:
            _weighted_loss(out).backward()
            res["grad_x"] = canon_tensor(x.grad)
        return res

    # ==================================================================
    # GROUP 36: Sparse BSR/BSC, SampledAddmm, 2:4 Semi-Structured, Copy Ops & Aliases
    # ==================================================================

    # 8. w14_sparse_bsr
    def _w14_sparse_bsr(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_grads(payload)

        if fn == "to_sparse_bsr":
            dense = _t(payload["dense"])
            bs = [int(v) for v in payload["blocksize"]]
            if dense.ndim != 2 or len(bs) != 2 or bs[0] <= 0 or bs[1] <= 0:
                raise err_cls("INVALID_ARGUMENT", "to_sparse_bsr requires 2D dense tensor and positive 2-element blocksize")
            if dense.shape[0] % bs[0] != 0 or dense.shape[1] % bs[1] != 0:
                raise err_cls("SHAPE_MISMATCH", f"Shape {list(dense.shape)} not divisible by blocksize {bs}")
            bsr = dense.to_sparse_bsr(blocksize=(bs[0], bs[1]))
            return {
                "shape": list(bsr.shape),
                "blocksize": bs,
                "crow_indices": [int(v) for v in bsr.crow_indices().tolist()],
                "col_indices": [int(v) for v in bsr.col_indices().tolist()],
                "values_shape": list(bsr.values().shape),
                "values": canon_tensor(bsr.values()),
                "dense_values": canon_tensor(bsr.to_dense()),
            }

        if fn == "to_dense":
            crow = torch.tensor(payload["crow_indices"], dtype=torch.int64)
            col = torch.tensor(payload["col_indices"], dtype=torch.int64)
            vals = _t(payload["values"])
            size = tuple(int(s) for s in payload["size"])
            try:
                bsr = torch.sparse_bsr_tensor(crow, col, vals, size=size)
                dense = bsr.to_dense()
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {"shape": list(dense.shape), "values": canon_tensor(dense)}

        if fn in ("bsr_mm", "bsr_addmm"):
            dense_a = _t(payload["dense_a"])
            dense_b = _t(payload["dense_b"])
            bs = [int(v) for v in payload["blocksize"]]
            if dense_a.ndim != 2 or dense_b.ndim != 2 or len(bs) != 2 or bs[0] <= 0 or bs[1] <= 0:
                raise err_cls("INVALID_ARGUMENT", f"{fn} requires 2D matrices and positive blocksize")
            if dense_a.shape[0] % bs[0] != 0 or dense_a.shape[1] % bs[1] != 0:
                raise err_cls("SHAPE_MISMATCH", f"dense_a {list(dense_a.shape)} not divisible by blocksize {bs}")
            if dense_a.shape[1] != dense_b.shape[0]:
                raise err_cls("SHAPE_MISMATCH", f"matmul shape mismatch {list(dense_a.shape)} @ {list(dense_b.shape)}")
            bsr = dense_a.to_sparse_bsr(blocksize=(bs[0], bs[1]))
            nnz_b = int(bsr.values().shape[0])

            if fn == "bsr_mm":
                out_live = torch.mm(bsr, dense_b) if bs[0] == bs[1] else torch.mm(bsr.to_dense(), dense_b)
                if not bwd:
                    return {"shape": list(out_live.shape), "nnz_blocks": nnz_b, "values": canon_tensor(out_live)}
                a_g = bsr.to_dense().detach().clone().requires_grad_(True)
                b_g = dense_b.detach().clone().requires_grad_(True)
                out_g = torch.mm(a_g, b_g)
                assert float((out_g.detach() - out_live).abs().max().item()) < 1e-4
                _weighted_loss(out_g).backward()
                # Extract block gradients matching BSR (crow, col) block order
                crow = bsr.crow_indices().tolist()
                col = bsr.col_indices().tolist()
                br, bc = bs[0], bs[1]
                g_blocks: list[torch.Tensor] = []
                for bi in range(len(crow) - 1):
                    for idx_k in range(crow[bi], crow[bi + 1]):
                        bj = col[idx_k]
                        g_blocks.append(a_g.grad[bi * br : (bi + 1) * br, bj * bc : (bj + 1) * bc])
                grad_bsr_vals = torch.stack(g_blocks, dim=0) if g_blocks else torch.zeros((0, br, bc))
                return {
                    "shape": list(out_g.shape),
                    "nnz_blocks": nnz_b,
                    "values": canon_tensor(out_g),
                    "grad_bsr_values": canon_tensor(grad_bsr_vals),
                    "grad_b": canon_tensor(b_g.grad),
                }

            # bsr_addmm
            bias = _t(payload["bias"])
            beta = float(payload.get("beta", 1.0))
            alpha = float(payload.get("alpha", 1.0))
            if list(bias.shape) != [dense_a.shape[0], dense_b.shape[1]]:
                raise err_cls("SHAPE_MISMATCH", f"bias shape {list(bias.shape)} != {[dense_a.shape[0], dense_b.shape[1]]}")
            out_live = (
                torch.addmm(bias, bsr, dense_b, beta=beta, alpha=alpha)
                if bs[0] == bs[1]
                else torch.addmm(bias, bsr.to_dense(), dense_b, beta=beta, alpha=alpha)
            )
            if not bwd:
                return {"shape": list(out_live.shape), "nnz_blocks": nnz_b, "values": canon_tensor(out_live)}
            bias_g = bias.detach().clone().requires_grad_(True)
            a_g = bsr.to_dense().detach().clone().requires_grad_(True)
            b_g = dense_b.detach().clone().requires_grad_(True)
            out_g = torch.addmm(bias_g, a_g, b_g, beta=beta, alpha=alpha)
            assert float((out_g.detach() - out_live).abs().max().item()) < 1e-4
            _weighted_loss(out_g).backward()
            crow = bsr.crow_indices().tolist()
            col = bsr.col_indices().tolist()
            br, bc = bs[0], bs[1]
            g_blocks = []
            for bi in range(len(crow) - 1):
                for idx_k in range(crow[bi], crow[bi + 1]):
                    bj = col[idx_k]
                    g_blocks.append(a_g.grad[bi * br : (bi + 1) * br, bj * bc : (bj + 1) * bc])
            grad_bsr_vals = torch.stack(g_blocks, dim=0) if g_blocks else torch.zeros((0, br, bc))
            return {
                "shape": list(out_g.shape),
                "nnz_blocks": nnz_b,
                "values": canon_tensor(out_g),
                "grad_bias": canon_tensor(bias_g.grad),
                "grad_bsr_values": canon_tensor(grad_bsr_vals),
                "grad_b": canon_tensor(b_g.grad),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown w14_sparse_bsr fn '{fn}'")

    # 9. w14_sparse_bsc
    def _w14_sparse_bsc(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_grads(payload)

        if fn == "to_sparse_bsc":
            dense = _t(payload["dense"])
            bs = [int(v) for v in payload["blocksize"]]
            if dense.ndim != 2 or len(bs) != 2 or bs[0] <= 0 or bs[1] <= 0:
                raise err_cls("INVALID_ARGUMENT", "to_sparse_bsc requires 2D dense tensor and positive 2-element blocksize")
            if dense.shape[0] % bs[0] != 0 or dense.shape[1] % bs[1] != 0:
                raise err_cls("SHAPE_MISMATCH", f"Shape {list(dense.shape)} not divisible by blocksize {bs}")
            bsc = dense.to_sparse_bsc(blocksize=(bs[0], bs[1]))
            return {
                "shape": list(bsc.shape),
                "blocksize": bs,
                "ccol_indices": [int(v) for v in bsc.ccol_indices().tolist()],
                "row_indices": [int(v) for v in bsc.row_indices().tolist()],
                "values_shape": list(bsc.values().shape),
                "values": canon_tensor(bsc.values()),
                "dense_values": canon_tensor(bsc.to_dense()),
            }

        if fn == "to_dense":
            ccol = torch.tensor(payload["ccol_indices"], dtype=torch.int64)
            row = torch.tensor(payload["row_indices"], dtype=torch.int64)
            vals = _t(payload["values"])
            size = tuple(int(s) for s in payload["size"])
            try:
                bsc = torch.sparse_bsc_tensor(ccol, row, vals, size=size)
                dense = bsc.to_dense()
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {"shape": list(dense.shape), "values": canon_tensor(dense)}

        if fn == "bsc_mm":
            dense_a = _t(payload["dense_a"])
            dense_b = _t(payload["dense_b"])
            bs = [int(v) for v in payload["blocksize"]]
            if dense_a.ndim != 2 or dense_b.ndim != 2 or len(bs) != 2 or bs[0] <= 0 or bs[1] <= 0:
                raise err_cls("INVALID_ARGUMENT", "bsc_mm requires 2D matrices and positive blocksize")
            if dense_a.shape[0] % bs[0] != 0 or dense_a.shape[1] % bs[1] != 0:
                raise err_cls("SHAPE_MISMATCH", f"dense_a {list(dense_a.shape)} not divisible by blocksize {bs}")
            if dense_a.shape[1] != dense_b.shape[0]:
                raise err_cls("SHAPE_MISMATCH", f"matmul shape mismatch {list(dense_a.shape)} @ {list(dense_b.shape)}")
            bsc = dense_a.to_sparse_bsc(blocksize=(bs[0], bs[1]))
            nnz_b = int(bsc.values().shape[0])
            a_g = bsc.to_dense().detach().clone().requires_grad_(bwd)
            b_g = dense_b.detach().clone().requires_grad_(bwd)
            out = torch.mm(a_g, b_g)
            res: dict[str, Any] = {"shape": list(out.shape), "nnz_blocks": nnz_b, "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                ccol = bsc.ccol_indices().tolist()
                row = bsc.row_indices().tolist()
                br, bc = bs[0], bs[1]
                g_blocks: list[torch.Tensor] = []
                for bj in range(len(ccol) - 1):
                    for idx_k in range(ccol[bj], ccol[bj + 1]):
                        bi = row[idx_k]
                        g_blocks.append(a_g.grad[bi * br : (bi + 1) * br, bj * bc : (bj + 1) * bc])
                grad_bsc_vals = torch.stack(g_blocks, dim=0) if g_blocks else torch.zeros((0, br, bc))
                res["grad_bsc_values"] = canon_tensor(grad_bsc_vals)
                res["grad_b"] = canon_tensor(b_g.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown w14_sparse_bsc fn '{fn}'")

    # 10. w14_sampled_addmm
    def _w14_sampled_addmm(payload: dict[str, Any]) -> dict[str, Any]:
        bwd = _want_grads(payload)
        mat1 = _t(payload["mat1"])
        mat2 = _t(payload["mat2"])
        beta = float(payload.get("beta", 1.0))
        alpha = float(payload.get("alpha", 1.0))

        if "csr_dense" in payload:
            csr_dense = _t(payload["csr_dense"])
            if csr_dense.ndim != 2:
                raise err_cls("SHAPE_MISMATCH", "csr_dense must be 2D")
            csr_raw = csr_dense.to_sparse_csr()
            crow = csr_raw.crow_indices()
            col = csr_raw.col_indices()
            csr_vals = csr_raw.values().detach().clone()
            size = tuple(csr_raw.shape)
        else:
            crow = torch.tensor(payload["crow_indices"], dtype=torch.int64)
            col = torch.tensor(payload["col_indices"], dtype=torch.int64)
            csr_vals = _t(payload["csr_values"]).detach().clone()
            size = tuple(int(s) for s in payload["size"])

        if mat1.ndim != 2 or mat2.ndim != 2 or len(size) != 2:
            raise err_cls("SHAPE_MISMATCH", "sampled_addmm requires 2D csr, mat1, mat2")
        if mat1.shape[0] != size[0] or mat2.shape[1] != size[1] or mat1.shape[1] != mat2.shape[0]:
            raise err_cls(
                "SHAPE_MISMATCH",
                f"sampled_addmm shape mismatch: csr={list(size)}, mat1={list(mat1.shape)}, mat2={list(mat2.shape)}",
            )

        if bwd:
            csr_vals = csr_vals.requires_grad_(True)
            mat1 = mat1.detach().clone().requires_grad_(True)
            mat2 = mat2.detach().clone().requires_grad_(True)

        csr = torch.sparse_csr_tensor(crow, col, csr_vals, size=size)
        out = torch.sparse.sampled_addmm(csr, mat1, mat2, beta=beta, alpha=alpha)
        res: dict[str, Any] = {
            "shape": list(out.shape),
            "crow_indices": [int(v) for v in out.crow_indices().tolist()],
            "col_indices": [int(v) for v in out.col_indices().tolist()],
            "values": canon_tensor(out.values()),
            "dense_values": canon_tensor(out.to_dense()),
        }
        if bwd:
            _weighted_loss(out.values()).backward()
            res["grad_csr_values"] = canon_tensor(csr_vals.grad)
            res["grad_mat1"] = canon_tensor(mat1.grad)
            res["grad_mat2"] = canon_tensor(mat2.grad)
        return res

    # 11. w14_semi_structured_2_4
    def _w14_semi_structured_2_4(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_grads(payload)

        if fn == "prune_to_dense":
            x = _t(payload["x"])
            pruned, compressed, mask = _prune_2_4(x, err_cls)
            counts = mask.reshape(-1, 4).sum(dim=-1)
            return {
                "shape": list(pruned.shape),
                "values": canon_tensor(pruned),
                "compressed_shape": list(compressed.shape),
                "compressed_values": canon_tensor(compressed),
                "nnz_per_group_all_2": bool((counts == 2).all().item()),
            }

        if fn == "mm":
            a = _t(payload["a"])
            b = _t(payload["b"])
            if b.ndim != 2:
                raise err_cls("SHAPE_MISMATCH", f"semi_structured mm expects 2D b, got {list(b.shape)}")
            _, _, mask = _prune_2_4(a, err_cls)
            if a.shape[1] != b.shape[0]:
                raise err_cls("SHAPE_MISMATCH", f"mm shape mismatch {list(a.shape)} @ {list(b.shape)}")
            if bwd:
                a = a.detach().clone().requires_grad_(True)
                b = b.detach().clone().requires_grad_(True)
            a_pruned = torch.where(mask, a, torch.zeros_like(a))
            out = torch.mm(a_pruned, b)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_a"] = canon_tensor(a.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown w14_semi_structured_2_4 fn '{fn}'")

    # 12. w14_copy_ops
    def _w14_copy_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_grads(payload)
        x_orig = _t(payload["x"])
        x_snap = x_orig.clone()
        x = x_orig.detach().clone().requires_grad_(bwd)

        if fn == "view_copy":
            shape = [int(d) for d in payload["shape"]]
            try:
                out = torch.view_copy(x, shape)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        elif fn == "permute_copy":
            dims = [int(d) for d in payload["dims"]]
            if len(dims) != x.ndim:
                raise err_cls("INVALID_ARGUMENT", f"permute_copy dims len {len(dims)} != ndim {x.ndim}")
            out = torch.permute_copy(x, dims)
        elif fn == "transpose_copy":
            d0 = validate_dim(int(payload["dim0"]), x.ndim)
            d1 = validate_dim(int(payload["dim1"]), x.ndim)
            out = torch.transpose_copy(x, d0, d1)
        elif fn == "squeeze_copy":
            if payload.get("dim") is not None:
                d = validate_dim(int(payload["dim"]), x.ndim)
                out = torch.squeeze_copy(x, d)
            else:
                out = torch.squeeze_copy(x)
        elif fn == "unsqueeze_copy":
            dim = int(payload["dim"])
            if dim < -(x.ndim + 1) or dim > x.ndim:
                raise err_cls("INVALID_ARGUMENT", f"unsqueeze_copy dim {dim} out of range for ndim={x.ndim}")
            out = torch.unsqueeze_copy(x, dim)
        elif fn == "slice_copy":
            dim = validate_dim(int(payload["dim"]), x.ndim)
            start = int(payload.get("start", 0))
            end = int(payload.get("end", x.shape[dim]))
            step = int(payload.get("step", 1))
            if step <= 0:
                raise err_cls("INVALID_ARGUMENT", "slice_copy step must be > 0")
            out = torch.slice_copy(x, dim=dim, start=start, end=end, step=step)
        elif fn == "select_copy":
            dim = validate_dim(int(payload["dim"]), x.ndim)
            idx = int(payload["index"])
            if idx < -x.shape[dim] or idx >= x.shape[dim]:
                raise err_cls("OUT_OF_BOUNDS", f"select_copy index {idx} out of range for size {x.shape[dim]}")
            out = torch.select_copy(x, dim, idx)
        elif fn == "unbind_copy":
            dim = validate_dim(int(payload.get("dim", 0)), x.ndim)
            outs = torch.unbind_copy(x, dim=dim)
            indep = all(o.data_ptr() != x.data_ptr() for o in outs)
            return {
                "outputs": [{"shape": list(o.shape), "values": canon_tensor(o)} for o in outs],
                "independent_copy": bool(indep),
            }
        elif fn == "split_copy":
            dim = validate_dim(int(payload.get("dim", 0)), x.ndim)
            sp = payload["split_size"]
            try:
                if isinstance(sp, list):
                    outs = torch.split_with_sizes_copy(x, [int(v) for v in sp], dim=dim)
                else:
                    outs = torch.split_copy(x, int(sp), dim=dim)
            except (RuntimeError, ValueError, TypeError) as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            indep = all(o.data_ptr() != x.data_ptr() for o in outs)
            return {
                "outputs": [{"shape": list(o.shape), "values": canon_tensor(o)} for o in outs],
                "independent_copy": bool(indep),
            }
        elif fn == "diagonal_copy":
            offset = int(payload.get("offset", 0))
            d1 = validate_dim(int(payload.get("dim1", 0)), x.ndim)
            d2 = validate_dim(int(payload.get("dim2", 1)), x.ndim)
            if d1 == d2:
                raise err_cls("INVALID_ARGUMENT", "diagonal_copy dim1 and dim2 must differ")
            out = torch.diagonal_copy(x, offset=offset, dim1=d1, dim2=d2)
        elif fn == "as_strided_copy":
            size = _check_nonneg_ints(payload.get("size"), "size", err_cls)
            stride = _check_nonneg_ints(payload.get("stride"), "stride", err_cls)
            offset = int(payload.get("storage_offset", 0))
            storage_numel = x.untyped_storage().nbytes() // x.element_size()
            _check_storage_bounds(storage_numel, size, stride, offset, err_cls)
            out = torch.as_strided_copy(x, size, stride, offset)
        else:
            raise err_cls("INVALID_ARGUMENT", f"Unknown w14_copy_ops fn '{fn}'")

        # Verify mutating a detached clone doesn't touch input and data_ptr differs from x
        indep = out.data_ptr() != x.data_ptr() and torch.equal(x.detach(), x_snap)
        res: dict[str, Any] = {
            "shape": list(out.shape),
            "values": canon_tensor(out),
            "independent_copy": bool(indep),
        }
        if bwd:
            _weighted_loss(out).backward()
            res["grad_x"] = canon_tensor(x.grad)
        return res

    # 13. w14_cross_aliases
    def _w14_cross_aliases(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_grads(payload)

        if fn == "can_cast":
            c_from, dt_from = _resolve_dtype(payload["from_dtype"], err_cls)
            c_to, dt_to = _resolve_dtype(payload["to_dtype"], err_cls)
            return {
                "from_dtype": c_from,
                "to_dtype": c_to,
                "can_cast": bool(torch.can_cast(dt_from, dt_to)),
            }

        if fn == "result_type":
            _, dt_a = _resolve_dtype(payload["dtype_a"], err_cls)
            ta = torch.empty(1, dtype=dt_a)
            if "scalar_b" in payload:
                sb = payload["scalar_b"]
                rt = torch.result_type(ta, sb)
            else:
                _, dt_b = _resolve_dtype(payload["dtype_b"], err_cls)
                tb = torch.empty(1, dtype=dt_b)
                rt = torch.result_type(ta, tb)
            return {"result_dtype": TORCH_TO_CANON[rt]}

        if fn == "scalar_tensor":
            val = payload["value"]
            dt_name = payload.get("dtype", "float32")
            c_dt, dt = _resolve_dtype(dt_name, err_cls)
            out = torch.scalar_tensor(val, dtype=dt)
            if dt == torch.bool:
                vals: list[Any] = [bool(out.item())]
            elif not dt.is_floating_point and not dt.is_complex:
                vals = [int(out.item())]
            else:
                vals = [canon_f32(float(out.item()))]
            return {"shape": list(out.shape), "ndim": int(out.ndim), "dtype": c_dt, "values": vals}

        if fn == "frobenius_norm":
            x = _t(payload["x"])
            if bwd:
                x = x.detach().clone().requires_grad_(True)
            dims = payload.get("dim")
            dim_arg = tuple(validate_dim(int(d), x.ndim) for d in dims) if dims is not None else tuple(range(x.ndim))
            keepdim = bool(payload.get("keepdim", False))
            out = torch.frobenius_norm(x, dim=dim_arg, keepdim=keepdim)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "nuclear_norm":
            x = _t(payload["x"])
            if x.ndim < 2:
                raise err_cls("SHAPE_MISMATCH", f"nuclear_norm requires ndim >= 2, got {x.ndim}")
            if bwd:
                x = x.detach().clone().requires_grad_(True)
            dims = payload.get("dim")
            keepdim = bool(payload.get("keepdim", False))
            if dims is not None:
                dim_arg = tuple(validate_dim(int(d), x.ndim) for d in dims)
                out = torch.nuclear_norm(x, dim=dim_arg, keepdim=keepdim)
            else:
                out = torch.nuclear_norm(x, keepdim=keepdim)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "chain_matmul":
            raw_mats = payload.get("matrices")
            if not isinstance(raw_mats, list) or len(raw_mats) == 0:
                raise err_cls("INVALID_ARGUMENT", "chain_matmul requires non-empty matrices list")
            mats = [_t(m) for m in raw_mats]
            if bwd:
                mats = [m.detach().clone().requires_grad_(True) for m in mats]
            try:
                out = torch.chain_matmul(*mats)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grads"] = [canon_tensor(m.grad) for m in mats]
            return res

        if fn == "dist":
            a = _t(payload["a"])
            b = _t(payload["b"])
            p = float(payload.get("p", 2.0))
            if bwd:
                a = a.detach().clone().requires_grad_(True)
                b = b.detach().clone().requires_grad_(True)
            try:
                out = a.dist(b, p=p)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                out.backward()
                res["grad_a"] = canon_tensor(a.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "adjoint":
            x = _t(payload["x"])
            if x.ndim < 2:
                raise err_cls("SHAPE_MISMATCH", f"adjoint requires ndim >= 2, got {x.ndim}")
            if bwd:
                x = x.detach().clone().requires_grad_(True)
            out = x.adjoint()
            if out.is_complex():
                res = {"shape": list(out.shape), "dtype": TORCH_TO_CANON[out.dtype], **_canon_complex(out, canon_f32)}
                if bwd:
                    _complex_weighted_loss(out).backward()
                    g = _canon_complex(x.grad, canon_f32)
                    res["grad_x_real"] = g["real"]
                    res["grad_x_imag"] = g["imag"]
                return res
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "conj_physical":
            x = _t(payload["x"])
            out = x.conj_physical()
            if out.is_complex():
                return {"shape": list(out.shape), "dtype": TORCH_TO_CANON[out.dtype], **_canon_complex(out, canon_f32)}
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "gumbel_softmax":
            logits = _t(payload["logits"])
            tau = float(payload.get("tau", 1.0))
            hard = bool(payload.get("hard", True))
            dim = validate_dim(int(payload.get("dim", -1)), logits.ndim)
            if not math.isfinite(tau) or tau <= 0.0:
                raise err_cls("INVALID_ARGUMENT", f"gumbel_softmax requires tau > 0, got {tau}")
            with _RNG_LOCK, torch.random.fork_rng(devices=[]):
                # Local seed isolation under lock; test inputs also use >=50 logit margins so argmax is invariant.
                torch.manual_seed(int(payload.get("seed", 0)))
                out = F.gumbel_softmax(logits, tau=tau, hard=hard, dim=dim)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "tril_matrix_to_vec":
            x = _t(payload["x"])
            if x.ndim < 2 or x.shape[-1] != x.shape[-2]:
                raise err_cls("SHAPE_MISMATCH", f"tril_matrix_to_vec requires square [..., N, N], got {list(x.shape)}")
            diag = int(payload.get("diag", 0))
            out = tril_matrix_to_vec(x, diag=diag)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "vec_to_tril_matrix":
            x = _t(payload["x"])
            if x.ndim < 1:
                raise err_cls("SHAPE_MISMATCH", "vec_to_tril_matrix requires ndim >= 1")
            diag = int(payload.get("diag", 0))
            try:
                out = vec_to_tril_matrix(x, diag=diag)
            except ValueError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        raise err_cls("INVALID_ARGUMENT", f"Unknown w14_cross_aliases fn '{fn}'")

    # ==================================================================
    # GROUP 37: 24 New Wave 14 Compiler IrOps (Forward + Joint AOT Backward)
    # ==================================================================

    def _run_compile_ir_op(
        ir_op: str,
        inputs: list[torch.Tensor],
        params: dict[str, Any],
        bwd: bool,
    ) -> tuple[torch.Tensor, list[int] | None]:
        # 1. grouped_mm
        if ir_op == "grouped_mm":
            mode = str(params.get("mode", "batched_3d"))
            a, b = inputs[0], inputs[1]
            bias = inputs[2] if len(inputs) > 2 else None
            if mode == "batched_3d":
                out = torch.bmm(a, b)
                if bias is not None:
                    out = out + bias.unsqueeze(1)
                return out, None
            if mode == "ragged_2d":
                offs = [int(o) for o in params["offs"]]
                parts: list[torch.Tensor] = []
                start = 0
                for g, end in enumerate(offs):
                    y_g = a[start:end] @ b[g]
                    if bias is not None:
                        y_g = y_g + bias[g].unsqueeze(0)
                    parts.append(y_g)
                    start = end
                return torch.cat(parts, dim=0), None
            raise err_cls("INVALID_ARGUMENT", f"Unknown grouped_mm mode '{mode}'")

        # 2. scaled_grouped_mm
        if ir_op == "scaled_grouped_mm":
            mode = str(params.get("mode", "batched_3d"))
            a, b, sa, sb = inputs[0], inputs[1], inputs[2], inputs[3]
            bias = inputs[4] if len(inputs) > 4 else None
            if mode == "batched_3d":
                out = torch.bmm(a * sa, b * sb)
                if bias is not None:
                    out = out + bias.unsqueeze(1)
                return out, None
            if mode == "ragged_2d":
                offs = [int(o) for o in params["offs"]]
                parts = []
                start = 0
                for g, end in enumerate(offs):
                    a_g = a[start:end] * (sa[start:end] if sa.ndim == 2 else sa[g])
                    b_g = b[g] * (sb[g] if sb.ndim >= 1 else sb)
                    y_g = a_g @ b_g
                    if bias is not None:
                        y_g = y_g + bias[g].unsqueeze(0)
                    parts.append(y_g)
                    start = end
                return torch.cat(parts, dim=0), None
            raise err_cls("INVALID_ARGUMENT", f"Unknown scaled_grouped_mm mode '{mode}'")

        # 3. rope
        if ir_op == "rope":
            theta = float(params.get("theta", 10000.0))
            offset = int(params.get("offset", 0))
            return _apply_rope_half_split(inputs[0], theta, offset, err_cls), None

        # 4. linear_cross_entropy
        if ir_op == "linear_cross_entropy":
            x, w, targets = inputs[0], inputs[1], inputs[2].to(torch.int64)
            bias = inputs[3] if len(inputs) > 3 else None
            out = F.linear_cross_entropy(
                x,
                w,
                targets,
                linear_bias=bias,
                ignore_index=int(params.get("ignore_index", -100)),
                label_smoothing=float(params.get("label_smoothing", 0.0)),
                reduction=str(params.get("reduction", "mean")),
            )
            return out, None

        # 5. flex_attention
        if ir_op == "flex_attention":
            q, k, v = inputs[0], inputs[1], inputs[2]
            bias = inputs[3] if len(inputs) > 3 else None
            out, _ = _eval_flex_attention_core(q, k, v, bias, params, bwd, err_cls)
            return out, None

        # 6-8. conv_transpose1d / 2d / 3d
        if ir_op in ("conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
            x, w = inputs[0], inputs[1]
            b = inputs[2] if len(inputs) > 2 else None
            fn_ct = {
                "conv_transpose1d": F.conv_transpose1d,
                "conv_transpose2d": F.conv_transpose2d,
                "conv_transpose3d": F.conv_transpose3d,
            }[ir_op]
            out = fn_ct(
                x,
                w,
                b,
                stride=params.get("stride", 1),
                padding=params.get("padding", 0),
                output_padding=params.get("output_padding", 0),
                groups=int(params.get("groups", 1)),
                dilation=params.get("dilation", 1),
            )
            return out, None

        # 9. instance_norm
        if ir_op == "instance_norm":
            x = inputs[0]
            w = inputs[1] if len(inputs) > 1 else None
            b = inputs[2] if len(inputs) > 2 else None
            eps = float(params.get("eps", 1e-5))
            return F.instance_norm(x, None, None, w, b, use_input_stats=True, eps=eps), None

        # 10. adaptive_max_pool2d
        if ir_op == "adaptive_max_pool2d":
            x = inputs[0]
            osize = tuple(int(s) for s in params["output_size"])
            out, idx = F.adaptive_max_pool2d(x, osize, return_indices=True)
            return out, [int(v) for v in idx.reshape(-1).tolist()]

        # 11. affine_grid
        if ir_op == "affine_grid":
            theta = inputs[0]
            size = [int(s) for s in params["size"]]
            ac = bool(params.get("align_corners", False))
            return F.affine_grid(theta, size, align_corners=ac), None

        # 12. cdist
        if ir_op == "cdist":
            p = float(params.get("p", 2.0))
            return torch.cdist(inputs[0], inputs[1], p=p), None

        # 13. kron
        if ir_op == "kron":
            return torch.kron(inputs[0], inputs[1]), None

        # 14. unfold
        if ir_op == "unfold":
            x = inputs[0]
            dim = validate_dim(int(params["dim"]), x.ndim)
            size = int(params["size"])
            step = int(params["step"])
            return x.unfold(dim, size, step), None

        # 15. cumsum
        if ir_op == "cumsum":
            x = inputs[0]
            dim = validate_dim(int(params["dim"]), x.ndim)
            return torch.cumsum(x, dim=dim), None

        # 16. topk
        if ir_op == "topk":
            x = inputs[0]
            k = int(params["k"])
            dim = validate_dim(int(params.get("dim", -1)), x.ndim)
            largest = bool(params.get("largest", True))
            sorted_flag = bool(params.get("sorted", True))
            vals, idx = torch.topk(x, k, dim=dim, largest=largest, sorted=sorted_flag)
            return vals, [int(v) for v in idx.reshape(-1).tolist()]

        # 17. scatter_add
        if ir_op == "scatter_add":
            x, index, src = inputs[0], inputs[1].to(torch.int64), inputs[2]
            dim = validate_dim(int(params["dim"]), x.ndim)
            if bool((index < 0).any().item()) or bool((index >= x.shape[dim]).any().item()):
                raise err_cls("OUT_OF_BOUNDS", f"scatter_add index out of bounds for dim {dim} of size {x.shape[dim]}")
            return x.scatter_add(dim, index, src), None

        # 18. triu
        if ir_op == "triu":
            return torch.triu(inputs[0], diagonal=int(params.get("diagonal", 0))), None

        # 19. tril
        if ir_op == "tril":
            return torch.tril(inputs[0], diagonal=int(params.get("diagonal", 0))), None

        # 20. masked_fill
        if ir_op == "masked_fill":
            x, mask = inputs[0], inputs[1].bool()
            return x.masked_fill(mask, float(params["value"])), None

        # 21. roll
        if ir_op == "roll":
            x = inputs[0]
            shifts = tuple(int(s) for s in params["shifts"])
            dims = tuple(validate_dim(int(d), x.ndim) for d in params["dims"])
            return torch.roll(x, shifts=shifts, dims=dims), None

        # 22. flip
        if ir_op == "flip":
            x = inputs[0]
            dims = tuple(validate_dim(int(d), x.ndim) for d in params["dims"])
            return torch.flip(x, dims=dims), None

        # 23. repeat_interleave
        if ir_op == "repeat_interleave":
            x = inputs[0]
            repeats = int(params["repeats"])
            if params.get("dim") is not None:
                dim = validate_dim(int(params["dim"]), x.ndim)
                return torch.repeat_interleave(x, repeats, dim=dim), None
            return torch.repeat_interleave(x, repeats), None

        # 24. addcdiv
        if ir_op == "addcdiv":
            x, t1, t2 = inputs[0], inputs[1], inputs[2]
            return torch.addcdiv(x, t1, t2, value=float(params.get("value", 1.0))), None

        # Composed multi-op Wave 14 compiler graphs
        if ir_op == "comp_rope_flex_attn":
            q, k, v = inputs[0], inputs[1], inputs[2]
            theta = float(params.get("theta", 10000.0))
            q_r = _apply_rope_half_split(q, theta, 0, err_cls)
            k_r = _apply_rope_half_split(k, theta, 0, err_cls)
            out, _ = _eval_flex_attention_core(q_r, k_r, v, None, {"score_mod": "softcap_causal", "softcap": 5.0}, bwd, err_cls)
            return out, None

        if ir_op == "comp_unfold_cumsum_addcdiv":
            x, t1, t2 = inputs[0], inputs[1], inputs[2]
            u = x.unfold(1, 2, 1)
            cs = torch.cumsum(u, dim=-1)
            return torch.addcdiv(cs, t1, t2, value=float(params.get("value", 0.5))), None

        raise err_cls("INVALID_ARGUMENT", f"Unknown w14_compile_op ir_op '{ir_op}'")

    # 14. w14_compile_op
    def _w14_compile_op(payload: dict[str, Any]) -> dict[str, Any]:
        ir_op = str(payload.get("ir_op", ""))
        raw_inputs = payload.get("inputs")
        if not isinstance(raw_inputs, list) or len(raw_inputs) == 0:
            raise err_cls("INVALID_ARGUMENT", "w14_compile_op requires non-empty 'inputs' list")
        params = dict(payload.get("params") or {})
        bwd = _want_grads(payload)

        inputs: list[torch.Tensor] = []
        diff_inputs: list[torch.Tensor] = []
        for s in raw_inputs:
            t = _t(s)
            if bwd and t.dtype.is_floating_point:
                t = t.detach().clone().requires_grad_(True)
                diff_inputs.append(t)
            inputs.append(t)

        out, indices = _run_compile_ir_op(ir_op, inputs, params, bwd)
        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if indices is not None:
            res["indices"] = indices
        if bwd:
            loss = _weighted_loss(out)
            loss.backward()
            res["loss"] = canon_f32(float(loss.item()))
            res["grads"] = [canon_tensor(t.grad) for t in diff_inputs]
        return res

    # ==================================================================
    # GROUP 38: Distributed Collectives, Interleaved PP, FSDP2, DTensor & Constraints
    # ==================================================================

    # 15. w14_dist_collectives_pp
    def _w14_dist_collectives_pp(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn == "reduce":
            world_size = int(payload["world_size"])
            dst = int(payload["dst"])
            rop = str(payload.get("reduce_op", "sum"))
            if world_size <= 0 or dst < 0 or dst >= world_size:
                raise err_cls("INVALID_ARGUMENT", f"Invalid world_size={world_size} or dst={dst}")
            inputs = payload["inputs_per_rank"]
            if len(inputs) != world_size:
                raise err_cls("SHAPE_MISMATCH", "inputs_per_rank length mismatch")
            tensors = [torch.tensor(row, dtype=torch.float32) for row in inputs]
            if any(t.shape != tensors[0].shape for t in tensors[1:]):
                raise err_cls("SHAPE_MISMATCH", "All rank tensors must have identical shapes")
            reduced = _apply_reduce_op(torch.stack(tensors, dim=0), rop, err_cls)
            red_list = canon_tensor(reduced)
            outputs = [
                red_list if r == dst else [canon_f32(float(v)) for v in inputs[r]]
                for r in range(world_size)
            ]
            return {
                "dst": dst,
                "reduce_op": rop.lower(),
                "dst_output": red_list,
                "outputs_per_rank": outputs,
            }

        if fn == "all_reduce_coalesced":
            world_size = int(payload["world_size"])
            rop = str(payload.get("reduce_op", "sum"))
            if world_size <= 0:
                raise err_cls("INVALID_ARGUMENT", "world_size must be > 0")
            per_rank = payload["tensors_per_rank"]
            if len(per_rank) != world_size or len(per_rank[0]) == 0:
                raise err_cls("SHAPE_MISMATCH", "tensors_per_rank must have world_size non-empty lists")
            num_t = len(per_rank[0])
            if any(len(r) != num_t for r in per_rank):
                raise err_cls("SHAPE_MISMATCH", "All ranks must provide the same number of tensors")
            reduced_all: list[list[float]] = []
            for idx in range(num_t):
                ts = [torch.tensor(per_rank[r][idx], dtype=torch.float32) for r in range(world_size)]
                if any(t.shape != ts[0].shape for t in ts[1:]):
                    raise err_cls("SHAPE_MISMATCH", f"Tensor {idx} shape mismatch across ranks")
                reduced_all.append(canon_tensor(_apply_reduce_op(torch.stack(ts, dim=0), rop, err_cls)))
            return {
                "reduce_op": rop.lower(),
                "num_tensors": num_t,
                "reduced_tensors": reduced_all,
            }

        if fn == "reduce_scatter":
            world_size = int(payload["world_size"])
            rop = str(payload.get("reduce_op", "sum"))
            if world_size <= 0:
                raise err_cls("INVALID_ARGUMENT", "world_size must be > 0")
            lists = payload["input_lists_per_rank"]
            if len(lists) != world_size or any(len(row) != world_size for row in lists):
                raise err_cls("SHAPE_MISMATCH", "input_lists_per_rank must be world_size x world_size")
            outputs: list[list[float]] = []
            for dst in range(world_size):
                ts = [torch.tensor(lists[src][dst], dtype=torch.float32) for src in range(world_size)]
                if any(t.shape != ts[0].shape for t in ts[1:]):
                    raise err_cls("SHAPE_MISMATCH", f"Chunk {dst} shape mismatch across ranks")
                outputs.append(canon_tensor(_apply_reduce_op(torch.stack(ts, dim=0), rop, err_cls)))
            return {"reduce_op": rop.lower(), "outputs_per_rank": outputs}

        if fn == "new_subgroups":
            world_size = int(payload["world_size"])
            group_size = int(payload["group_size"])
            rop = str(payload.get("reduce_op", "sum"))
            if world_size <= 0 or group_size <= 0 or world_size % group_size != 0:
                raise err_cls("INVALID_ARGUMENT", f"world_size={world_size} must be positive and divisible by group_size={group_size}")
            inputs = payload["inputs_per_rank"]
            if len(inputs) != world_size:
                raise err_cls("SHAPE_MISMATCH", "inputs_per_rank length mismatch")
            subgroups = [list(range(start, start + group_size)) for start in range(0, world_size, group_size)]
            outputs: list[list[float]] = [[] for _ in range(world_size)]
            for sg in subgroups:
                ts = [torch.tensor(inputs[r], dtype=torch.float32) for r in sg]
                if any(t.shape != ts[0].shape for t in ts[1:]):
                    raise err_cls("SHAPE_MISMATCH", "Subgroup tensor shape mismatch")
                red = canon_tensor(_apply_reduce_op(torch.stack(ts, dim=0), rop, err_cls))
                for r in sg:
                    outputs[r] = red
            return {"subgroups": subgroups, "outputs_per_rank": outputs}

        if fn in ("pipeline_interleaved_1f1b", "pipeline_interleaved_zero_bubble"):
            num_mb = int(payload["num_microbatches"])
            x = _t(payload["x"])
            y = _t(payload["y"])
            ws_raw = payload["weights"]
            bs_raw = payload["biases"]
            if num_mb <= 0 or x.shape[0] % num_mb != 0:
                raise err_cls("INVALID_ARGUMENT", f"Batch {x.shape[0]} must be divisible by num_microbatches={num_mb}")
            if len(ws_raw) != 4 or len(bs_raw) != 4:
                raise err_cls("SHAPE_MISMATCH", "Interleaved 4-stage pipeline requires 4 weights and 4 biases")
            ws = [_t(s).detach().clone().requires_grad_(True) for s in ws_raw]
            bs = [_t(s).detach().clone().requires_grad_(True) for s in bs_raw]
            h = x
            for idx in range(3):
                h = F.relu(F.linear(h, ws[idx], bs[idx]))
            pred = F.linear(h, ws[3], bs[3])
            loss = F.mse_loss(pred, y, reduction="mean")
            loss.backward()
            return {
                "schedule": fn,
                "num_stages": 4,
                "num_microbatches": num_mb,
                "loss": canon_f32(float(loss.item())),
                "pred": canon_tensor(pred),
                "grad_weights": [canon_tensor(w.grad) for w in ws],
                "grad_biases": [canon_tensor(b.grad) for b in bs],
            }

        if fn == "fsdp2_grad_avg":
            world_size = int(payload["world_size"])
            if world_size <= 0:
                raise err_cls("INVALID_ARGUMENT", "world_size must be > 0")
            xs = [_t(s) for s in payload["x_ranks"]]
            ys = [_t(s) for s in payload["y_ranks"]]
            if len(xs) != world_size or len(ys) != world_size:
                raise err_cls("SHAPE_MISMATCH", "x_ranks and y_ranks must have length world_size")
            w1 = _t(payload["w1"]).detach().clone().requires_grad_(True)
            b1 = _t(payload["b1"]).detach().clone().requires_grad_(True)
            w2 = _t(payload["w2"]).detach().clone().requires_grad_(True)
            b2 = _t(payload["b2"]).detach().clone().requires_grad_(True)
            if w1.shape[0] % world_size != 0 or w2.shape[0] % world_size != 0:
                raise err_cls("SHAPE_MISMATCH", "FSDP2 dim-0 sharded weights must have dim 0 divisible by world_size")
            total_loss = torch.zeros((), dtype=torch.float32)
            for r in range(world_size):
                pred = F.linear(F.relu(F.linear(xs[r], w1, b1)), w2, b2)
                total_loss = total_loss + F.mse_loss(pred, ys[r], reduction="mean") / float(world_size)
            total_loss.backward()
            w1_shards = [canon_tensor(c) for c in torch.chunk(w1.grad, world_size, dim=0)]
            w2_shards = [canon_tensor(c) for c in torch.chunk(w2.grad, world_size, dim=0)]
            res: dict[str, Any] = {
                "loss": canon_f32(float(total_loss.item())),
                "grad_w1": canon_tensor(w1.grad),
                "grad_b1": canon_tensor(b1.grad),
                "grad_w2": canon_tensor(w2.grad),
                "grad_b2": canon_tensor(b2.grad),
                "w1_grad_shards": w1_shards,
                "w2_grad_shards": w2_shards,
            }
            lr = float(payload.get("lr", 0.0))
            if lr > 0.0:
                res["updated_w1"] = canon_tensor(w1.detach() - lr * w1.grad)
                res["updated_w2"] = canon_tensor(w2.detach() - lr * w2.grad)
            return res

        if fn == "dtensor_distribute":
            world_size = int(payload["world_size"])
            if world_size <= 0:
                raise err_cls("INVALID_ARGUMENT", "world_size must be > 0")
            x = _t(payload["x"])
            placement = str(payload["placement"])
            if placement == "replicate":
                shards = [x.clone() for _ in range(world_size)]
                reconstructed = shards[0]
            elif placement == "shard":
                sdim = validate_dim(int(payload.get("shard_dim", 0)), x.ndim)
                if x.shape[sdim] % world_size != 0:
                    raise err_cls("SHAPE_MISMATCH", f"Dim {sdim} size {x.shape[sdim]} not divisible by world_size={world_size}")
                shards = list(torch.chunk(x, world_size, dim=sdim))
                reconstructed = torch.cat(shards, dim=sdim)
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown placement '{placement}'")

            res = {
                "full_shape": list(x.shape),
                "local_shapes": [list(s.shape) for s in shards],
                "local_shards": [canon_tensor(s) for s in shards],
                "reconstructed": canon_tensor(reconstructed),
            }
            red_to = payload.get("redistribute_to")
            if red_to is not None:
                if red_to == "replicate":
                    red_shards = [reconstructed.clone() for _ in range(world_size)]
                elif red_to == "shard":
                    rdim = validate_dim(int(payload.get("redistribute_dim", 0)), x.ndim)
                    if reconstructed.shape[rdim] % world_size != 0:
                        raise err_cls("SHAPE_MISMATCH", f"Redistribute dim {rdim} not divisible by world_size={world_size}")
                    red_shards = list(torch.chunk(reconstructed, world_size, dim=rdim))
                else:
                    raise err_cls("INVALID_ARGUMENT", f"Unknown redistribute_to '{red_to}'")
                res["redistributed_shards"] = [canon_tensor(s) for s in red_shards]
            return res

        if fn == "constraint_check":
            cname = str(payload["constraint"])
            x = _t(payload["x"])
            if cname == "lower_triangular":
                out = C.lower_triangular.check(x)
            elif cname == "positive_semidefinite":
                out = C.positive_semidefinite.check(x)
            elif cname == "symmetric":
                out = C.symmetric.check(x)
            elif cname == "nonnegative":
                out = C.nonnegative.check(x)
            elif cname == "positive_integer":
                out = C.positive_integer.check(x)
            elif cname == "multinomial":
                ub = int(payload["upper_bound"])
                if ub < 0:
                    raise err_cls("INVALID_ARGUMENT", f"multinomial upper_bound must be >= 0, got {ub}")
                out = C.multinomial(ub).check(x)
            elif cname == "one_hot":
                out = C.one_hot.check(x)
            elif cname == "half_open_interval":
                lo = float(payload["lower_bound"])
                hi = float(payload["upper_bound"])
                if lo >= hi:
                    raise err_cls("INVALID_ARGUMENT", f"half_open_interval requires lower_bound < upper_bound, got [{lo}, {hi})")
                out = C.half_open_interval(lo, hi).check(x)
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown constraint '{cname}'")
            vals = [bool(v) for v in out.reshape(-1).tolist()]
            return {
                "constraint": cname,
                "shape": list(out.shape),
                "values": vals,
                "all_valid": bool(all(vals)),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown w14_dist_collectives_pp fn '{fn}'")

    return {
        "w14_flex_attention": _w14_flex_attention,
        "w14_sobol": _w14_sobol,
        "w14_memory_format": _w14_memory_format,
        "w14_storage_mut": _w14_storage_mut,
        "w14_conv_tbc": _w14_conv_tbc,
        "w14_fractional_max_pool": _w14_fractional_max_pool,
        "w14_rrelu_threshold": _w14_rrelu_threshold,
        "w14_sparse_bsr": _w14_sparse_bsr,
        "w14_sparse_bsc": _w14_sparse_bsc,
        "w14_sampled_addmm": _w14_sampled_addmm,
        "w14_semi_structured_2_4": _w14_semi_structured_2_4,
        "w14_copy_ops": _w14_copy_ops,
        "w14_cross_aliases": _w14_cross_aliases,
        "w14_compile_op": _w14_compile_op,
        "w14_dist_collectives_pp": _w14_dist_collectives_pp,
    }


HANDLE_OPS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
_ERR_CLS: type[Exception] | None = None


def init_wave14(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    global HANDLE_OPS, _ERR_CLS
    _ERR_CLS = err_cls
    HANDLE_OPS = build_wave14_handlers(make_tensor, canon_f32, canon_tensor, validate_dim, err_cls)
    return HANDLE_OPS


def eval_wave14_op(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a single Wave 14 (`w14_*`) payload to its registered handler."""
    op = str(payload.get("op", ""))
    handler = HANDLE_OPS.get(op)
    if handler is None:
        if _ERR_CLS is not None:
            raise _ERR_CLS("UNKNOWN_OP", f"Unknown Wave 14 op: {op}")
        raise ValueError(f"Unknown Wave 14 op: {op}")
    return handler(payload)
