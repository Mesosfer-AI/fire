"""Extended PyTorch 2.14.1 Golden Oracle handlers for Waves 2-6 full migration."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn.functional as F


def _weighted_loss(out: torch.Tensor) -> torch.Tensor:
    numel = out.numel()
    w_vals = [math.sin((i + 1) * 0.37 + 77.0 * 1.13) for i in range(numel)]
    weight = torch.tensor(w_vals, dtype=out.dtype).reshape(list(out.shape))
    return (out * weight).sum()


def _parse_pair(val: Any, default: tuple[int, int], err_cls: type[Exception], name: str) -> tuple[int, int]:
    if val is None:
        return default
    if isinstance(val, int):
        return (val, val)
    if isinstance(val, list) and len(val) == 2 and all(isinstance(v, int) for v in val):
        return (int(val[0]), int(val[1]))
    raise err_cls("INVALID_ARGUMENT", f"Field '{name}' must be an int or 2-element int list")


def _apply_rope(x: torch.Tensor, theta: float, offset: int) -> torch.Tensor:
    if x.ndim != 4 or x.shape[-1] % 2 != 0:
        raise ValueError("RoPE requires 4D [B, H, T, D] with even D")
    t_len = x.shape[2]
    d = x.shape[3]
    half = d // 2
    positions = torch.arange(offset, offset + t_len, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / d))
    angles = torch.outer(positions, inv_freq)
    cos = torch.cos(angles).to(x.dtype).view(1, 1, t_len, half)
    sin = torch.sin(angles).to(x.dtype).view(1, 1, t_len, half)
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat([y1, y2], dim=-1)


def _sdpa_eval(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    enable_gqa: bool,
    window_size: int | None,
    scale: float | None,
    err_cls: type[Exception],
) -> torch.Tensor:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise err_cls("SHAPE_MISMATCH", "sdpa expects 4D [B, H, T, D] tensors")
    if q.shape[0] != k.shape[0] or k.shape[0] != v.shape[0]:
        raise err_cls("SHAPE_MISMATCH", "sdpa batch size mismatch")
    if k.shape[1] != v.shape[1] or k.shape[2] != v.shape[2] or q.shape[3] != k.shape[3]:
        raise err_cls("SHAPE_MISMATCH", "sdpa q/k/v shapes incompatible")
    hq, hkv = q.shape[1], k.shape[1]
    if enable_gqa:
        if hkv == 0 or hq % hkv != 0:
            raise err_cls("SHAPE_MISMATCH", f"sdpa GQA requires Hq ({hq}) divisible by Hkv ({hkv})")
    elif hq != hkv:
        raise err_cls("SHAPE_MISMATCH", f"sdpa head mismatch without enable_gqa: {hq} vs {hkv}")

    if window_size is not None:
        if window_size < 1:
            raise err_cls("INVALID_ARGUMENT", f"window_size must be >= 1, got {window_size}")
        tq, tk = q.shape[2], k.shape[2]
        row = torch.arange(tq).unsqueeze(1)
        col = torch.arange(tk).unsqueeze(0)
        if is_causal:
            mask = (col <= row) & ((row - col) < window_size)
        else:
            mask = (row - col).abs() < window_size
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=False, scale=scale, enable_gqa=enable_gqa
        )
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
    )


def build_full_handlers(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Constructs the 7 Waves 2-6 contract handlers bound to core driver helpers."""

    def _eval_math_linalg_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        do_bwd = bool(payload.get("backward", False))

        if fn in ("sin", "cos", "square", "reciprocal"):
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            op_map = {
                "sin": torch.sin,
                "cos": torch.cos,
                "square": torch.square,
                "reciprocal": torch.reciprocal,
            }
            out = op_map[fn](x)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "clamp":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            min_v = None if payload.get("min") is None else float(payload["min"])
            max_v = None if payload.get("max") is None else float(payload["max"])
            if min_v is None and max_v is None:
                raise err_cls("INVALID_ARGUMENT", "clamp requires at least one of min or max")
            out = torch.clamp(x, min=min_v, max=max_v)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "nd_matmul":
            a = make_tensor(payload["a"]).requires_grad_(do_bwd)
            b = make_tensor(payload["b"]).requires_grad_(do_bwd)
            try:
                out = torch.matmul(a, b)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_a"] = canon_tensor(a.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "addmm":
            bias = make_tensor(payload["bias"]).requires_grad_(do_bwd)
            mat1 = make_tensor(payload["mat1"]).requires_grad_(do_bwd)
            mat2 = make_tensor(payload["mat2"]).requires_grad_(do_bwd)
            beta = float(payload.get("beta", 1.0))
            alpha = float(payload.get("alpha", 1.0))
            try:
                out = torch.addmm(bias, mat1, mat2, beta=beta, alpha=alpha)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_bias"] = canon_tensor(bias.grad)
                res["grad_mat1"] = canon_tensor(mat1.grad)
                res["grad_mat2"] = canon_tensor(mat2.grad)
            return res

        if fn == "outer":
            a = make_tensor(payload["a"]).requires_grad_(do_bwd)
            b = make_tensor(payload["b"]).requires_grad_(do_bwd)
            if a.ndim != 1 or b.ndim != 1:
                raise err_cls("SHAPE_MISMATCH", "outer expects two 1D vectors")
            out = torch.outer(a, b)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_a"] = canon_tensor(a.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "reduce_dims":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            reduce_kind = str(payload.get("reduce", "sum"))
            raw_dims = payload.get("dims")
            keepdim = bool(payload.get("keepdim", False))
            dims = None if raw_dims is None else tuple(validate_dim(int(d), x.ndim) for d in raw_dims)
            if dims is not None and len(set(dims)) != len(dims):
                raise err_cls("INVALID_ARGUMENT", "duplicate dim in reduce_dims")
            if reduce_kind == "sum":
                out = x.sum(dim=dims, keepdim=keepdim) if dims is not None else x.sum()
            elif reduce_kind == "mean":
                out = x.mean(dim=dims, keepdim=keepdim) if dims is not None else x.mean()
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown reduce kind '{reduce_kind}'")
            if dims is None and keepdim:
                out = out.reshape([1] * x.ndim)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "var_ext":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            raw_dims = payload.get("dims")
            correction = int(payload.get("correction", 1))
            keepdim = bool(payload.get("keepdim", False))
            dims = None if raw_dims is None else tuple(validate_dim(int(d), x.ndim) for d in raw_dims)
            if dims is not None and len(set(dims)) != len(dims):
                raise err_cls("INVALID_ARGUMENT", "duplicate dim in var_ext")
            out = torch.var(x, dim=dims, correction=correction, keepdim=keepdim)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "vector_norm":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            raw_ord = payload.get("ord", 2.0)
            ord_val = float("inf") if raw_ord == "inf" else float(raw_ord)
            raw_dims = payload.get("dims")
            keepdim = bool(payload.get("keepdim", False))
            dims = None if raw_dims is None else tuple(validate_dim(int(d), x.ndim) for d in raw_dims)
            out = torch.linalg.vector_norm(x, ord=ord_val, dim=dims, keepdim=keepdim)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "min_dim":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            d = validate_dim(int(payload["dim"]), x.ndim)
            keepdim = bool(payload.get("keepdim", False))
            vals, idxs = x.min(dim=d, keepdim=keepdim)
            res = {
                "shape": list(vals.shape),
                "values": canon_tensor(vals),
                "indices": [int(v) for v in idxs.reshape(-1).tolist()],
            }
            if do_bwd:
                _weighted_loss(vals).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown math_linalg_ops fn '{fn}'")

    def _eval_conv_pool_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        do_bwd = bool(payload.get("backward", False))

        if fn == "conv1d":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            w = make_tensor(payload["weight"]).requires_grad_(do_bwd)
            b = make_tensor(payload["bias"]).requires_grad_(do_bwd) if payload.get("bias") is not None else None
            stride = int(payload.get("stride", 1))
            padding = int(payload.get("padding", 0))
            dilation = int(payload.get("dilation", 1))
            groups = int(payload.get("groups", 1))
            if stride < 1 or dilation < 1 or groups < 1 or padding < 0:
                raise err_cls("INVALID_ARGUMENT", "Invalid conv1d hyperparameters")
            if x.ndim != 3 or w.ndim != 3 or x.shape[1] != w.shape[1] * groups or w.shape[0] % groups != 0:
                raise err_cls("SHAPE_MISMATCH", "conv1d shape/groups mismatch")
            try:
                out = F.conv1d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w"] = canon_tensor(w.grad)
                if b is not None:
                    res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "conv2d":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            w = make_tensor(payload["weight"]).requires_grad_(do_bwd)
            b = make_tensor(payload["bias"]).requires_grad_(do_bwd) if payload.get("bias") is not None else None
            stride = _parse_pair(payload.get("stride"), (1, 1), err_cls, "stride")
            padding = _parse_pair(payload.get("padding"), (0, 0), err_cls, "padding")
            dilation = _parse_pair(payload.get("dilation"), (1, 1), err_cls, "dilation")
            groups = int(payload.get("groups", 1))
            if min(stride) < 1 or min(dilation) < 1 or groups < 1 or min(padding) < 0:
                raise err_cls("INVALID_ARGUMENT", "Invalid conv2d hyperparameters")
            if x.ndim != 4 or w.ndim != 4 or x.shape[1] != w.shape[1] * groups or w.shape[0] % groups != 0:
                raise err_cls("SHAPE_MISMATCH", "conv2d shape/groups mismatch")
            try:
                out = F.conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w"] = canon_tensor(w.grad)
                if b is not None:
                    res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "max_pool2d":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            ks = _parse_pair(payload.get("kernel_size"), (2, 2), err_cls, "kernel_size")
            stride = _parse_pair(payload.get("stride"), ks, err_cls, "stride")
            padding = _parse_pair(payload.get("padding"), (0, 0), err_cls, "padding")
            if x.ndim != 4:
                raise err_cls("SHAPE_MISMATCH", "max_pool2d expects 4D [N, C, H, W]")
            if min(ks) < 1 or min(stride) < 1 or min(padding) < 0:
                raise err_cls("INVALID_ARGUMENT", "Invalid max_pool2d parameters")
            try:
                out = F.max_pool2d(x, kernel_size=ks, stride=stride, padding=padding)
            except RuntimeError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "avg_pool2d":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            ks = _parse_pair(payload.get("kernel_size"), (2, 2), err_cls, "kernel_size")
            stride = _parse_pair(payload.get("stride"), ks, err_cls, "stride")
            padding = _parse_pair(payload.get("padding"), (0, 0), err_cls, "padding")
            count_include_pad = bool(payload.get("count_include_pad", True))
            if x.ndim != 4:
                raise err_cls("SHAPE_MISMATCH", "avg_pool2d expects 4D [N, C, H, W]")
            try:
                out = F.avg_pool2d(
                    x, kernel_size=ks, stride=stride, padding=padding, count_include_pad=count_include_pad
                )
            except RuntimeError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "pad":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            raw_pad = payload.get("pad")
            if not isinstance(raw_pad, list) or len(raw_pad) % 2 != 0 or len(raw_pad) // 2 > x.ndim:
                raise err_cls("INVALID_ARGUMENT", "pad must be an even-length list <= 2*ndim")
            pad_tuple = tuple(int(v) for v in raw_pad)
            val = float(payload.get("value", 0.0))
            try:
                out = F.pad(x, pad_tuple, mode="constant", value=val)
            except RuntimeError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown conv_pool_ops fn '{fn}'")

    def _eval_loss_norm_bwd_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        do_bwd = bool(payload.get("backward", False))

        if fn == "cross_entropy_ext":
            logits = make_tensor(payload["logits"]).requires_grad_(do_bwd)
            targets = make_tensor(payload["targets"], require_i32=True)
            ignore_index = int(payload.get("ignore_index", -100))
            reduction = str(payload.get("reduction", "mean"))
            label_smoothing = float(payload.get("label_smoothing", 0.0))
            if reduction not in ("mean", "sum", "none"):
                raise err_cls("INVALID_ARGUMENT", f"Invalid reduction '{reduction}'")
            if label_smoothing < 0.0 or label_smoothing > 1.0:
                raise err_cls("INVALID_ARGUMENT", "label_smoothing must be in [0.0, 1.0]")
            if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
                raise err_cls("SHAPE_MISMATCH", "cross_entropy_ext expects logits [N, V] and targets [N]")
            vocab = logits.shape[1]
            active = targets != ignore_index
            if active.any().item():
                act_vals = targets[active]
                if (act_vals < 0).any().item() or (act_vals >= vocab).any().item():
                    raise err_cls("OUT_OF_BOUNDS", f"Target index outside [0, {vocab})")
            loss = F.cross_entropy(
                logits, targets, ignore_index=ignore_index, reduction=reduction, label_smoothing=label_smoothing
            )
            if reduction == "none":
                res: dict[str, Any] = {"shape": list(loss.shape), "values": canon_tensor(loss)}
                if do_bwd:
                    _weighted_loss(loss).backward()
                    res["grad_logits"] = canon_tensor(logits.grad)
                return res
            res = {"loss": canon_f32(loss.item())}
            if do_bwd:
                loss.backward()
                res["grad_logits"] = canon_tensor(logits.grad)
            return res

        if fn == "fused_linear_ce":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            w = make_tensor(payload["weight"]).requires_grad_(do_bwd)
            b = make_tensor(payload["bias"]).requires_grad_(do_bwd) if payload.get("bias") is not None else None
            targets = make_tensor(payload["targets"], require_i32=True)
            ignore_index = int(payload.get("ignore_index", -100))
            label_smoothing = float(payload.get("label_smoothing", 0.0))
            logits = F.linear(x, w, b)
            loss = F.cross_entropy(
                logits, targets, ignore_index=ignore_index, reduction="mean", label_smoothing=label_smoothing
            )
            res = {"loss": canon_f32(loss.item())}
            if do_bwd:
                loss.backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w"] = canon_tensor(w.grad)
                if b is not None:
                    res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "rms_norm_opt":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            w = make_tensor(payload["weight"]).requires_grad_(do_bwd) if payload.get("weight") is not None else None
            eps = float(payload.get("eps", 1e-5))
            if x.ndim < 1:
                raise err_cls("SHAPE_MISMATCH", "rms_norm requires rank >= 1")
            if w is not None and (w.ndim != 1 or w.shape[0] != x.shape[-1]):
                raise err_cls("SHAPE_MISMATCH", "rms_norm weight shape mismatch")
            out = F.rms_norm(x, (x.shape[-1],), weight=w, eps=eps)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                if w is not None:
                    res["grad_w"] = canon_tensor(w.grad)
            return res

        if fn == "layer_norm_bwd":
            x = make_tensor(payload["x"]).requires_grad_(True)
            w = make_tensor(payload["weight"]).requires_grad_(True)
            b = make_tensor(payload["bias"]).requires_grad_(True)
            eps = float(payload.get("eps", 1e-5))
            out = F.layer_norm(x, (x.shape[-1],), w, b, eps)
            _weighted_loss(out).backward()
            return {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "grad_x": canon_tensor(x.grad),
                "grad_w": canon_tensor(w.grad),
                "grad_b": canon_tensor(b.grad),
            }

        if fn == "embedding_bwd":
            w = make_tensor(payload["weight"]).requires_grad_(True)
            indices = make_tensor(payload["indices"], require_i32=True)
            vocab = w.shape[0]
            if indices.numel() > 0 and ((indices < 0).any().item() or (indices >= vocab).any().item()):
                raise err_cls("OUT_OF_BOUNDS", f"Embedding index outside [0, {vocab})")
            out = F.embedding(indices, w)
            _weighted_loss(out).backward()
            return {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "grad_w": canon_tensor(w.grad),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown loss_norm_bwd_ops fn '{fn}'")

    def _eval_sdpa_gqa_bwd_ops(payload: dict[str, Any]) -> dict[str, Any]:
        do_bwd = bool(payload.get("backward", False))
        q = make_tensor(payload["q"]).requires_grad_(do_bwd)
        k = make_tensor(payload["k"]).requires_grad_(do_bwd)
        v = make_tensor(payload["v"]).requires_grad_(do_bwd)
        is_causal = bool(payload.get("is_causal", False))
        enable_gqa = bool(payload.get("enable_gqa", False))
        window_size = None if payload.get("window_size") is None else int(payload["window_size"])
        scale = None if payload.get("scale") is None else float(payload["scale"])
        out = _sdpa_eval(q, k, v, is_causal, enable_gqa, window_size, scale, err_cls)
        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if do_bwd:
            _weighted_loss(out).backward()
            res["grad_q"] = canon_tensor(q.grad)
            res["grad_k"] = canon_tensor(k.grad)
            res["grad_v"] = canon_tensor(v.grad)
        return res

    def _eval_nn_llm_block_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        do_bwd = bool(payload.get("backward", False))

        if fn == "rope":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            theta = float(payload.get("theta", 10000.0))
            offset = int(payload.get("offset", 0))
            if x.ndim != 4 or x.shape[-1] % 2 != 0:
                raise err_cls("SHAPE_MISMATCH", "rope expects 4D [B, H, T, D] with even D")
            out = _apply_rope(x, theta, offset)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "kv_cache_decode":
            qp = make_tensor(payload["q_prefill"])
            kp = make_tensor(payload["k_prefill"])
            vp = make_tensor(payload["v_prefill"])
            qs = make_tensor(payload["q_step"])
            ks = make_tensor(payload["k_step"])
            vs = make_tensor(payload["v_step"])
            enable_gqa = bool(payload.get("enable_gqa", False))
            prefill_out = _sdpa_eval(qp, kp, vp, True, enable_gqa, None, None, err_cls)
            k_all = torch.cat([kp, ks], dim=2)
            v_all = torch.cat([vp, vs], dim=2)
            step_out = _sdpa_eval(qs, k_all, v_all, False, enable_gqa, None, None, err_cls)
            return {
                "prefill_values": canon_tensor(prefill_out),
                "step_values": canon_tensor(step_out),
                "cache_len": int(k_all.shape[2]),
            }

        if fn == "swiglu_mlp":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            wg = make_tensor(payload["w_gate"]).requires_grad_(do_bwd)
            wu = make_tensor(payload["w_up"]).requires_grad_(do_bwd)
            wd = make_tensor(payload["w_down"]).requires_grad_(do_bwd)
            out = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w_gate"] = canon_tensor(wg.grad)
                res["grad_w_up"] = canon_tensor(wu.grad)
                res["grad_w_down"] = canon_tensor(wd.grad)
            return res

        if fn == "batch_norm2d":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            w = make_tensor(payload["weight"]).requires_grad_(do_bwd)
            b = make_tensor(payload["bias"]).requires_grad_(do_bwd)
            rm = make_tensor(payload["running_mean"]).clone()
            rv = make_tensor(payload["running_var"]).clone()
            training = bool(payload.get("training", True))
            momentum = float(payload.get("momentum", 0.1))
            eps = float(payload.get("eps", 1e-5))
            if x.ndim != 4:
                raise err_cls("SHAPE_MISMATCH", "batch_norm2d expects 4D [N, C, H, W]")
            out = F.batch_norm(x, rm, rv, w, b, training=training, momentum=momentum, eps=eps)
            res = {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "running_mean": canon_tensor(rm),
                "running_var": canon_tensor(rv),
            }
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w"] = canon_tensor(w.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "group_norm":
            x = make_tensor(payload["x"]).requires_grad_(do_bwd)
            num_groups = int(payload["num_groups"])
            w = make_tensor(payload["weight"]).requires_grad_(do_bwd)
            b = make_tensor(payload["bias"]).requires_grad_(do_bwd)
            eps = float(payload.get("eps", 1e-5))
            if x.ndim < 2 or num_groups < 1 or x.shape[1] % num_groups != 0:
                raise err_cls("INVALID_ARGUMENT", "group_norm requires C divisible by num_groups")
            out = F.group_norm(x, num_groups, w, b, eps)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w"] = canon_tensor(w.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "gpt_step":
            tokens = make_tensor(payload["tokens"], require_i32=True)
            targets = make_tensor(payload["targets"], require_i32=True)
            wte = make_tensor(payload["wte"]).requires_grad_(True)
            wq = make_tensor(payload["wq"]).requires_grad_(True)
            wk = make_tensor(payload["wk"]).requires_grad_(True)
            wv = make_tensor(payload["wv"]).requires_grad_(True)
            wo = make_tensor(payload["wo"]).requires_grad_(True)
            wg = make_tensor(payload["w_gate"]).requires_grad_(True)
            wu = make_tensor(payload["w_up"]).requires_grad_(True)
            wd = make_tensor(payload["w_down"]).requires_grad_(True)
            lm_head = make_tensor(payload["lm_head"]).requires_grad_(True)
            n_head = int(payload["n_head"])
            n_kv_head = int(payload["n_kv_head"])
            theta = float(payload.get("theta", 10000.0))
            eps = float(payload.get("eps", 1e-5))

            bsz, seq = tokens.shape
            d_model = wte.shape[1]
            head_dim = d_model // n_head
            x = F.embedding(tokens, wte)
            h = F.rms_norm(x, (d_model,), eps=eps)
            q = F.linear(h, wq).view(bsz, seq, n_head, head_dim).transpose(1, 2)
            k = F.linear(h, wk).view(bsz, seq, n_kv_head, head_dim).transpose(1, 2)
            v = F.linear(h, wv).view(bsz, seq, n_kv_head, head_dim).transpose(1, 2)
            q = F.rms_norm(_apply_rope(q, theta, 0), (head_dim,), eps=eps)
            k = F.rms_norm(_apply_rope(k, theta, 0), (head_dim,), eps=eps)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(n_kv_head != n_head))
            attn = attn.transpose(1, 2).contiguous().view(bsz, seq, d_model)
            x = x + F.linear(attn, wo)
            h2 = F.rms_norm(x, (d_model,), eps=eps)
            x = x + F.linear(F.silu(F.linear(h2, wg)) * F.linear(h2, wu), wd)
            x = F.rms_norm(x, (d_model,), eps=eps)
            logits = F.linear(x, lm_head).reshape(bsz * seq, -1)
            loss = F.cross_entropy(logits, targets.reshape(-1))
            loss.backward()
            return {
                "loss": canon_f32(loss.item()),
                "grad_wte": canon_tensor(wte.grad),
                "grad_lm_head": canon_tensor(lm_head.grad),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown nn_llm_block_ops fn '{fn}'")

    def _eval_optim_groups_muon_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn == "adamw_groups":
            p0 = torch.nn.Parameter(make_tensor(payload["p0"]))
            g0 = make_tensor(payload["g0"])
            p1 = torch.nn.Parameter(make_tensor(payload["p1"]))
            g1 = make_tensor(payload["g1"])
            lr0 = float(payload["lr0"])
            wd0 = float(payload["wd0"])
            lr1 = float(payload["lr1"])
            wd1 = float(payload["wd1"])
            b1 = float(payload.get("beta1", 0.9))
            b2 = float(payload.get("beta2", 0.999))
            eps = float(payload.get("eps", 1e-8))
            steps = int(payload.get("steps", 1))
            if steps < 1:
                raise err_cls("INVALID_ARGUMENT", "steps must be >= 1")
            opt = torch.optim.AdamW(
                [
                    {"params": [p0], "lr": lr0, "weight_decay": wd0},
                    {"params": [p1], "lr": lr1, "weight_decay": wd1},
                ],
                betas=(b1, b2),
                eps=eps,
            )
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                p0.grad = g0.clone()
                p1.grad = g1.clone()
                opt.step()
            return {"param0": canon_tensor(p0), "param1": canon_tensor(p1)}

        if fn == "sgd_nesterov":
            p = torch.nn.Parameter(make_tensor(payload["param"]))
            g = make_tensor(payload["grad"])
            lr = float(payload.get("lr", 0.05))
            momentum = float(payload.get("momentum", 0.9))
            wd = float(payload.get("weight_decay", 0.01))
            nesterov = bool(payload.get("nesterov", True))
            steps = int(payload.get("steps", 1))
            if steps < 1:
                raise err_cls("INVALID_ARGUMENT", "steps must be >= 1")
            opt = torch.optim.SGD([p], lr=lr, momentum=momentum, weight_decay=wd, nesterov=nesterov)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                p.grad = g.clone()
                opt.step()
            return {"shape": list(p.shape), "param": canon_tensor(p)}

        if fn == "muon_step":
            p = torch.nn.Parameter(make_tensor(payload["param"]))
            g = make_tensor(payload["grad"])
            if p.ndim != 2 or g.shape != p.shape:
                raise err_cls("SHAPE_MISMATCH", "Muon requires matching 2D param and grad")
            lr = float(payload.get("lr", 0.02))
            wd = float(payload.get("weight_decay", 0.1))
            momentum = float(payload.get("momentum", 0.95))
            nesterov = bool(payload.get("nesterov", True))
            ns_steps = int(payload.get("ns_steps", 5))
            eps = float(payload.get("eps", 1e-7))
            adjust_lr_fn = payload.get("adjust_lr_fn", "original")
            steps = int(payload.get("steps", 1))
            if steps < 1 or ns_steps < 1 or ns_steps >= 100:
                raise err_cls("INVALID_ARGUMENT", "Invalid Muon steps or ns_steps")
            opt = torch.optim.Muon(
                [p],
                lr=lr,
                weight_decay=wd,
                momentum=momentum,
                nesterov=nesterov,
                eps=eps,
                ns_steps=ns_steps,
                adjust_lr_fn=adjust_lr_fn,
            )
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                p.grad = g.clone()
                opt.step()
            return {"shape": list(p.shape), "param": canon_tensor(p)}

        if fn == "clip_grad_norm":
            raw_grads = payload.get("grads")
            if not isinstance(raw_grads, list) or len(raw_grads) == 0:
                raise err_cls("INVALID_ARGUMENT", "clip_grad_norm requires non-empty grads list")
            max_norm = float(payload["max_norm"])
            raw_nt = payload.get("norm_type", 2.0)
            norm_type = float("inf") if raw_nt == "inf" else float(raw_nt)
            params: list[torch.nn.Parameter] = []
            for spec in raw_grads:
                g = make_tensor(spec)
                p = torch.nn.Parameter(torch.zeros_like(g))
                p.grad = g.clone()
                params.append(p)
            total = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm, norm_type=norm_type)
            return {
                "total_norm": canon_f32(float(total.item())),
                "grads": [canon_tensor(p.grad) for p in params],
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown optim_groups_muon_ops fn '{fn}'")

    def _eval_amp_compile_data_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn == "grad_scaler_step":
            p = torch.nn.Parameter(make_tensor(payload["param"]))
            g = make_tensor(payload["grad"])
            lr = float(payload.get("lr", 0.1))
            init_scale = float(payload.get("init_scale", 65536.0))
            growth_factor = float(payload.get("growth_factor", 2.0))
            backoff_factor = float(payload.get("backoff_factor", 0.5))
            growth_interval = int(payload.get("growth_interval", 2))
            inject_inf = payload.get("inject_inf_step")
            steps = int(payload.get("steps", 1))
            if steps < 1 or growth_interval < 1:
                raise err_cls("INVALID_ARGUMENT", "steps and growth_interval must be >= 1")
            opt = torch.optim.SGD([p], lr=lr)
            scaler = torch.amp.GradScaler(
                "cpu",
                init_scale=init_scale,
                growth_factor=growth_factor,
                backoff_factor=backoff_factor,
                growth_interval=growth_interval,
                enabled=True,
            )
            skipped = 0
            for step_idx in range(steps):
                opt.zero_grad(set_to_none=True)
                loss = (p * g).sum()
                scaler.scale(loss).backward()
                if inject_inf is not None and step_idx == int(inject_inf):
                    p.grad = torch.full_like(g, float("inf"))
                before = p.detach().clone()
                scaler.step(opt)
                scaler.update()
                if torch.equal(before, p.detach()):
                    skipped += 1
            return {
                "scale": canon_f32(float(scaler.get_scale())),
                "skipped_steps": int(skipped),
                "param": canon_tensor(p),
            }

        if fn == "compiled_joint_bwd":
            x = make_tensor(payload["x"]).requires_grad_(True)
            w1 = make_tensor(payload["w1"]).requires_grad_(True)
            b1 = make_tensor(payload["b1"]).requires_grad_(True)
            w2 = make_tensor(payload["w2"]).requires_grad_(True)
            targets = make_tensor(payload["targets"], require_i32=True)
            h = F.silu(F.linear(x, w1, b1))
            logits = F.linear(h, w2)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            return {
                "loss": canon_f32(loss.item()),
                "grad_x": canon_tensor(x.grad),
                "grad_w1": canon_tensor(w1.grad),
                "grad_b1": canon_tensor(b1.grad),
                "grad_w2": canon_tensor(w2.grad),
            }

        if fn == "token_batcher":
            tokens = payload.get("tokens")
            if not isinstance(tokens, list) or not all(isinstance(v, int) for v in tokens):
                raise err_cls("INVALID_ARGUMENT", "tokens must be an integer array")
            bsz = int(payload.get("batch_size", 1))
            seq = int(payload.get("seq_len", 1))
            drop_last = bool(payload.get("drop_last", True))
            if bsz < 1 or seq < 1:
                raise err_cls("INVALID_ARGUMENT", "batch_size and seq_len must be >= 1")
            num_samples = max(0, (len(tokens) - 1) // seq)
            samples_x = [tokens[i * seq : (i + 1) * seq] for i in range(num_samples)]
            samples_y = [tokens[i * seq + 1 : (i + 1) * seq + 1] for i in range(num_samples)]
            inputs: list[list[int]] = []
            targets_out: list[list[int]] = []
            for start in range(0, num_samples, bsz):
                chunk_x = samples_x[start : start + bsz]
                chunk_y = samples_y[start : start + bsz]
                if drop_last and len(chunk_x) < bsz:
                    break
                inputs.append([tok for row in chunk_x for tok in row])
                targets_out.append([tok for row in chunk_y for tok in row])
            return {
                "num_batches": len(inputs),
                "inputs": inputs,
                "targets": targets_out,
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown amp_compile_data_ops fn '{fn}'")

    return {
        "math_linalg_ops": _eval_math_linalg_ops,
        "conv_pool_ops": _eval_conv_pool_ops,
        "loss_norm_bwd_ops": _eval_loss_norm_bwd_ops,
        "sdpa_gqa_bwd_ops": _eval_sdpa_gqa_bwd_ops,
        "nn_llm_block_ops": _eval_nn_llm_block_ops,
        "optim_groups_muon_ops": _eval_optim_groups_muon_ops,
        "amp_compile_data_ops": _eval_amp_compile_data_ops,
    }
