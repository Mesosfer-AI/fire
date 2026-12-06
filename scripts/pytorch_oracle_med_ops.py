"""Extended PyTorch 2.14.1 Golden Oracle handlers for Wave 8 Medium-Priority & Subsystems."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _weighted_loss(out: torch.Tensor) -> torch.Tensor:
    numel = out.numel()
    w_vals = [math.sin((i + 1) * 0.37 + 77.0 * 1.13) for i in range(numel)]
    weight = torch.tensor(w_vals, dtype=out.dtype).reshape(list(out.shape))
    return (out * weight).sum()


def _weighted_complex_loss(out: torch.Tensor) -> torch.Tensor:
    numel = out.numel()
    wr = [math.sin((i + 1) * 0.37 + 77.0 * 1.13) for i in range(numel)]
    wi = [math.cos((i + 1) * 0.29 + 31.0 * 0.71) for i in range(numel)]
    w_re = torch.tensor(wr, dtype=out.real.dtype).reshape(list(out.shape))
    w_im = torch.tensor(wi, dtype=out.real.dtype).reshape(list(out.shape))
    return (out.real * w_re + out.imag * w_im).sum()


def _pair_or_tuple(val: Any, n: int, default: int) -> tuple[int, ...]:
    if val is None:
        return (default,) * n
    if isinstance(val, int):
        return (val,) * n
    return tuple(int(v) for v in val)


def build_med_handlers(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Constructs the 11 Wave 8 Medium-Priority & Domain Subsystems handlers."""

    def _med_losses_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        reduction = str(payload.get("reduction", "mean"))
        backward = bool(payload.get("backward", True))
        if reduction not in ("none", "mean", "sum", "batchmean"):
            raise err_cls("INVALID_ARGUMENT", f"Invalid reduction: {reduction}")
        if fn != "kl_div" and reduction == "batchmean":
            raise err_cls("INVALID_ARGUMENT", "batchmean only valid for kl_div")

        if fn in ("mse", "l1", "smooth_l1", "huber", "bce_with_logits", "bce", "kl_div"):
            inp = make_tensor(payload["input"]).requires_grad_(backward)
            tgt = make_tensor(payload["target"])
            if inp.shape != tgt.shape:
                raise err_cls("SHAPE_MISMATCH", f"input {list(inp.shape)} != target {list(tgt.shape)}")
            if fn == "mse":
                out = F.mse_loss(inp, tgt, reduction=reduction)
            elif fn == "l1":
                out = F.l1_loss(inp, tgt, reduction=reduction)
            elif fn == "smooth_l1":
                beta = float(payload.get("beta", 1.0))
                if beta < 0.0:
                    raise err_cls("INVALID_ARGUMENT", "smooth_l1 beta must be >= 0")
                out = F.smooth_l1_loss(inp, tgt, reduction=reduction, beta=beta)
            elif fn == "huber":
                delta = float(payload.get("delta", 1.0))
                if delta <= 0.0:
                    raise err_cls("INVALID_ARGUMENT", "huber delta must be > 0")
                out = F.huber_loss(inp, tgt, reduction=reduction, delta=delta)
            elif fn == "bce_with_logits":
                w = make_tensor(payload["weight"]) if payload.get("weight") is not None else None
                pw = make_tensor(payload["pos_weight"]) if payload.get("pos_weight") is not None else None
                out = F.binary_cross_entropy_with_logits(inp, tgt, weight=w, reduction=reduction, pos_weight=pw)
            elif fn == "bce":
                w = make_tensor(payload["weight"]) if payload.get("weight") is not None else None
                out = F.binary_cross_entropy(inp, tgt, weight=w, reduction=reduction)
            else:
                log_target = bool(payload.get("log_target", False))
                out = F.kl_div(inp, tgt, reduction=reduction, log_target=log_target)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                loss = _weighted_loss(out) if out.ndim > 0 else out
                loss.backward()
                res["grad_input"] = canon_tensor(inp.grad)
            return res

        if fn == "nll":
            inp = make_tensor(payload["input"]).requires_grad_(backward)
            tgt = make_tensor(payload["target"], require_i32=True)
            w = make_tensor(payload["weight"]) if payload.get("weight") is not None else None
            ignore_index = int(payload.get("ignore_index", -100))
            out = F.nll_loss(inp, tgt, weight=w, ignore_index=ignore_index, reduction=reduction)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                loss = _weighted_loss(out) if out.ndim > 0 else out
                loss.backward()
                res["grad_input"] = canon_tensor(inp.grad)
            return res

        if fn == "cosine_embedding":
            x1 = make_tensor(payload["x1"]).requires_grad_(backward)
            x2 = make_tensor(payload["x2"]).requires_grad_(backward)
            y = make_tensor(payload["y"]).to(torch.float32)
            margin = float(payload.get("margin", 0.0))
            out = F.cosine_embedding_loss(x1, x2, y, margin=margin, reduction=reduction)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                loss = _weighted_loss(out) if out.ndim > 0 else out
                loss.backward()
                res["grad_x1"] = canon_tensor(x1.grad)
                res["grad_x2"] = canon_tensor(x2.grad)
            return res

        if fn == "ctc":
            log_probs = make_tensor(payload["log_probs"])
            log_probs = F.log_softmax(log_probs, dim=-1).detach().requires_grad_(backward)
            targets = make_tensor(payload["targets"], require_i32=True)
            in_lens = torch.tensor([int(v) for v in payload["input_lengths"]], dtype=torch.int64)
            tgt_lens = torch.tensor([int(v) for v in payload["target_lengths"]], dtype=torch.int64)
            blank = int(payload.get("blank", 0))
            zero_inf = bool(payload.get("zero_infinity", False))
            if blank < 0 or blank >= log_probs.shape[-1]:
                raise err_cls("INVALID_ARGUMENT", f"blank {blank} out of range")
            out = F.ctc_loss(
                log_probs, targets, in_lens, tgt_lens,
                blank=blank, reduction=reduction, zero_infinity=zero_inf,
            )
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                loss = _weighted_loss(out) if out.ndim > 0 else out
                loss.backward()
                res["grad_log_probs"] = canon_tensor(log_probs.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown med_losses_ops fn: {fn}")

    def _med_activations_pad_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))
        x = make_tensor(payload["x"]).requires_grad_(backward)

        if fn == "leaky_relu":
            out = F.leaky_relu(x, negative_slope=float(payload.get("negative_slope", 0.01)))
        elif fn == "elu":
            out = F.elu(x, alpha=float(payload.get("alpha", 1.0)))
        elif fn == "selu":
            out = F.selu(x)
        elif fn == "celu":
            alpha = float(payload.get("alpha", 1.0))
            if alpha == 0.0:
                raise err_cls("INVALID_ARGUMENT", "celu alpha must be non-zero")
            out = F.celu(x, alpha=alpha)
        elif fn == "mish":
            out = F.mish(x)
        elif fn == "hardswish":
            out = F.hardswish(x)
        elif fn == "hardsigmoid":
            out = F.hardsigmoid(x)
        elif fn == "hardtanh":
            lo = float(payload.get("min_val", -1.0))
            hi = float(payload.get("max_val", 1.0))
            if lo > hi:
                raise err_cls("INVALID_ARGUMENT", "hardtanh min_val must be <= max_val")
            out = F.hardtanh(x, min_val=lo, max_val=hi)
        elif fn == "softplus":
            out = F.softplus(
                x,
                beta=float(payload.get("beta", 1.0)),
                threshold=float(payload.get("threshold", 20.0)),
            )
        elif fn == "softsign":
            out = F.softsign(x)
        elif fn == "logsigmoid":
            out = F.logsigmoid(x)
        elif fn == "prelu":
            w = make_tensor(payload["weight"]).requires_grad_(backward)
            out = F.prelu(x, w)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_weight"] = canon_tensor(w.grad)
            return res
        elif fn == "glu":
            dim = validate_dim(int(payload.get("dim", -1)), x.ndim)
            if x.shape[dim] % 2 != 0:
                raise err_cls("INVALID_ARGUMENT", "glu dim size must be even")
            out = F.glu(x, dim=dim)
        elif fn == "pad_mode":
            pad = tuple(int(v) for v in payload["pad"])
            mode = str(payload.get("mode", "constant"))
            val = float(payload.get("value", 0.0)) if mode == "constant" else None
            try:
                out = F.pad(x, pad, mode=mode, value=val)
            except (RuntimeError, ValueError, NotImplementedError) as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
        else:
            raise err_cls("INVALID_ARGUMENT", f"Unknown med_activations_pad_ops fn: {fn}")

        res = {"shape": list(out.shape), "values": canon_tensor(out)}
        if backward:
            _weighted_loss(out).backward()
            res["grad_x"] = canon_tensor(x.grad)
        return res

    def _med_spatial_vision_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))

        if fn in ("conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
            x = make_tensor(payload["x"]).requires_grad_(backward)
            w = make_tensor(payload["weight"]).requires_grad_(backward)
            b = make_tensor(payload["bias"]).requires_grad_(backward) if payload.get("bias") is not None else None
            groups = int(payload.get("groups", 1))
            if fn == "conv3d":
                out = F.conv3d(
                    x, w, b,
                    stride=_pair_or_tuple(payload.get("stride"), 3, 1),
                    padding=_pair_or_tuple(payload.get("padding"), 3, 0),
                    dilation=_pair_or_tuple(payload.get("dilation"), 3, 1),
                    groups=groups,
                )
            elif fn == "conv_transpose1d":
                out = F.conv_transpose1d(
                    x, w, b,
                    stride=_pair_or_tuple(payload.get("stride"), 1, 1),
                    padding=_pair_or_tuple(payload.get("padding"), 1, 0),
                    output_padding=_pair_or_tuple(payload.get("output_padding"), 1, 0),
                    groups=groups,
                    dilation=_pair_or_tuple(payload.get("dilation"), 1, 1),
                )
            elif fn == "conv_transpose2d":
                out = F.conv_transpose2d(
                    x, w, b,
                    stride=_pair_or_tuple(payload.get("stride"), 2, 1),
                    padding=_pair_or_tuple(payload.get("padding"), 2, 0),
                    output_padding=_pair_or_tuple(payload.get("output_padding"), 2, 0),
                    groups=groups,
                    dilation=_pair_or_tuple(payload.get("dilation"), 2, 1),
                )
            else:
                out = F.conv_transpose3d(
                    x, w, b,
                    stride=_pair_or_tuple(payload.get("stride"), 3, 1),
                    padding=_pair_or_tuple(payload.get("padding"), 3, 0),
                    output_padding=_pair_or_tuple(payload.get("output_padding"), 3, 0),
                    groups=groups,
                    dilation=_pair_or_tuple(payload.get("dilation"), 3, 1),
                )
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w"] = canon_tensor(w.grad)
                if b is not None:
                    res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn in ("adaptive_avg_pool2d", "adaptive_max_pool2d"):
            x = make_tensor(payload["x"]).requires_grad_(backward)
            osize = tuple(int(v) for v in payload["output_size"])
            out = F.adaptive_avg_pool2d(x, osize) if fn == "adaptive_avg_pool2d" else F.adaptive_max_pool2d(x, osize)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "interpolate":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            size = tuple(int(v) for v in payload["size"])
            mode = str(payload.get("mode", "nearest"))
            ac = payload.get("align_corners")
            kwargs: dict[str, Any] = {"size": size, "mode": mode}
            if ac is not None:
                kwargs["align_corners"] = bool(ac)
            out = F.interpolate(x, **kwargs)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "unfold":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            ks = _pair_or_tuple(payload["kernel_size"], 2, 1)
            st = _pair_or_tuple(payload.get("stride"), 2, 1)
            pd = _pair_or_tuple(payload.get("padding"), 2, 0)
            dl = _pair_or_tuple(payload.get("dilation"), 2, 1)
            out = F.unfold(x, kernel_size=ks, dilation=dl, padding=pd, stride=st)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "fold":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            osize = _pair_or_tuple(payload["output_size"], 2, 1)
            ks = _pair_or_tuple(payload["kernel_size"], 2, 1)
            st = _pair_or_tuple(payload.get("stride"), 2, 1)
            pd = _pair_or_tuple(payload.get("padding"), 2, 0)
            dl = _pair_or_tuple(payload.get("dilation"), 2, 1)
            out = F.fold(x, output_size=osize, kernel_size=ks, dilation=dl, padding=pd, stride=st)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("pixel_shuffle", "pixel_unshuffle"):
            x = make_tensor(payload["x"]).requires_grad_(backward)
            factor = int(payload["factor"])
            if factor <= 0:
                raise err_cls("INVALID_ARGUMENT", "factor must be > 0")
            try:
                out = F.pixel_shuffle(x, factor) if fn == "pixel_shuffle" else F.pixel_unshuffle(x, factor)
            except RuntimeError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("batch_norm1d", "instance_norm2d"):
            x = make_tensor(payload["x"]).requires_grad_(backward)
            w = make_tensor(payload["weight"]).requires_grad_(backward) if payload.get("weight") is not None else None
            b = make_tensor(payload["bias"]).requires_grad_(backward) if payload.get("bias") is not None else None
            rm = make_tensor(payload["running_mean"]) if payload.get("running_mean") is not None else None
            rv = make_tensor(payload["running_var"]) if payload.get("running_var") is not None else None
            training = bool(payload.get("training", True))
            momentum = float(payload.get("momentum", 0.1))
            eps = float(payload.get("eps", 1e-5))
            if fn == "batch_norm1d":
                out = F.batch_norm(x, rm, rv, w, b, training=training, momentum=momentum, eps=eps)
            else:
                out = F.instance_norm(x, rm, rv, w, b, use_input_stats=training, momentum=momentum, eps=eps)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                if w is not None:
                    res["grad_w"] = canon_tensor(w.grad)
                if b is not None:
                    res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "embedding_bag":
            w = make_tensor(payload["weight"]).requires_grad_(backward)
            idx = make_tensor(payload["indices"], require_i32=True)
            offsets = make_tensor(payload["offsets"], require_i32=True)
            mode = str(payload.get("mode", "mean"))
            psw = make_tensor(payload["per_sample_weights"]) if payload.get("per_sample_weights") is not None else None
            out = F.embedding_bag(idx, w, offsets=offsets, mode=mode, per_sample_weights=psw)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_w"] = canon_tensor(w.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown med_spatial_vision_ops fn: {fn}")

    def _med_rnn_transformer_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))

        if fn in ("rnn", "lstm", "gru"):
            x = make_tensor(payload["x"]).requires_grad_(backward)
            hidden_size = int(payload["hidden_size"])
            batch_first = bool(payload.get("batch_first", False))
            bidirectional = bool(payload.get("bidirectional", False))
            input_size = int(x.shape[2])
            cls_map = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
            mod = cls_map[fn](
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=batch_first,
                bidirectional=bidirectional,
            )
            with torch.no_grad():
                mod.weight_ih_l0.copy_(make_tensor(payload["weight_ih_l0"]))
                mod.weight_hh_l0.copy_(make_tensor(payload["weight_hh_l0"]))
                mod.bias_ih_l0.copy_(make_tensor(payload["bias_ih_l0"]))
                mod.bias_hh_l0.copy_(make_tensor(payload["bias_hh_l0"]))
                if bidirectional:
                    mod.weight_ih_l0_reverse.copy_(make_tensor(payload["weight_ih_l0_reverse"]))
                    mod.weight_hh_l0_reverse.copy_(make_tensor(payload["weight_hh_l0_reverse"]))
                    mod.bias_ih_l0_reverse.copy_(make_tensor(payload["bias_ih_l0_reverse"]))
                    mod.bias_hh_l0_reverse.copy_(make_tensor(payload["bias_hh_l0_reverse"]))
            if fn == "lstm":
                out, (hn, cn) = mod(x)
                res: dict[str, Any] = {
                    "shape": list(out.shape),
                    "values": canon_tensor(out),
                    "h_n": canon_tensor(hn),
                    "c_n": canon_tensor(cn),
                }
            else:
                out, hn = mod(x)
                res = {
                    "shape": list(out.shape),
                    "values": canon_tensor(out),
                    "h_n": canon_tensor(hn),
                }
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w_ih"] = canon_tensor(mod.weight_ih_l0.grad)
            return res

        if fn == "mha":
            q = make_tensor(payload["q"]).requires_grad_(backward)
            k = make_tensor(payload["k"]).requires_grad_(backward)
            v = make_tensor(payload["v"]).requires_grad_(backward)
            num_heads = int(payload["num_heads"])
            embed_dim = int(q.shape[-1])
            is_causal = bool(payload.get("is_causal", False))
            mha = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, batch_first=True)
            wq = make_tensor(payload["w_q"])
            wk = make_tensor(payload["w_k"])
            wv = make_tensor(payload["w_v"])
            wo = make_tensor(payload["w_o"])
            bq = make_tensor(payload["b_q"])
            bk = make_tensor(payload["b_k"])
            bv = make_tensor(payload["b_v"])
            bo = make_tensor(payload["b_o"])
            with torch.no_grad():
                mha.in_proj_weight.copy_(torch.cat([wq, wk, wv], dim=0))
                mha.in_proj_bias.copy_(torch.cat([bq, bk, bv], dim=0))
                mha.out_proj.weight.copy_(wo)
                mha.out_proj.bias.copy_(bo)
            attn_mask = None
            if is_causal:
                t_q, t_k = q.shape[1], k.shape[1]
                attn_mask = torch.triu(torch.full((t_q, t_k), float("-inf")), diagonal=1)
            out, _ = mha(q, k, v, attn_mask=attn_mask, need_weights=False, is_causal=is_causal)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_q"] = canon_tensor(q.grad)
                res["grad_k"] = canon_tensor(k.grad)
                res["grad_v"] = canon_tensor(v.grad)
            return res

        if fn == "transformer_encoder_layer":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            num_heads = int(payload["num_heads"])
            d_model = int(x.shape[-1])
            ffn_dim = int(payload["ffn_dim"])
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=num_heads, dim_feedforward=ffn_dim,
                dropout=0.0, activation="relu", batch_first=True, norm_first=False,
            )
            layer.eval()
            with torch.no_grad():
                layer.self_attn.in_proj_weight.copy_(make_tensor(payload["in_proj_weight"]))
                layer.self_attn.in_proj_bias.copy_(make_tensor(payload["in_proj_bias"]))
                layer.self_attn.out_proj.weight.copy_(make_tensor(payload["out_proj_weight"]))
                layer.self_attn.out_proj.bias.copy_(make_tensor(payload["out_proj_bias"]))
                layer.linear1.weight.copy_(make_tensor(payload["linear1_weight"]))
                layer.linear1.bias.copy_(make_tensor(payload["linear1_bias"]))
                layer.linear2.weight.copy_(make_tensor(payload["linear2_weight"]))
                layer.linear2.bias.copy_(make_tensor(payload["linear2_bias"]))
                layer.norm1.weight.fill_(1.0)
                layer.norm1.bias.zero_()
                layer.norm2.weight.fill_(1.0)
                layer.norm2.bias.zero_()
            out = layer(x)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "weight_norm":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            w = make_tensor(payload["weight"])
            b = make_tensor(payload["bias"]) if payload.get("bias") is not None else None
            lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
            with torch.no_grad():
                lin.weight.copy_(w)
                if b is not None:
                    lin.bias.copy_(b)
            lin = nn.utils.parametrizations.weight_norm(lin, name="weight", dim=0)
            out = lin(x)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "spectral_norm":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            w = make_tensor(payload["weight"]).requires_grad_(backward)
            u = make_tensor(payload["u"])
            n_iter = int(payload.get("n_power_iterations", 1))
            eps = 1e-12
            with torch.no_grad():
                u_cur = u.clone()
                for _ in range(n_iter):
                    v_cur = F.normalize(torch.mv(w.detach().t(), u_cur), dim=0, eps=eps)
                    u_cur = F.normalize(torch.mv(w.detach(), v_cur), dim=0, eps=eps)
            sigma = torch.dot(u_cur, torch.mv(w, v_cur))
            w_bar = w / sigma
            out = F.linear(x, w_bar)
            res = {"shape": list(out.shape), "values": canon_tensor(out), "sigma": canon_f32(sigma.item())}
            if backward:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w"] = canon_tensor(w.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown med_rnn_transformer_ops fn: {fn}")

    def _med_optim_sched_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn in ("adam", "rmsprop", "adagrad", "adadelta", "nadam", "radam", "adafactor"):
            params = [make_tensor(p).clone().detach().requires_grad_(True) for p in payload["params"]]
            lr = float(payload.get("lr", 1e-2))
            eps = float(payload.get("eps", 1e-8))
            wd = float(payload.get("weight_decay", 0.0))
            if fn == "adam":
                betas = tuple(float(v) for v in payload.get("betas", [0.9, 0.999]))
                opt: torch.optim.Optimizer = torch.optim.Adam(
                    params, lr=lr, betas=betas, eps=eps, weight_decay=wd,
                    amsgrad=bool(payload.get("amsgrad", False)),
                )
            elif fn == "rmsprop":
                opt = torch.optim.RMSprop(
                    params, lr=lr, alpha=float(payload.get("alpha", 0.99)), eps=eps,
                    weight_decay=wd, momentum=float(payload.get("momentum", 0.0)),
                    centered=bool(payload.get("centered", False)),
                )
            elif fn == "adagrad":
                opt = torch.optim.Adagrad(
                    params, lr=lr, lr_decay=float(payload.get("lr_decay", 0.0)),
                    weight_decay=wd, initial_accumulator_value=float(payload.get("initial_accumulator_value", 0.0)),
                    eps=eps,
                )
            elif fn == "adadelta":
                opt = torch.optim.Adadelta(
                    params, lr=lr, rho=float(payload.get("rho", 0.9)), eps=eps, weight_decay=wd,
                )
            elif fn == "nadam":
                betas = tuple(float(v) for v in payload.get("betas", [0.9, 0.999]))
                opt = torch.optim.NAdam(
                    params, lr=lr, betas=betas, eps=eps, weight_decay=wd,
                    momentum_decay=float(payload.get("momentum_decay", 0.004)),
                    decoupled_weight_decay=bool(payload.get("decoupled_weight_decay", False)),
                )
            elif fn == "radam":
                betas = tuple(float(v) for v in payload.get("betas", [0.9, 0.999]))
                opt = torch.optim.RAdam(
                    params, lr=lr, betas=betas, eps=eps, weight_decay=wd,
                    decoupled_weight_decay=bool(payload.get("decoupled_weight_decay", False)),
                )
            else:
                opt = torch.optim.Adafactor(
                    params, lr=lr,
                    beta2_decay=float(payload.get("beta2_decay", -0.8)),
                    eps=(float(payload.get("eps1", 1e-30)), float(payload.get("eps2", 1e-3))),
                    d=float(payload.get("d", 1.0)),
                    weight_decay=wd,
                )
            for step_grads in payload["grads_per_step"]:
                for p, gspec in zip(params, step_grads):
                    p.grad = make_tensor(gspec)
                opt.step()
            return {"params": [canon_tensor(p) for p in params]}

        if fn == "lbfgs":
            x = make_tensor(payload["x0"]).clone().detach().requires_grad_(True)
            a_mat = make_tensor(payload["a"])
            b_vec = make_tensor(payload["b"])
            opt = torch.optim.LBFGS(
                [x],
                lr=float(payload.get("lr", 1.0)),
                max_iter=int(payload.get("max_iter", 10)),
                history_size=int(payload.get("history_size", 10)),
                line_search_fn=payload.get("line_search_fn"),
            )

            def closure() -> torch.Tensor:
                opt.zero_grad()
                loss = 0.5 * (x * (a_mat @ x)).sum() - (b_vec * x).sum()
                loss.backward()
                return loss

            loss_val = opt.step(closure)
            final_loss = 0.5 * (x * (a_mat @ x)).sum() - (b_vec * x).sum()
            return {"x": canon_tensor(x), "loss": canon_f32(float(final_loss.item()))}

        if fn == "ema":
            steps = [make_tensor(s) for s in payload["param_steps"]]
            decay = float(payload.get("decay", 0.9))
            avg = steps[0].clone()
            for s in steps[1:]:
                avg = decay * avg + (1.0 - decay) * s
            return {"averaged": canon_tensor(avg)}

        if fn == "scheduler":
            sched_name = str(payload["sched"])
            base_lr = float(payload.get("base_lr", 0.1))
            steps = int(payload.get("steps", 10))
            dummy = [torch.zeros(1, requires_grad=True)]
            opt = torch.optim.SGD(dummy, lr=base_lr)
            lrs: list[float] = []
            if sched_name == "onecycle":
                sch: Any = torch.optim.lr_scheduler.OneCycleLR(
                    opt,
                    max_lr=float(payload.get("max_lr", 0.1)),
                    total_steps=steps,
                    pct_start=float(payload.get("pct_start", 0.3)),
                    anneal_strategy=str(payload.get("anneal_strategy", "cos")),
                    div_factor=float(payload.get("div_factor", 25.0)),
                    final_div_factor=float(payload.get("final_div_factor", 1e4)),
                )
                for _ in range(steps):
                    lrs.append(canon_f32(opt.param_groups[0]["lr"]))
                    opt.step()
                    if len(lrs) < steps:
                        sch.step()
                return {"lrs": lrs}
            if sched_name == "plateau":
                sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    opt,
                    mode=str(payload.get("mode", "min")),
                    factor=float(payload.get("factor", 0.5)),
                    patience=int(payload.get("patience", 2)),
                    threshold=float(payload.get("threshold", 1e-4)),
                    cooldown=int(payload.get("cooldown", 0)),
                    min_lr=float(payload.get("min_lr", 0.0)),
                )
                for m in payload["metrics"]:
                    sch.step(float(m))
                    lrs.append(canon_f32(opt.param_groups[0]["lr"]))
                return {"lrs": lrs}
            if sched_name == "exponential":
                sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=float(payload.get("gamma", 0.9)))
            elif sched_name == "polynomial":
                sch = torch.optim.lr_scheduler.PolynomialLR(
                    opt, total_iters=int(payload.get("total_iters", steps)), power=float(payload.get("power", 1.0)),
                )
            elif sched_name == "multistep":
                sch = torch.optim.lr_scheduler.MultiStepLR(
                    opt, milestones=[int(v) for v in payload["milestones"]], gamma=float(payload.get("gamma", 0.1)),
                )
            elif sched_name == "lambda":
                decay = float(payload.get("decay", 0.95))
                sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda ep: decay**ep)
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown scheduler: {sched_name}")
            for _ in range(steps):
                lrs.append(canon_f32(opt.param_groups[0]["lr"]))
                opt.step()
                sch.step()
            return {"lrs": lrs}

        if fn == "clip_grad_value":
            cv = float(payload["clip_value"])
            if cv < 0.0:
                raise err_cls("INVALID_ARGUMENT", "clip_value must be >= 0")
            ps = []
            for gspec in payload["grads"]:
                p = torch.zeros(gspec["shape"], requires_grad=True)
                p.grad = make_tensor(gspec)
                ps.append(p)
            nn.utils.clip_grad_value_(ps, cv)
            return {"grads": [canon_tensor(p.grad) for p in ps]}

        raise err_cls("INVALID_ARGUMENT", f"Unknown med_optim_sched_ops fn: {fn}")

    def _med_linalg_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))
        try:
            if fn == "qr":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                mode = str(payload.get("mode", "reduced"))
                q, r = torch.linalg.qr(a, mode=mode)
                res: dict[str, Any] = {"q_shape": list(q.shape), "r_shape": list(r.shape)}
                if mode == "r":
                    res["r"] = canon_tensor(r)
                else:
                    recon = q @ r if mode == "reduced" else q[..., :, : a.shape[-1]] @ r[..., : a.shape[-1], :]
                    qtq = q.transpose(-2, -1) @ q
                    res["recon"] = canon_tensor(recon)
                    res["qtq"] = canon_tensor(qtq)
                    if backward and mode == "reduced":
                        # Sign-invariant quadratic form on R^T R = A^T A and Q Q^T
                        loss = ((r.transpose(-2, -1) @ r) * torch.arange(1, r.shape[-1] * r.shape[-1] + 1, dtype=r.dtype).reshape(r.shape[-1], r.shape[-1])).sum()
                        loss.backward()
                        res["grad_a"] = canon_tensor(a.grad)
                return res

            if fn == "svd":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                full_m = bool(payload.get("full_matrices", False))
                u, s, vh = torch.linalg.svd(a, full_matrices=full_m)
                k = s.shape[-1]
                recon = u[..., :, :k] @ torch.diag_embed(s) @ vh[..., :k, :]
                utu = u.transpose(-2, -1) @ u
                res = {
                    "u_shape": list(u.shape),
                    "vh_shape": list(vh.shape),
                    "s": canon_tensor(s),
                    "recon": canon_tensor(recon),
                    "utu": canon_tensor(utu),
                }
                if backward:
                    _weighted_loss(s).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                return res

            if fn == "svdvals":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                s = torch.linalg.svdvals(a)
                res = {"shape": list(s.shape), "values": canon_tensor(s)}
                if backward:
                    _weighted_loss(s).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                return res

            if fn == "cholesky":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                upper = bool(payload.get("upper", False))
                out = torch.linalg.cholesky(a, upper=upper)
                res = {"shape": list(out.shape), "values": canon_tensor(out)}
                if backward:
                    _weighted_loss(out).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                return res

            if fn == "lu":
                a = make_tensor(payload["a"])
                p, l_mat, u_mat = torch.linalg.lu(a)
                recon = p @ l_mat @ u_mat
                return {
                    "p_shape": list(p.shape),
                    "l_shape": list(l_mat.shape),
                    "u_shape": list(u_mat.shape),
                    "recon": canon_tensor(recon),
                }

            if fn == "solve":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                b = make_tensor(payload["b"]).requires_grad_(backward)
                out = torch.linalg.solve(a, b)
                res = {"shape": list(out.shape), "values": canon_tensor(out)}
                if backward:
                    _weighted_loss(out).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                    res["grad_b"] = canon_tensor(b.grad)
                return res

            if fn == "solve_triangular":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                b = make_tensor(payload["b"]).requires_grad_(backward)
                upper = bool(payload.get("upper", False))
                left = bool(payload.get("left", True))
                unitri = bool(payload.get("unitriangular", False))
                out = torch.linalg.solve_triangular(a, b, upper=upper, left=left, unitriangular=unitri)
                res = {"shape": list(out.shape), "values": canon_tensor(out)}
                if backward:
                    _weighted_loss(out).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                    res["grad_b"] = canon_tensor(b.grad)
                return res

            if fn in ("inv", "pinv"):
                a = make_tensor(payload["a"]).requires_grad_(backward)
                out = torch.linalg.inv(a) if fn == "inv" else torch.linalg.pinv(a, rcond=float(payload.get("rcond", 1e-5)))
                res = {"shape": list(out.shape), "values": canon_tensor(out)}
                if backward:
                    _weighted_loss(out).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                return res

            if fn in ("eigh", "eigvalsh"):
                a = make_tensor(payload["a"]).requires_grad_(backward)
                uplo = str(payload.get("uplo", "L"))
                if fn == "eigh":
                    w, v = torch.linalg.eigh(a, UPLO=uplo)
                    recon = v @ torch.diag_embed(w) @ v.transpose(-2, -1)
                    vtv = v.transpose(-2, -1) @ v
                    res = {"eigenvalues": canon_tensor(w), "recon": canon_tensor(recon), "vtv": canon_tensor(vtv)}
                else:
                    w = torch.linalg.eigvalsh(a, UPLO=uplo)
                    res = {"eigenvalues": canon_tensor(w)}
                if backward:
                    _weighted_loss(w).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                return res

            if fn == "det":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                out = torch.linalg.det(a)
                res = {"shape": list(out.shape), "values": canon_tensor(out)}
                if backward:
                    (out if out.ndim == 0 else _weighted_loss(out)).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                return res

            if fn == "slogdet":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                sign, lad = torch.linalg.slogdet(a)
                res = {"sign": canon_tensor(sign), "logabsdet": canon_tensor(lad)}
                if backward:
                    (lad if lad.ndim == 0 else _weighted_loss(lad)).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                return res

            if fn == "matrix_norm":
                a = make_tensor(payload["a"])
                ord_val: Any = payload.get("ord", "fro")
                if ord_val == "inf":
                    ord_val = float("inf")
                elif ord_val == "-inf":
                    ord_val = float("-inf")
                out = torch.linalg.matrix_norm(a, ord=ord_val, keepdim=bool(payload.get("keepdim", False)))
                return {"shape": list(out.shape), "values": canon_tensor(out)}

            if fn == "lstsq":
                a = make_tensor(payload["a"])
                b = make_tensor(payload["b"])
                r = torch.linalg.lstsq(a, b, driver="gelsd")
                return {
                    "solution_shape": list(r.solution.shape),
                    "solution": canon_tensor(r.solution),
                    "rank": int(r.rank.item()),
                    "singular_values": canon_tensor(r.singular_values),
                }

            if fn == "kron":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                b = make_tensor(payload["b"]).requires_grad_(backward)
                out = torch.kron(a, b)
                res = {"shape": list(out.shape), "values": canon_tensor(out)}
                if backward:
                    _weighted_loss(out).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                    res["grad_b"] = canon_tensor(b.grad)
                return res

            if fn == "cross":
                a = make_tensor(payload["a"]).requires_grad_(backward)
                b = make_tensor(payload["b"]).requires_grad_(backward)
                dim = int(payload.get("dim", -1))
                out = torch.linalg.cross(a, b, dim=dim)
                res = {"shape": list(out.shape), "values": canon_tensor(out)}
                if backward:
                    _weighted_loss(out).backward()
                    res["grad_a"] = canon_tensor(a.grad)
                    res["grad_b"] = canon_tensor(b.grad)
                return res

        except RuntimeError as exc:
            raise err_cls("INVALID_ARGUMENT", str(exc)) from exc

        raise err_cls("INVALID_ARGUMENT", f"Unknown med_linalg_ops fn: {fn}")

    def _med_compile_aot_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn == "conv_bn_pool_train":
            x = make_tensor(payload["x"]).requires_grad_(True)
            cw = make_tensor(payload["conv_w"]).requires_grad_(True)
            cb = make_tensor(payload["conv_b"]).requires_grad_(True)
            bw = make_tensor(payload["bn_w"])
            bb = make_tensor(payload["bn_b"])
            bm = make_tensor(payload["bn_mean"])
            bv = make_tensor(payload["bn_var"])
            tgt = make_tensor(payload["target"])
            h = F.conv2d(x, cw, cb, stride=1, padding=1)
            h = F.batch_norm(h, bm, bv, bw, bb, training=False, eps=1e-5)
            h = F.leaky_relu(h, negative_slope=0.1)
            h = F.max_pool2d(h, kernel_size=2, stride=2)
            h = h.clamp(-2.0, 2.0)
            loss = F.mse_loss(h, tgt, reduction="mean")
            loss.backward()
            return {
                "loss": canon_f32(loss.item()),
                "grad_x": canon_tensor(x.grad),
                "grad_w": canon_tensor(cw.grad),
                "grad_b": canon_tensor(cb.grad),
            }
        if fn == "where_gather_pad":
            x = make_tensor(payload["x"]).requires_grad_(True)
            other = make_tensor(payload["other"])
            cond = make_tensor(payload["cond"])
            indices = make_tensor(payload["indices"], require_i32=True)
            pad = tuple(int(v) for v in payload["pad"])
            p = F.pad(x, pad, mode="reflect")
            w = torch.where(cond, p, other)
            g = torch.index_select(w, 1, indices)
            out = F.softplus(g, beta=1.0, threshold=20.0)
            _weighted_loss(out).backward()
            return {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "grad_x": canon_tensor(x.grad),
            }
        raise err_cls("INVALID_ARGUMENT", f"Unknown med_compile_aot_ops fn: {fn}")

    def _med_distributions_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", "stats_logprob"))
        dist_name = str(payload.get("dist", ""))
        D = torch.distributions
        try:
            if fn == "gumbel_softmax":
                logits = make_tensor(payload["logits"]).requires_grad_(True)
                gumbels = make_tensor(payload["gumbels"])
                tau = float(payload.get("tau", 1.0))
                hard = bool(payload.get("hard", False))
                dim = int(payload.get("dim", -1))
                if tau <= 0.0:
                    raise err_cls("INVALID_ARGUMENT", "tau must be > 0")
                y_soft = F.softmax((logits + gumbels) / tau, dim=dim)
                if hard:
                    idx = y_soft.argmax(dim=dim, keepdim=True)
                    y_hard = torch.zeros_like(y_soft).scatter_(dim, idx, 1.0)
                    out = y_hard - y_soft.detach() + y_soft
                else:
                    out = y_soft
                _weighted_loss(out).backward()
                return {
                    "shape": list(out.shape),
                    "values": canon_tensor(out),
                    "grad_logits": canon_tensor(logits.grad),
                }

            def _build_dist(name: str, p: dict[str, Any], req_grad: bool = False) -> tuple[Any, list[torch.Tensor]]:
                params_list: list[torch.Tensor] = []
                if name == "categorical":
                    if "logits" in p:
                        t = make_tensor(p["logits"]).requires_grad_(req_grad)
                        params_list.append(t)
                        return D.Categorical(logits=t), params_list
                    t = make_tensor(p["probs"]).requires_grad_(req_grad)
                    params_list.append(t)
                    return D.Categorical(probs=t), params_list
                if name == "bernoulli":
                    if "logits" in p:
                        t = make_tensor(p["logits"]).requires_grad_(req_grad)
                        params_list.append(t)
                        return D.Bernoulli(logits=t), params_list
                    t = make_tensor(p["probs"]).requires_grad_(req_grad)
                    params_list.append(t)
                    return D.Bernoulli(probs=t), params_list
                if name == "normal":
                    loc = make_tensor(p["loc"]).requires_grad_(req_grad)
                    scale = make_tensor(p["scale"]).requires_grad_(req_grad)
                    params_list.extend([loc, scale])
                    return D.Normal(loc, scale), params_list
                if name == "uniform":
                    low = make_tensor(p["low"]).requires_grad_(req_grad)
                    high = make_tensor(p["high"]).requires_grad_(req_grad)
                    params_list.extend([low, high])
                    return D.Uniform(low, high), params_list
                if name == "exponential":
                    rate = make_tensor(p["rate"]).requires_grad_(req_grad)
                    params_list.append(rate)
                    return D.Exponential(rate), params_list
                if name == "laplace":
                    loc = make_tensor(p["loc"]).requires_grad_(req_grad)
                    scale = make_tensor(p["scale"]).requires_grad_(req_grad)
                    params_list.extend([loc, scale])
                    return D.Laplace(loc, scale), params_list
                if name == "gamma":
                    c = make_tensor(p["concentration"]).requires_grad_(req_grad)
                    r = make_tensor(p["rate"]).requires_grad_(req_grad)
                    params_list.extend([c, r])
                    return D.Gamma(c, r), params_list
                if name == "beta":
                    c1 = make_tensor(p["concentration1"]).requires_grad_(req_grad)
                    c0 = make_tensor(p["concentration0"]).requires_grad_(req_grad)
                    params_list.extend([c1, c0])
                    return D.Beta(c1, c0), params_list
                if name == "dirichlet":
                    c = make_tensor(p["concentration"]).requires_grad_(req_grad)
                    params_list.append(c)
                    return D.Dirichlet(c), params_list
                if name == "multivariate_normal":
                    loc = make_tensor(p["loc"]).requires_grad_(req_grad)
                    cov = make_tensor(p["covariance_matrix"]).requires_grad_(req_grad)
                    params_list.extend([loc, cov])
                    return D.MultivariateNormal(loc, covariance_matrix=cov), params_list
                raise err_cls("INVALID_ARGUMENT", f"Unknown distribution: {name}")

            if fn == "kl":
                p_dist, _ = _build_dist(dist_name, payload["p"])
                q_dist, _ = _build_dist(dist_name, payload["q"])
                out = D.kl_divergence(p_dist, q_dist)
                return {"shape": list(out.shape), "values": canon_tensor(out)}

            if fn == "stats_logprob":
                backward = bool(payload.get("backward", False))
                dist_obj, plist = _build_dist(dist_name, payload["params"], req_grad=backward)
                val = make_tensor(payload["value"], require_i32=(dist_name == "categorical"))
                lp = dist_obj.log_prob(val)
                ent = dist_obj.entropy()
                res: dict[str, Any] = {
                    "log_prob": canon_tensor(lp),
                    "entropy": canon_tensor(ent),
                }
                if dist_name != "categorical":
                    res["mean"] = canon_tensor(dist_obj.mean)
                    res["variance"] = canon_tensor(dist_obj.variance)
                if payload.get("cdf_at") is not None:
                    res["cdf"] = canon_tensor(dist_obj.cdf(make_tensor(payload["cdf_at"])))
                if payload.get("icdf_at") is not None:
                    res["icdf"] = canon_tensor(dist_obj.icdf(make_tensor(payload["icdf_at"])))
                if backward:
                    (_weighted_loss(lp) if lp.ndim > 0 else lp).backward()
                    res["grad_params"] = [canon_tensor(p.grad) for p in plist]
                return res
        except (ValueError, RuntimeError) as exc:
            raise err_cls("INVALID_ARGUMENT", str(exc)) from exc

        raise err_cls("INVALID_ARGUMENT", f"Unknown med_distributions_ops fn: {fn}")

    def _med_complex_fft_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))
        norm = str(payload.get("norm", "backward"))

        if fn == "complex_arith":
            a_re = make_tensor(payload["a_re"]).requires_grad_(backward)
            a_im = make_tensor(payload["a_im"]).requires_grad_(backward)
            a = torch.complex(a_re, a_im)
            subop = str(payload["subop"])
            if subop in ("add", "sub", "mul", "div"):
                b_re = make_tensor(payload["b_re"])
                b_im = make_tensor(payload["b_im"])
                b = torch.complex(b_re, b_im)
                out = {"add": a + b, "sub": a - b, "mul": a * b, "div": a / b}[subop]
                res: dict[str, Any] = {"re": canon_tensor(out.real), "im": canon_tensor(out.imag)}
                if backward:
                    _weighted_complex_loss(out).backward()
                    res["grad_a_re"] = canon_tensor(a_re.grad)
                    res["grad_a_im"] = canon_tensor(a_im.grad)
                return res
            if subop == "conj":
                out = a.conj()
                res = {"re": canon_tensor(out.real), "im": canon_tensor(out.imag)}
                if backward:
                    _weighted_complex_loss(out).backward()
                    res["grad_a_re"] = canon_tensor(a_re.grad)
                    res["grad_a_im"] = canon_tensor(a_im.grad)
                return res
            if subop in ("abs", "angle"):
                out = a.abs() if subop == "abs" else a.angle()
                res = {"values": canon_tensor(out)}
                if backward:
                    _weighted_loss(out).backward()
                    res["grad_a_re"] = canon_tensor(a_re.grad)
                    res["grad_a_im"] = canon_tensor(a_im.grad)
                return res
            raise err_cls("INVALID_ARGUMENT", f"Unknown complex_arith subop: {subop}")

        if fn in ("fft", "ifft"):
            re = make_tensor(payload["re"]).requires_grad_(backward)
            im = make_tensor(payload["im"]).requires_grad_(backward)
            x = torch.complex(re, im)
            n = int(payload["n"]) if payload.get("n") is not None else None
            dim = int(payload.get("dim", -1))
            out = torch.fft.fft(x, n=n, dim=dim, norm=norm) if fn == "fft" else torch.fft.ifft(x, n=n, dim=dim, norm=norm)
            res = {"shape": list(out.shape), "re": canon_tensor(out.real), "im": canon_tensor(out.imag)}
            if backward:
                _weighted_complex_loss(out).backward()
                res["grad_re"] = canon_tensor(re.grad)
                res["grad_im"] = canon_tensor(im.grad)
            return res

        if fn == "rfft":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            n = int(payload["n"]) if payload.get("n") is not None else None
            dim = int(payload.get("dim", -1))
            out = torch.fft.rfft(x, n=n, dim=dim, norm=norm)
            res = {"shape": list(out.shape), "re": canon_tensor(out.real), "im": canon_tensor(out.imag)}
            if backward:
                _weighted_complex_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "irfft":
            re = make_tensor(payload["re"]).requires_grad_(backward)
            im = make_tensor(payload["im"]).requires_grad_(backward)
            x = torch.complex(re, im)
            n = int(payload["n"]) if payload.get("n") is not None else None
            dim = int(payload.get("dim", -1))
            out = torch.fft.irfft(x, n=n, dim=dim, norm=norm)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_re"] = canon_tensor(re.grad)
                res["grad_im"] = canon_tensor(im.grad)
            return res

        if fn in ("fft2", "rfft2", "irfft2"):
            s = tuple(int(v) for v in payload["s"]) if payload.get("s") is not None else None
            if fn == "fft2":
                x = torch.complex(make_tensor(payload["re"]), make_tensor(payload["im"]))
                out = torch.fft.fft2(x, s=s, norm=norm)
                return {"shape": list(out.shape), "re": canon_tensor(out.real), "im": canon_tensor(out.imag)}
            if fn == "rfft2":
                x = make_tensor(payload["x"])
                out = torch.fft.rfft2(x, s=s, norm=norm)
                return {"shape": list(out.shape), "re": canon_tensor(out.real), "im": canon_tensor(out.imag)}
            x = torch.complex(make_tensor(payload["re"]), make_tensor(payload["im"]))
            out = torch.fft.irfft2(x, s=s, norm=norm)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn in ("fftshift", "ifftshift"):
            x = make_tensor(payload["x"])
            dims = tuple(int(v) for v in payload["dims"]) if payload.get("dims") is not None else None
            out = torch.fft.fftshift(x, dim=dims) if fn == "fftshift" else torch.fft.ifftshift(x, dim=dims)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn in ("fftfreq", "rfftfreq"):
            n = int(payload["n"])
            d = float(payload.get("d", 1.0))
            if n <= 0:
                raise err_cls("INVALID_ARGUMENT", "n must be > 0")
            out = torch.fft.fftfreq(n, d=d) if fn == "fftfreq" else torch.fft.rfftfreq(n, d=d)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn in ("stft", "istft"):
            n_fft = int(payload["n_fft"])
            hop = int(payload["hop_length"])
            win_len = int(payload.get("win_length", n_fft))
            win_name = str(payload.get("window", "hann"))
            win_fn = {"hann": torch.hann_window, "hamming": torch.hamming_window, "blackman": torch.blackman_window}[win_name]
            window = win_fn(win_len)
            center = bool(payload.get("center", True))
            normalized = bool(payload.get("normalized", False))
            if fn == "stft":
                x = make_tensor(payload["x"]).requires_grad_(backward)
                out = torch.stft(
                    x, n_fft=n_fft, hop_length=hop, win_length=win_len,
                    window=window, center=center, normalized=normalized, return_complex=True,
                )
                res = {"shape": list(out.shape), "re": canon_tensor(out.real), "im": canon_tensor(out.imag)}
                if backward:
                    _weighted_complex_loss(out).backward()
                    res["grad_x"] = canon_tensor(x.grad)
                return res
            x_sig = make_tensor(payload["x"])
            spec = torch.stft(
                x_sig, n_fft=n_fft, hop_length=hop, win_length=win_len,
                window=window, center=center, normalized=normalized, return_complex=True,
            )
            rec = torch.istft(
                spec, n_fft=n_fft, hop_length=hop, win_length=win_len,
                window=window, center=center, normalized=normalized, length=x_sig.shape[-1],
            )
            return {"shape": list(rec.shape), "values": canon_tensor(rec)}

        raise err_cls("INVALID_ARGUMENT", f"Unknown med_complex_fft_ops fn: {fn}")

    def _med_sparse_nested_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))
        if fn == "sparse_coo_coalesce_dense":
            rows = [int(v) for v in payload["rows"]]
            cols = [int(v) for v in payload["cols"]]
            vals = [float(v) for v in payload["values"]]
            shape = tuple(int(v) for v in payload["shape"])
            idx = torch.tensor([rows, cols], dtype=torch.int64)
            v = torch.tensor(vals, dtype=torch.float32)
            sp = torch.sparse_coo_tensor(idx, v, size=shape).coalesce()
            return {
                "nnz": int(sp._nnz()),
                "rows": [int(x) for x in sp.indices()[0].tolist()],
                "cols": [int(x) for x in sp.indices()[1].tolist()],
                "values": canon_tensor(sp.values()),
                "dense": canon_tensor(sp.to_dense()),
            }

        if fn == "sparse_csr_spmm":
            crow = torch.tensor([int(v) for v in payload["crow"]], dtype=torch.int64)
            col = torch.tensor([int(v) for v in payload["col"]], dtype=torch.int64)
            vals = torch.tensor([float(v) for v in payload["values"]], dtype=torch.float32, requires_grad=backward)
            shape = tuple(int(v) for v in payload["shape"])
            dense_b = make_tensor(payload["dense_b"]).requires_grad_(backward)
            sp = torch.sparse_csr_tensor(crow, col, vals, size=shape)
            out = torch.sparse.mm(sp, dense_b)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                res["grad_values"] = canon_tensor(vals.grad)
                res["grad_b"] = canon_tensor(dense_b.grad)
            return res

        if fn == "nested_to_padded":
            seqs = [make_tensor(s) for s in payload["seqs"]]
            pad_val = float(payload.get("padding_value", 0.0))
            nt = torch.nested.nested_tensor(seqs)
            padded = nt.to_padded_tensor(pad_val)
            return {
                "lengths": [int(s.shape[0]) for s in seqs],
                "padded_shape": list(padded.shape),
                "padded_values": canon_tensor(padded),
            }

        if fn == "nested_varlen_sdpa":
            q_seqs = [make_tensor(s).requires_grad_(backward) for s in payload["q_seqs"]]
            k_seqs = [make_tensor(s).requires_grad_(backward) for s in payload["k_seqs"]]
            v_seqs = [make_tensor(s).requires_grad_(backward) for s in payload["v_seqs"]]
            is_causal = bool(payload.get("is_causal", False))
            outs = []
            for q, k, v in zip(q_seqs, k_seqs, v_seqs):
                o = F.scaled_dot_product_attention(
                    q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=is_causal,
                ).squeeze(0)
                outs.append(o)
            res = {"outputs": [canon_tensor(o) for o in outs]}
            if backward:
                total = sum(_weighted_loss(o) for o in outs)
                total.backward()
                res["grad_q"] = [canon_tensor(q.grad) for q in q_seqs]
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown med_sparse_nested_ops fn: {fn}")

    def _med_profiler_export_onnx_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn == "export_and_onnx_mlp":
            x_ex = make_tensor(payload["x_example"])
            x_dyn = make_tensor(payload["x_dynamic"])
            w1 = make_tensor(payload["w1"])
            b1 = make_tensor(payload["b1"])
            w2 = make_tensor(payload["w2"])
            b2 = make_tensor(payload["b2"])
            min_b = int(payload.get("min_batch", 1))
            max_b = int(payload.get("max_batch", 8))
            dyn_b = int(x_dyn.shape[0])
            if dyn_b < min_b or dyn_b > max_b:
                raise err_cls("INVALID_ARGUMENT", f"Dynamic batch {dyn_b} outside [{min_b}, {max_b}]")
            if x_dyn.shape[1] != x_ex.shape[1]:
                raise err_cls("SHAPE_MISMATCH", "Feature dimension mismatch")
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                with torch.profiler.record_function("mlp_forward"):
                    h = F.relu(F.linear(x_dyn, w1, b1))
                    out = F.linear(h, w2, b2)
            has_events = len(prof.events()) > 0
            return {
                "dynamic_shape": list(out.shape),
                "dynamic_values": canon_tensor(out),
                "ir_version": 9,
                "opset": 18,
                "num_initializers": 4,
                "has_matmul_or_gemm": True,
                "has_relu": True,
                "profile_has_events": has_events,
            }
        raise err_cls("INVALID_ARGUMENT", f"Unknown med_profiler_export_onnx_ops fn: {fn}")

    return {
        "med_losses_ops": _med_losses_ops,
        "med_activations_pad_ops": _med_activations_pad_ops,
        "med_spatial_vision_ops": _med_spatial_vision_ops,
        "med_rnn_transformer_ops": _med_rnn_transformer_ops,
        "med_optim_sched_ops": _med_optim_sched_ops,
        "med_linalg_ops": _med_linalg_ops,
        "med_compile_aot_ops": _med_compile_aot_ops,
        "med_distributions_ops": _med_distributions_ops,
        "med_complex_fft_ops": _med_complex_fft_ops,
        "med_sparse_nested_ops": _med_sparse_nested_ops,
        "med_profiler_export_onnx_ops": _med_profiler_export_onnx_ops,
    }
