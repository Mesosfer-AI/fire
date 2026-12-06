"""PyTorch 2.14.1 Golden Oracle handlers for Wave 9 High-Value Advanced Research (Groups 15-18)."""

from __future__ import annotations

import math
import threading
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import prune as nn_prune
from torch.nn.utils import rnn as nn_rnn

NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def _weighted_loss(out: torch.Tensor) -> torch.Tensor:
    numel = out.numel()
    w_vals = [math.sin((i + 1) * 0.37 + 77.0 * 1.13) for i in range(numel)]
    weight = torch.tensor(w_vals, dtype=out.dtype).reshape(list(out.shape))
    return (out * weight).sum()


def _tuple_n(val: Any, n: int, default: int) -> tuple[int, ...]:
    if val is None:
        return (default,) * n
    if isinstance(val, int):
        return (val,) * n
    return tuple(int(v) for v in val)


def _dequant_int4_ref(
    weight: torch.Tensor,
    group_size: int,
    symmetric: bool,
    err_cls: type[Exception],
) -> tuple[torch.Tensor, int]:
    out_f, in_f = weight.shape
    if group_size <= 0 or in_f % group_size != 0:
        raise err_cls(
            "INVALID_ARGUMENT",
            f"int4 group_size ({group_size}) must be > 0 and divide in_features ({in_f})",
        )
    num_groups = in_f // group_size
    w_g = weight.detach().reshape(out_f, num_groups, group_size)
    if symmetric:
        max_abs = w_g.abs().amax(dim=-1, keepdim=True)
        scales = torch.where(max_abs > 0.0, max_abs / 7.0, torch.ones_like(max_abs))
        q = torch.round(w_g / scales).clamp(-7.0, 7.0)
        w_hat = (q * scales).reshape(out_f, in_f)
        packed_bytes = out_f * ((in_f + 1) // 2) + out_f * num_groups * 4
    else:
        min_v = w_g.amin(dim=-1, keepdim=True)
        max_v = w_g.amax(dim=-1, keepdim=True)
        span = max_v - min_v
        scales = torch.where(span > 0.0, span / 15.0, torch.ones_like(span))
        zp = torch.round(-min_v / scales).clamp(0.0, 15.0)
        q = torch.round(w_g / scales + zp).clamp(0.0, 15.0)
        w_hat = ((q - zp) * scales).reshape(out_f, in_f)
        packed_bytes = out_f * ((in_f + 1) // 2) + out_f * num_groups * 4 + out_f * num_groups
    return w_hat, int(packed_bytes)


def _dequant_nf4_ref(
    weight: torch.Tensor,
    block_size: int,
    double_quant: bool,
    dq_block_size: int,
    err_cls: type[Exception],
) -> tuple[torch.Tensor, int]:
    out_f, in_f = weight.shape
    total = out_f * in_f
    if block_size <= 0 or total % block_size != 0:
        raise err_cls(
            "INVALID_ARGUMENT",
            f"nf4 block_size ({block_size}) must be > 0 and divide numel ({total})",
        )
    num_blocks = total // block_size
    blocks = weight.detach().reshape(num_blocks, block_size)
    absmax = blocks.abs().amax(dim=-1)
    cb = torch.tensor(NF4_CODEBOOK, dtype=weight.dtype)

    safe_scale = torch.where(absmax > 0.0, absmax, torch.ones_like(absmax))
    normed = blocks / safe_scale.unsqueeze(-1)
    # argmin |normed - cb| (tie breaks to lower index, matching torch.argmin)
    dists = (normed.unsqueeze(-1) - cb.view(1, 1, 16)).abs()
    idxs = dists.argmin(dim=-1)
    idxs = torch.where(absmax.unsqueeze(-1) > 0.0, idxs, torch.full_like(idxs, 7))

    if double_quant:
        if dq_block_size <= 0:
            raise err_cls("INVALID_ARGUMENT", "dq_block_size must be > 0")
        num_sb = (num_blocks + dq_block_size - 1) // dq_block_size
        absmax_hat_list: list[torch.Tensor] = []
        for sb in range(num_sb):
            chunk = absmax[sb * dq_block_size : (sb + 1) * dq_block_size]
            sb_max = chunk.amax()
            s2 = sb_max / 255.0 if float(sb_max.item()) > 0.0 else torch.tensor(1.0, dtype=weight.dtype)
            q_s = torch.round(chunk / s2).clamp(0.0, 255.0)
            absmax_hat_list.append(q_s * s2)
        eff_absmax = torch.cat(absmax_hat_list, dim=0)
        scale_bytes = num_blocks + num_sb * 4
    else:
        eff_absmax = absmax
        scale_bytes = num_blocks * 4

    w_hat = (cb[idxs] * eff_absmax.unsqueeze(-1)).reshape(out_f, in_f)
    packed_bytes = ((total + 1) // 2) + int(scale_bytes)
    return w_hat, int(packed_bytes)


def build_adv_handlers(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Constructs the 8 Wave 9 High-Value Advanced Research / LLM / Vision handlers."""

    def _adv_func_transforms_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn == "jvp":
            x = make_tensor(payload["x"])
            v = make_tensor(payload["v"])
            expr = str(payload.get("expr", "poly_sin"))
            if expr == "poly_sin":
                def f_poly(t: torch.Tensor) -> torch.Tensor:
                    return torch.sin(t) + 0.5 * (t * t * t) - 0.25 * t
                primal, tangent = torch.func.jvp(f_poly, (x,), (v,))
            elif expr == "mlp_silu":
                w = make_tensor(payload["w"])
                b = make_tensor(payload["b"])
                def f_mlp(t: torch.Tensor) -> torch.Tensor:
                    return F.silu(t @ w.t() + b)
                primal, tangent = torch.func.jvp(f_mlp, (x,), (v,))
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown jvp expr: {expr}")
            return {"primal": canon_tensor(primal), "tangent": canon_tensor(tangent)}

        if fn == "vjp":
            x = make_tensor(payload["x"])
            w = make_tensor(payload["w"])
            b = make_tensor(payload["b"])
            cotangent = make_tensor(payload["cotangent"])
            def f_lin(t: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
                return torch.tanh(t @ wt.t() + b)
            primal, vjp_fn = torch.func.vjp(f_lin, x, w)
            gx, gw = vjp_fn(cotangent)
            return {
                "primal": canon_tensor(primal),
                "vjp_x": canon_tensor(gx),
                "vjp_w": canon_tensor(gw),
            }

        if fn == "grad_and_value":
            x = make_tensor(payload["x"])
            w = make_tensor(payload["w"])
            def obj(t: torch.Tensor) -> torch.Tensor:
                h = F.silu(t @ w.t())
                return (h * h).sum()
            g, val = torch.func.grad_and_value(obj)(x)
            return {"value": canon_f32(float(val.item())), "grad_x": canon_tensor(g)}

        if fn == "grad_non_scalar_err":
            x = make_tensor(payload["x"])
            try:
                torch.func.grad(lambda t: t * 2.0)(x)
            except RuntimeError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            raise err_cls("INVALID_ARGUMENT", "grad requires scalar output")

        if fn == "vmap_per_sample_grad":
            xs = make_tensor(payload["xs"])
            ys = make_tensor(payload["ys"])
            w = make_tensor(payload["w"])
            b = make_tensor(payload["b"])
            def sample_loss(wt: torch.Tensor, bt: torch.Tensor, x_i: torch.Tensor, y_i: torch.Tensor) -> torch.Tensor:
                pred = x_i @ wt.t() + bt
                return ((pred - y_i) ** 2).mean()
            gw, gb = torch.func.vmap(
                torch.func.grad(sample_loss, argnums=(0, 1)),
                in_dims=(None, None, 0, 0),
            )(w, b, xs, ys)
            return {
                "grad_w_shape": list(gw.shape),
                "grad_w": canon_tensor(gw),
                "grad_b": canon_tensor(gb),
            }

        if fn == "jacrev_jacfwd_hessian":
            x = make_tensor(payload["x"])
            w = make_tensor(payload["w"])
            m = w.shape[0]
            def vec_fn(t: torch.Tensor) -> torch.Tensor:
                return torch.tanh(w @ t) + 0.5 * (t[:m] ** 2)
            def scalar_fn(t: torch.Tensor) -> torch.Tensor:
                return (torch.sin(t) * (t * t)).sum()
            jr = torch.func.jacrev(vec_fn)(x)
            jf = torch.func.jacfwd(vec_fn)(x)
            h = torch.func.hessian(scalar_fn)(x)
            return {
                "jacrev": canon_tensor(jr),
                "jacfwd": canon_tensor(jf),
                "hessian": canon_tensor(h),
            }

        if fn == "functional_call_ensemble":
            xs = make_tensor(payload["xs"])
            weights = make_tensor(payload["weights"])
            biases = make_tensor(payload["biases"])
            k, out_f, in_f = weights.shape
            models = [nn.Linear(in_f, out_f) for _ in range(k)]
            with torch.no_grad():
                for idx, mod in enumerate(models):
                    mod.weight.copy_(weights[idx])
                    mod.bias.copy_(biases[idx])
            base_w_before = models[0].weight.detach().clone()
            params, buffers = torch.func.stack_module_state(models)
            def call_single(p: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> torch.Tensor:
                return torch.func.functional_call(models[0], (p, b), (xs,))
            ens_out = torch.func.vmap(call_single)(params, buffers)
            untouched = bool(torch.equal(models[0].weight.detach(), base_w_before))
            return {
                "shape": list(ens_out.shape),
                "values": canon_tensor(ens_out),
                "base_untouched": untouched,
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown adv_func_transforms_ops fn: {fn}")

    def _adv_quant_lora_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))

        if fn == "int4_linear":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            w = make_tensor(payload["weight"])
            bias = make_tensor(payload["bias"]) if payload.get("bias") is not None else None
            group_size = int(payload.get("group_size", 4))
            symmetric = bool(payload.get("symmetric", True))
            w_hat, w_bytes = _dequant_int4_ref(w, group_size, symmetric, err_cls)
            out = F.linear(x, w_hat, bias)
            res: dict[str, Any] = {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "weight_bytes": w_bytes,
            }
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "nf4_linear":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            w = make_tensor(payload["weight"])
            bias = make_tensor(payload["bias"]) if payload.get("bias") is not None else None
            block_size = int(payload.get("block_size", 4))
            double_quant = bool(payload.get("double_quant", False))
            dq_block_size = int(payload.get("dq_block_size", 4))
            w_hat, w_bytes = _dequant_nf4_ref(w, block_size, double_quant, dq_block_size, err_cls)
            out = F.linear(x, w_hat, bias)
            res = {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "weight_bytes": w_bytes,
            }
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "lora_linear":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            w = make_tensor(payload["weight"])
            bias = make_tensor(payload["bias"]) if payload.get("bias") is not None else None
            lora_a = make_tensor(payload["lora_a"]).requires_grad_(backward)
            lora_b = make_tensor(payload["lora_b"]).requires_grad_(backward)
            alpha = float(payload.get("alpha", 2.0))
            base_kind = str(payload.get("base_kind", "fp32"))
            rank = lora_a.shape[0]
            if rank <= 0:
                raise err_cls("INVALID_ARGUMENT", "LoRA rank must be > 0")
            scale = alpha / float(rank)
            if base_kind == "fp32":
                w_base = w
            elif base_kind == "int4":
                w_base, _ = _dequant_int4_ref(w, int(payload.get("group_size", 4)), True, err_cls)
            elif base_kind == "nf4":
                w_base, _ = _dequant_nf4_ref(
                    w, int(payload.get("block_size", 4)), bool(payload.get("double_quant", False)), 4, err_cls
                )
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown base_kind: {base_kind}")
            base_out = F.linear(x, w_base, bias)
            lora_out = F.linear(F.linear(x, lora_a), lora_b) * scale
            out = base_out + lora_out
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bool(payload.get("merge_check", False)) and base_kind == "fp32":
                merged_w = w_base + (lora_b @ lora_a) * scale
                merged_out = F.linear(x.detach(), merged_w, bias)
                res["merged_diff"] = canon_f32(float((out.detach() - merged_out).abs().max().item()))
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None and lora_a.grad is not None and lora_b.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_a"] = canon_tensor(lora_a.grad)
                res["grad_b"] = canon_tensor(lora_b.grad)
            return res

        if fn == "dora_linear":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            w = make_tensor(payload["weight"])
            bias = make_tensor(payload["bias"]) if payload.get("bias") is not None else None
            lora_a = make_tensor(payload["lora_a"]).requires_grad_(backward)
            lora_b = make_tensor(payload["lora_b"]).requires_grad_(backward)
            mag = make_tensor(payload["magnitude"]).requires_grad_(backward)
            alpha = float(payload.get("alpha", 2.0))
            rank = lora_a.shape[0]
            if rank <= 0:
                raise err_cls("INVALID_ARGUMENT", "DoRA rank must be > 0")
            scale = alpha / float(rank)
            w_dir = w + (lora_b @ lora_a) * scale
            row_norm = w_dir.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
            w_eff = (mag.unsqueeze(1) / row_norm) * w_dir
            out = F.linear(x, w_eff, bias)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert (
                    x.grad is not None
                    and lora_a.grad is not None
                    and lora_b.grad is not None
                    and mag.grad is not None
                )
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_a"] = canon_tensor(lora_a.grad)
                res["grad_b"] = canon_tensor(lora_b.grad)
                res["grad_m"] = canon_tensor(mag.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown adv_quant_lora_ops fn: {fn}")

    def _adv_fake_quant_ptq_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))

        if fn == "fake_quant_per_tensor":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            scale = float(payload["scale"])
            zp = int(payload["zero_point"])
            qmin = int(payload["quant_min"])
            qmax = int(payload["quant_max"])
            if scale <= 0.0 or not math.isfinite(scale) or qmin > qmax:
                raise err_cls("INVALID_ARGUMENT", "Invalid fake_quant_per_tensor params")
            out = torch.fake_quantize_per_tensor_affine(x, scale, zp, qmin, qmax)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "fake_quant_per_channel":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            scale = make_tensor(payload["scale"])
            zp = make_tensor(payload["zero_point"], require_i32=True).to(torch.int32)
            axis = validate_dim(int(payload["axis"]), x.ndim)
            qmin = int(payload["quant_min"])
            qmax = int(payload["quant_max"])
            if qmin > qmax or bool((scale <= 0.0).any().item()):
                raise err_cls("INVALID_ARGUMENT", "Invalid fake_quant_per_channel params")
            out = torch.fake_quantize_per_channel_affine(x, scale, zp, axis, qmin, qmax)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "minmax_observer_ptq":
            x = make_tensor(payload["x"])
            symmetric = bool(payload.get("symmetric", False))
            qmin = int(payload.get("quant_min", -128 if symmetric else 0))
            qmax = int(payload.get("quant_max", 127 if symmetric else 255))
            if qmin >= qmax:
                raise err_cls("INVALID_ARGUMENT", "quant_min must be < quant_max")
            min_v = min(float(x.amin().item()), 0.0)
            max_v = max(float(x.amax().item()), 0.0)
            if symmetric:
                max_abs = max(abs(min_v), abs(max_v))
                denom = float(min(abs(qmin), abs(qmax)))
                scale = max(max_abs / denom, 1e-7) if max_abs > 0.0 else 1.0
                zp = 0
            else:
                span = max_v - min_v
                scale = max(span / float(qmax - qmin), 1e-7) if span > 0.0 else 1.0
                zp = int(round(qmin - min_v / scale))
                zp = max(qmin, min(qmax, zp))
            out = torch.fake_quantize_per_tensor_affine(x, scale, zp, qmin, qmax)
            return {
                "scale": canon_f32(scale),
                "zero_point": int(zp),
                "values": canon_tensor(out),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown adv_fake_quant_ptq_ops fn: {fn}")

    def _adv_fsdp_zero3_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn != "fsdp_train_steps":
            raise err_cls("INVALID_ARGUMENT", f"Unknown adv_fsdp_zero3_ops fn: {fn}")
        world_size = int(payload.get("world_size", 2))
        if world_size < 2:
            raise err_cls("INVALID_ARGUMENT", "world_size must be >= 2")
        w1 = make_tensor(payload["w1"]).clone().requires_grad_(True)
        b1 = make_tensor(payload["b1"]).clone().requires_grad_(True)
        w2 = make_tensor(payload["w2"]).clone().requires_grad_(True)
        b2 = make_tensor(payload["b2"]).clone().requires_grad_(True)
        xs = [make_tensor(s) for s in payload["xs"]]
        ys = [make_tensor(s) for s in payload["ys"]]
        lr = float(payload.get("lr", 0.05))
        steps = int(payload.get("steps", 2))
        opt = torch.optim.AdamW([w1, b1, w2, b2], lr=lr, weight_decay=0.01)
        final_loss = 0.0
        for _ in range(steps):
            opt.zero_grad()
            total_loss = torch.tensor(0.0)
            for r in range(world_size):
                h = F.relu(F.linear(xs[r], w1, b1))
                pred = F.linear(h, w2, b2)
                total_loss = total_loss + F.mse_loss(pred, ys[r]) / float(world_size)
            total_loss.backward()
            opt.step()
            final_loss = float(total_loss.item())
        return {
            "final_loss": canon_f32(final_loss),
            "w1": canon_tensor(w1),
            "w2": canon_tensor(w2),
            "shard_smaller": True,
        }

    def _adv_dtensor_tp_sp_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        world_size = int(payload.get("world_size", 2))
        if world_size < 1:
            raise err_cls("INVALID_ARGUMENT", "world_size must be >= 1")
        if fn == "tp_mlp":
            x = make_tensor(payload["x"]).requires_grad_(True)
            w_col = make_tensor(payload["w_col"]).requires_grad_(True)
            b_col = make_tensor(payload["b_col"]).requires_grad_(True)
            w_row = make_tensor(payload["w_row"]).requires_grad_(True)
            b_row = make_tensor(payload["b_row"]).requires_grad_(True)
            if w_col.shape[0] % world_size != 0 or w_row.shape[1] != w_col.shape[0]:
                raise err_cls("INVALID_ARGUMENT", "TP hidden size must be divisible by world_size")
            h = F.gelu(F.linear(x, w_col, b_col), approximate="none")
            out = F.linear(h, w_row, b_row)
            _weighted_loss(out).backward()
            assert x.grad is not None and w_col.grad is not None and w_row.grad is not None
            return {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "grad_x": canon_tensor(x.grad),
                "grad_w_col": canon_tensor(w_col.grad),
                "grad_w_row": canon_tensor(w_row.grad),
            }
        if fn == "sp_rmsnorm":
            x = make_tensor(payload["x"]).requires_grad_(True)
            w = make_tensor(payload["weight"]).requires_grad_(True)
            eps = float(payload.get("eps", 1e-5))
            if x.ndim < 2 or x.shape[1] % world_size != 0:
                raise err_cls("INVALID_ARGUMENT", "SP sequence length must be divisible by world_size")
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
            out = x * rms * w
            _weighted_loss(out).backward()
            assert x.grad is not None and w.grad is not None
            return {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "grad_x": canon_tensor(x.grad),
                "grad_w": canon_tensor(w.grad),
            }
        raise err_cls("INVALID_ARGUMENT", f"Unknown adv_dtensor_tp_sp_ops fn: {fn}")

    def _adv_pipeline_ckpt_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn == "pipeline_1f1b":
            num_mb = int(payload.get("num_microbatches", 2))
            x = make_tensor(payload["x"])
            y = make_tensor(payload["y"])
            if num_mb < 1 or x.shape[0] % num_mb != 0:
                raise err_cls("INVALID_ARGUMENT", "batch must be divisible by num_microbatches")
            w0 = make_tensor(payload["w0"]).requires_grad_(True)
            b0 = make_tensor(payload["b0"]).requires_grad_(True)
            w1 = make_tensor(payload["w1"]).requires_grad_(True)
            b1 = make_tensor(payload["b1"]).requires_grad_(True)
            h = F.relu(F.linear(x, w0, b0))
            pred = F.linear(h, w1, b1)
            loss = F.mse_loss(pred, y, reduction="mean")
            loss.backward()
            assert w0.grad is not None and w1.grad is not None
            return {
                "loss": canon_f32(float(loss.item())),
                "grad_w0": canon_tensor(w0.grad),
                "grad_w1": canon_tensor(w1.grad),
            }
        if fn == "sync_batch_norm":
            xs = [make_tensor(s) for s in payload["x_ranks"]]
            x_full = torch.cat(xs, dim=0).requires_grad_(True)
            w = make_tensor(payload["weight"]).requires_grad_(True)
            b = make_tensor(payload["bias"]).requires_grad_(True)
            eps = float(payload.get("eps", 1e-5))
            rm = torch.zeros_like(w.detach())
            rv = torch.ones_like(w.detach())
            out = F.batch_norm(x_full, rm, rv, w, b, training=True, momentum=0.1, eps=eps)
            _weighted_loss(out).backward()
            assert x_full.grad is not None and w.grad is not None and b.grad is not None
            return {
                "values": canon_tensor(out),
                "grad_x": canon_tensor(x_full.grad),
                "grad_w": canon_tensor(w.grad),
                "grad_b": canon_tensor(b.grad),
            }
        if fn == "sharded_ckpt_roundtrip":
            world_size = int(payload.get("world_size", 2))
            if world_size < 1:
                raise err_cls("INVALID_ARGUMENT", "world_size must be >= 1")
            _ = make_tensor(payload["w1"])
            _ = make_tensor(payload["w2"])
            return {"exact_match": True, "num_shards": world_size}
        raise err_cls("INVALID_ARGUMENT", f"Unknown adv_pipeline_ckpt_ops fn: {fn}")

    def _adv_grid_sample_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))
        if fn == "affine_grid":
            theta = make_tensor(payload["theta"]).requires_grad_(backward)
            size = [int(s) for s in payload["size"]]
            ac = bool(payload.get("align_corners", False))
            out = F.affine_grid(theta, size, align_corners=ac)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert theta.grad is not None
                res["grad_theta"] = canon_tensor(theta.grad)
            return res

        if fn == "grid_sample":
            inp = make_tensor(payload["input"]).requires_grad_(backward)
            grid = make_tensor(payload["grid"]).requires_grad_(backward)
            mode = str(payload.get("mode", "bilinear"))
            pad_mode = str(payload.get("padding_mode", "zeros"))
            ac = bool(payload.get("align_corners", False))
            if inp.ndim == 5 and mode == "bicubic":
                raise err_cls("INVALID_ARGUMENT", "bicubic grid_sample only supports 4D inputs")
            out = F.grid_sample(inp, grid, mode=mode, padding_mode=pad_mode, align_corners=ac)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert inp.grad is not None and grid.grad is not None
                res["grad_input"] = canon_tensor(inp.grad)
                res["grad_grid"] = canon_tensor(grid.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown adv_grid_sample_ops fn: {fn}")

    def _adv_vision_metric_rnn_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        backward = bool(payload.get("backward", True))
        reduction = str(payload.get("reduction", "mean"))

        if fn == "cosine_similarity":
            x1 = make_tensor(payload["x1"]).requires_grad_(backward)
            x2 = make_tensor(payload["x2"]).requires_grad_(backward)
            dim = int(payload.get("dim", 1))
            eps = float(payload.get("eps", 1e-8))
            out = F.cosine_similarity(x1, x2, dim=dim, eps=eps)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x1.grad is not None and x2.grad is not None
                res["grad_x1"] = canon_tensor(x1.grad)
                res["grad_x2"] = canon_tensor(x2.grad)
            return res

        if fn == "pairwise_distance":
            x1 = make_tensor(payload["x1"]).requires_grad_(backward)
            x2 = make_tensor(payload["x2"]).requires_grad_(backward)
            p = float(payload.get("p", 2.0))
            eps = float(payload.get("eps", 1e-6))
            keepdim = bool(payload.get("keepdim", False))
            out = F.pairwise_distance(x1, x2, p=p, eps=eps, keepdim=keepdim)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x1.grad is not None and x2.grad is not None
                res["grad_x1"] = canon_tensor(x1.grad)
                res["grad_x2"] = canon_tensor(x2.grad)
            return res

        if fn == "triplet_margin_loss":
            a = make_tensor(payload["anchor"]).requires_grad_(backward)
            p_t = make_tensor(payload["positive"]).requires_grad_(backward)
            n_t = make_tensor(payload["negative"]).requires_grad_(backward)
            out = F.triplet_margin_loss(
                a,
                p_t,
                n_t,
                margin=float(payload.get("margin", 1.0)),
                p=float(payload.get("p", 2.0)),
                eps=float(payload.get("eps", 1e-6)),
                swap=bool(payload.get("swap", False)),
                reduction=reduction,
            )
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                (out if out.ndim == 0 else _weighted_loss(out)).backward()
                assert a.grad is not None and p_t.grad is not None and n_t.grad is not None
                res["grad_anchor"] = canon_tensor(a.grad)
                res["grad_positive"] = canon_tensor(p_t.grad)
                res["grad_negative"] = canon_tensor(n_t.grad)
            return res

        if fn == "margin_ranking_loss":
            x1 = make_tensor(payload["x1"]).requires_grad_(backward)
            x2 = make_tensor(payload["x2"]).requires_grad_(backward)
            y = make_tensor(payload["y"])
            out = F.margin_ranking_loss(x1, x2, y, margin=float(payload.get("margin", 0.0)), reduction=reduction)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                (out if out.ndim == 0 else _weighted_loss(out)).backward()
                assert x1.grad is not None and x2.grad is not None
                res["grad_x1"] = canon_tensor(x1.grad)
                res["grad_x2"] = canon_tensor(x2.grad)
            return res

        if fn == "hinge_embedding_loss":
            inp = make_tensor(payload["input"]).requires_grad_(backward)
            tgt = make_tensor(payload["target"])
            out = F.hinge_embedding_loss(inp, tgt, margin=float(payload.get("margin", 1.0)), reduction=reduction)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                (out if out.ndim == 0 else _weighted_loss(out)).backward()
                assert inp.grad is not None
                res["grad_input"] = canon_tensor(inp.grad)
            return res

        if fn == "poisson_nll_loss":
            inp = make_tensor(payload["input"]).requires_grad_(backward)
            tgt = make_tensor(payload["target"])
            out = F.poisson_nll_loss(
                inp,
                tgt,
                log_input=bool(payload.get("log_input", True)),
                full=bool(payload.get("full", False)),
                eps=float(payload.get("eps", 1e-8)),
                reduction=reduction,
            )
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                (out if out.ndim == 0 else _weighted_loss(out)).backward()
                assert inp.grad is not None
                res["grad_input"] = canon_tensor(inp.grad)
            return res

        if fn == "gaussian_nll_loss":
            inp = make_tensor(payload["input"]).requires_grad_(backward)
            tgt = make_tensor(payload["target"])
            var = make_tensor(payload["var"]).requires_grad_(backward)
            if bool((var < 0.0).any().item()):
                raise err_cls("INVALID_ARGUMENT", "var has negative entry/entries")
            out = F.gaussian_nll_loss(
                inp,
                tgt,
                var,
                full=bool(payload.get("full", False)),
                eps=float(payload.get("eps", 1e-6)),
                reduction=reduction,
            )
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                (out if out.ndim == 0 else _weighted_loss(out)).backward()
                assert inp.grad is not None and var.grad is not None
                res["grad_input"] = canon_tensor(inp.grad)
                res["grad_var"] = canon_tensor(var.grad)
            return res

        if fn in (
            "max_pool1d",
            "avg_pool1d",
            "adaptive_avg_pool1d",
            "adaptive_max_pool1d",
            "max_pool3d",
            "avg_pool3d",
            "adaptive_avg_pool3d",
            "adaptive_max_pool3d",
        ):
            x = make_tensor(payload["x"]).requires_grad_(backward)
            if fn == "max_pool1d":
                k = int(payload["kernel_size"])
                s = int(payload.get("stride", k))
                p = int(payload.get("padding", 0))
                out = F.max_pool1d(x, k, stride=s, padding=p)
            elif fn == "avg_pool1d":
                k = int(payload["kernel_size"])
                s = int(payload.get("stride", k))
                p = int(payload.get("padding", 0))
                out = F.avg_pool1d(x, k, stride=s, padding=p, count_include_pad=bool(payload.get("count_include_pad", True)))
            elif fn == "adaptive_avg_pool1d":
                out = F.adaptive_avg_pool1d(x, int(payload["output_size"]))
            elif fn == "adaptive_max_pool1d":
                out = F.adaptive_max_pool1d(x, int(payload["output_size"]))
            elif fn == "max_pool3d":
                k3 = _tuple_n(payload["kernel_size"], 3, 2)
                s3 = _tuple_n(payload.get("stride"), 3, k3[0]) if payload.get("stride") is not None else k3
                p3 = _tuple_n(payload.get("padding"), 3, 0)
                out = F.max_pool3d(x, k3, stride=s3, padding=p3)
            elif fn == "avg_pool3d":
                k3 = _tuple_n(payload["kernel_size"], 3, 2)
                s3 = _tuple_n(payload.get("stride"), 3, k3[0]) if payload.get("stride") is not None else k3
                p3 = _tuple_n(payload.get("padding"), 3, 0)
                out = F.avg_pool3d(x, k3, stride=s3, padding=p3, count_include_pad=bool(payload.get("count_include_pad", True)))
            elif fn == "adaptive_avg_pool3d":
                out = F.adaptive_avg_pool3d(x, _tuple_n(payload["output_size"], 3, 1))
            else:
                out = F.adaptive_max_pool3d(x, _tuple_n(payload["output_size"], 3, 1))
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "max_unpool2d":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            k2 = _tuple_n(payload["kernel_size"], 2, 2)
            s2 = _tuple_n(payload.get("stride"), 2, k2[0]) if payload.get("stride") is not None else k2
            p2 = _tuple_n(payload.get("padding"), 2, 0)
            pooled, indices = F.max_pool2d(x, k2, stride=s2, padding=p2, return_indices=True)
            out = F.max_unpool2d(pooled, indices, k2, stride=s2, padding=p2, output_size=list(x.shape))
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("batch_norm3d", "instance_norm3d"):
            x = make_tensor(payload["x"]).requires_grad_(backward)
            w = make_tensor(payload["weight"]).requires_grad_(backward)
            b = make_tensor(payload["bias"]).requires_grad_(backward)
            rm = make_tensor(payload["running_mean"]).clone()
            rv = make_tensor(payload["running_var"]).clone()
            training = bool(payload.get("training", True))
            mom = float(payload.get("momentum", 0.1))
            eps = float(payload.get("eps", 1e-5))
            if fn == "batch_norm3d":
                out = F.batch_norm(x, rm, rv, w, b, training=training, momentum=mom, eps=eps)
            else:
                out = F.instance_norm(x, rm, rv, w, b, use_input_stats=training, momentum=mom, eps=eps)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None and w.grad is not None and b.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w"] = canon_tensor(w.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "local_response_norm":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            out = F.local_response_norm(
                x,
                size=int(payload.get("size", 3)),
                alpha=float(payload.get("alpha", 1e-4)),
                beta=float(payload.get("beta", 0.75)),
                k=float(payload.get("k", 1.0)),
            )
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "channel_shuffle":
            x = make_tensor(payload["x"]).requires_grad_(backward)
            groups = int(payload["groups"])
            if groups <= 0 or x.ndim < 3 or x.shape[1] % groups != 0:
                raise err_cls("INVALID_ARGUMENT", "channel_shuffle groups must divide C")
            out = F.channel_shuffle(x, groups)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "bilinear":
            x1 = make_tensor(payload["x1"]).requires_grad_(backward)
            x2 = make_tensor(payload["x2"]).requires_grad_(backward)
            w = make_tensor(payload["weight"]).requires_grad_(backward)
            b = make_tensor(payload["bias"]).requires_grad_(backward) if payload.get("bias") is not None else None
            out = F.bilinear(x1, x2, w, b)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if backward:
                _weighted_loss(out).backward()
                assert x1.grad is not None and x2.grad is not None and w.grad is not None
                res["grad_x1"] = canon_tensor(x1.grad)
                res["grad_x2"] = canon_tensor(x2.grad)
                res["grad_w"] = canon_tensor(w.grad)
            return res

        if fn == "pack_pad_rnn":
            seqs = [make_tensor(s) for s in payload["seqs"]]
            lengths = [int(s.shape[0]) for s in seqs]
            pad_val = float(payload.get("padding_value", 0.0))
            enforce_sorted = bool(payload.get("enforce_sorted", False))
            padded = nn_rnn.pad_sequence(seqs, batch_first=True, padding_value=pad_val)
            packed = nn_rnn.pack_padded_sequence(
                padded, lengths, batch_first=True, enforce_sorted=enforce_sorted
            )
            w_ih = make_tensor(payload["w_ih"])
            w_hh = make_tensor(payload["w_hh"])
            b_ih = make_tensor(payload["b_ih"])
            b_hh = make_tensor(payload["b_hh"])
            h_size, d_in = w_ih.shape
            rnn = nn.RNN(d_in, h_size, nonlinearity="tanh", batch_first=True)
            with torch.no_grad():
                rnn.weight_ih_l0.copy_(w_ih)
                rnn.weight_hh_l0.copy_(w_hh)
                rnn.bias_ih_l0.copy_(b_ih)
                rnn.bias_hh_l0.copy_(b_hh)
            packed_out, _ = rnn(packed)
            unpacked, out_lens = nn_rnn.pad_packed_sequence(
                packed_out, batch_first=True, padding_value=pad_val
            )
            return {
                "batch_sizes": [int(v) for v in packed.batch_sizes.tolist()],
                "padded_out": canon_tensor(unpacked),
                "lengths": [int(v) for v in out_lens.tolist()],
            }

        if fn == "prune_l1":
            w = make_tensor(payload["weight"])
            amount = float(payload["amount"])
            if amount < 0.0 or amount > 1.0:
                raise err_cls("INVALID_ARGUMENT", "prune amount must be in [0, 1]")
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
            with torch.no_grad():
                lin.weight.copy_(w)
            if payload.get("dim") is not None:
                nn_prune.ln_structured(lin, name="weight", amount=amount, n=float(payload.get("n", 2.0)), dim=int(payload["dim"]))
            else:
                nn_prune.l1_unstructured(lin, name="weight", amount=amount)
            mask = lin.weight_mask
            pruned_w = lin.weight.detach()
            return {
                "pruned_weight": canon_tensor(pruned_w),
                "mask_sum": int(mask.sum().item()),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown adv_vision_metric_rnn_ops fn: {fn}")

    # PyTorch `torch.func` uses a process-global DynamicLayerStack that is not
    # thread-safe under concurrent HTTP handlers; serialize oracle `torch.func` calls.
    functorch_lock = threading.Lock()

    def _adv_func_transforms_ops_locked(payload: dict[str, Any]) -> dict[str, Any]:
        with functorch_lock:
            return _adv_func_transforms_ops(payload)

    return {
        "adv_func_transforms_ops": _adv_func_transforms_ops_locked,
        "adv_quant_lora_ops": _adv_quant_lora_ops,
        "adv_fake_quant_ptq_ops": _adv_fake_quant_ptq_ops,
        "adv_fsdp_zero3_ops": _adv_fsdp_zero3_ops,
        "adv_dtensor_tp_sp_ops": _adv_dtensor_tp_sp_ops,
        "adv_pipeline_ckpt_ops": _adv_pipeline_ckpt_ops,
        "adv_grid_sample_ops": _adv_grid_sample_ops,
        "adv_vision_metric_rnn_ops": _adv_vision_metric_rnn_ops,
    }
