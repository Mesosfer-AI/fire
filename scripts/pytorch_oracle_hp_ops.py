"""Extended PyTorch 2.14.1 Golden Oracle handlers for Wave 7 High-Priority migration."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS_FP8 = 1e-12


def _weighted_loss(out: torch.Tensor) -> torch.Tensor:
    numel = out.numel()
    w_vals = [math.sin((i + 1) * 0.37 + 77.0 * 1.13) for i in range(numel)]
    weight = torch.tensor(w_vals, dtype=out.dtype).reshape(list(out.shape))
    return (out * weight).sum()


def _parse_fp8_dtype(name: str, err_cls: type[Exception]) -> torch.dtype:
    if name == "f8e4m3fn":
        return torch.float8_e4m3fn
    if name == "f8e5m2":
        return torch.float8_e5m2
    raise err_cls("INVALID_ARGUMENT", f"Unsupported FP8 dtype: {name}")


def _parse_dtype(name: str, err_cls: type[Exception]) -> torch.dtype:
    mapping = {
        "f32": torch.float32,
        "f64": torch.float64,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
        "f8e4m3fn": torch.float8_e4m3fn,
        "f8e5m2": torch.float8_e5m2,
        "i32": torch.int32,
        "i64": torch.int64,
        "u8": torch.uint8,
        "bool": torch.bool,
    }
    if name not in mapping:
        raise err_cls("INVALID_ARGUMENT", f"Unknown dtype: {name}")
    return mapping[name]


@torch.no_grad()
def _to_fp8(x: torch.Tensor, fp8_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_max = torch.finfo(fp8_dtype).max
    amax = x.float().abs().max()
    scale = (fp8_max / amax.double().clamp(min=EPS_FP8)).float()
    x_clamped = (x.float() * scale).clamp(-fp8_max, fp8_max)
    x_fp8 = x_clamped.to(fp8_dtype)
    inv_scale = scale.reciprocal()
    return x_fp8, inv_scale


class _OracleFloat8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, input_2d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        in_fp8, in_inv = _to_fp8(input_2d, torch.float8_e4m3fn)
        w_fp8, w_inv = _to_fp8(weight, torch.float8_e4m3fn)
        ctx.save_for_backward(in_fp8, in_inv, w_fp8, w_inv)
        return torch._scaled_mm(
            in_fp8,
            w_fp8.t(),
            scale_a=in_inv,
            scale_b=w_inv,
            out_dtype=input_2d.dtype,
            use_fast_accum=True,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        in_fp8, in_inv, w_fp8, w_inv = ctx.saved_tensors
        go_fp8, go_inv = _to_fp8(grad_output.contiguous(), torch.float8_e5m2)
        w_col = w_fp8.t().contiguous().t()
        grad_input = torch._scaled_mm(
            go_fp8,
            w_col,
            scale_a=go_inv,
            scale_b=w_inv,
            out_dtype=grad_output.dtype,
            use_fast_accum=False,
        )
        go_t = go_fp8.t().contiguous()
        in_col = in_fp8.t().contiguous().t()
        grad_weight = torch._scaled_mm(
            go_t,
            in_col,
            scale_a=go_inv,
            scale_b=in_inv,
            out_dtype=grad_output.dtype,
            use_fast_accum=False,
        )
        return grad_input, grad_weight


class _OracleCustomQuad(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float, bias: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.scale = scale
        return scale * x * x + bias

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (x,) = ctx.saved_tensors
        return grad_output * (2.0 * ctx.scale * x), None, None


def build_hp_handlers(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Constructs the 6 Wave 7 High-Priority contract handlers."""

    def _eval_scan_transform_einsum_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        do_bwd = bool(payload.get("backward", False))

        if fn in ("cumsum", "cumprod"):
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            out = torch.cumsum(x, dim=dim) if fn == "cumsum" else torch.cumprod(x, dim=dim)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "roll":
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            shifts = [int(s) for s in payload["shifts"]]
            dims_raw = payload.get("dims")
            if dims_raw is None:
                if len(shifts) != 1:
                    raise err_cls("INVALID_ARGUMENT", "roll with dims=None requires single shift")
                out = torch.roll(x, shifts=shifts[0], dims=None)
            else:
                dims = [validate_dim(int(d), x.ndim) for d in dims_raw]
                if len(shifts) != len(dims):
                    raise err_cls("INVALID_ARGUMENT", "roll shifts and dims must have same length")
                out = torch.roll(x, shifts=tuple(shifts), dims=tuple(dims))
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "flip":
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            dims = [validate_dim(int(d), x.ndim) for d in payload["dims"]]
            if len(set(dims)) != len(dims):
                raise err_cls("INVALID_ARGUMENT", "flip dims must be unique")
            out = torch.flip(x, dims=dims)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("repeat", "tile"):
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            key = "repeats" if fn == "repeat" else "reps"
            reps = [int(r) for r in payload[key]]
            if any(r < 0 for r in reps):
                raise err_cls("INVALID_ARGUMENT", f"{fn} sizes must be non-negative")
            if fn == "repeat":
                if len(reps) < x.ndim:
                    raise err_cls("SHAPE_MISMATCH", "repeat dims must be >= input ndim")
                out = x.repeat(*reps)
            else:
                out = torch.tile(x, tuple(reps))
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "unbind":
            x = make_tensor(payload["x"])
            dim = validate_dim(int(payload.get("dim", 0)), x.ndim)
            slices = torch.unbind(x, dim=dim)
            return {
                "count": len(slices),
                "shapes": [list(s.shape) for s in slices],
                "slices": [canon_tensor(s) for s in slices],
            }

        if fn == "movedim":
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            src = [validate_dim(int(d), x.ndim) for d in payload["source"]]
            dst = [validate_dim(int(d), x.ndim) for d in payload["destination"]]
            if len(src) != len(dst) or len(set(src)) != len(src) or len(set(dst)) != len(dst):
                raise err_cls("INVALID_ARGUMENT", "movedim source/destination must have matching unique dims")
            out = torch.movedim(x, tuple(src), tuple(dst))
            res = {
                "shape": list(out.shape),
                "strides": list(out.stride()),
                "values": canon_tensor(out),
            }
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "diag":
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            if x.ndim not in (1, 2):
                raise err_cls("SHAPE_MISMATCH", f"diag expects 1D or 2D tensor, got {x.ndim}D")
            diagonal = int(payload.get("diagonal", 0))
            out = torch.diag(x, diagonal=diagonal)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "diagonal":
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            if x.ndim < 2:
                raise err_cls("SHAPE_MISMATCH", f"diagonal expects ndim >= 2, got {x.ndim}")
            offset = int(payload.get("offset", 0))
            dim1 = validate_dim(int(payload.get("dim1", 0)), x.ndim)
            dim2 = validate_dim(int(payload.get("dim2", 1)), x.ndim)
            if dim1 == dim2:
                raise err_cls("INVALID_ARGUMENT", "diagonal dim1 and dim2 must differ")
            out = torch.diagonal(x, offset=offset, dim1=dim1, dim2=dim2)
            res = {
                "shape": list(out.shape),
                "strides": list(out.stride()),
                "storage_offset": int(out.storage_offset()),
                "values": canon_tensor(out),
            }
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "trace":
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            if x.ndim != 2:
                raise err_cls("SHAPE_MISMATCH", f"trace expects 2D tensor, got {x.ndim}D")
            out = torch.trace(x)
            res = {"value": canon_f32(out.item())}
            if do_bwd:
                out.backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "einsum":
            eq = str(payload["equation"])
            ops = [make_tensor(spec).clone().requires_grad_(do_bwd) for spec in payload["operands"]]
            try:
                out = torch.einsum(eq, *ops)
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "size" in msg or "dimension" in msg or "shape" in msg:
                    raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grads"] = [canon_tensor(op.grad) for op in ops]
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown hp_scan_transform_einsum_ops fn '{fn}'")

    def _eval_math_set_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        do_bwd = bool(payload.get("backward", False))

        unary_fns = {
            "asin": torch.asin,
            "acos": torch.acos,
            "atan": torch.atan,
            "sinh": torch.sinh,
            "cosh": torch.cosh,
            "erf": torch.erf,
            "erfc": torch.erfc,
            "expm1": torch.expm1,
            "log1p": torch.log1p,
            "floor": torch.floor,
            "ceil": torch.ceil,
            "round": torch.round,
            "trunc": torch.trunc,
            "sign": torch.sign,
        }
        if fn in unary_fns:
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            out = unary_fns[fn](x)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "atan2":
            y = make_tensor(payload["y"]).clone().requires_grad_(do_bwd)
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            out = torch.atan2(y, x)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_y"] = canon_tensor(y.grad)
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("fmod", "remainder"):
            a = make_tensor(payload["a"]).clone().requires_grad_(do_bwd)
            b = make_tensor(payload["b"])
            out = torch.fmod(a, b) if fn == "fmod" else torch.remainder(a, b)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_a"] = canon_tensor(a.grad)
            return res

        if fn == "lerp":
            start = make_tensor(payload["start"]).clone().requires_grad_(do_bwd)
            end = make_tensor(payload["end"]).clone().requires_grad_(do_bwd)
            w_raw = payload["weight"]
            if isinstance(w_raw, dict):
                w = make_tensor(w_raw).clone().requires_grad_(do_bwd)
                out = torch.lerp(start, end, w)
                res = {"shape": list(out.shape), "values": canon_tensor(out)}
                if do_bwd:
                    _weighted_loss(out).backward()
                    res["grad_start"] = canon_tensor(start.grad)
                    res["grad_end"] = canon_tensor(end.grad)
                    res["grad_weight"] = canon_tensor(w.grad)
                return res
            wf = float(w_raw)
            out = torch.lerp(start, end, wf)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_start"] = canon_tensor(start.grad)
                res["grad_end"] = canon_tensor(end.grad)
            return res

        if fn == "nan_to_num":
            shape = list(payload["shape"])
            raw_vals = []
            for v in payload["x_special"]:
                if v == "nan":
                    raw_vals.append(float("nan"))
                elif v == "inf":
                    raw_vals.append(float("inf"))
                elif v == "-inf":
                    raw_vals.append(float("-inf"))
                else:
                    raw_vals.append(float(v))
            x = torch.tensor(raw_vals, dtype=torch.float32).reshape(shape)
            nan_v = float(payload.get("nan", 0.0))
            posinf_v = float(payload.get("posinf", 1e4))
            neginf_v = float(payload.get("neginf", -1e4))
            out = torch.nan_to_num(x, nan=nan_v, posinf=posinf_v, neginf=neginf_v)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "one_hot":
            idx = make_tensor(payload["indices"], require_i32=True)
            num_classes = int(payload.get("num_classes", -1))
            if idx.numel() > 0 and (idx < 0).any().item():
                raise err_cls("OUT_OF_BOUNDS", "one_hot indices must be non-negative")
            if num_classes != -1 and num_classes <= 0:
                raise err_cls("INVALID_ARGUMENT", f"one_hot num_classes must be -1 or > 0, got {num_classes}")
            if num_classes > 0 and idx.numel() > 0 and (idx >= num_classes).any().item():
                raise err_cls("OUT_OF_BOUNDS", f"one_hot index >= num_classes ({num_classes})")
            out = F.one_hot(idx, num_classes=num_classes)
            return {
                "shape": list(out.shape),
                "values": [int(v) for v in out.reshape(-1).tolist()],
            }

        if fn == "nonzero":
            x = make_tensor(payload["x"])
            out = torch.nonzero(x, as_tuple=False)
            return {
                "shape": list(out.shape),
                "indices": [int(v) for v in out.reshape(-1).tolist()],
            }

        if fn == "unique":
            is_int = "i32_data" in payload["x"]
            x = make_tensor(payload["x"], require_i32=is_int)
            sorted_flag = bool(payload.get("sorted", True))
            ret_inv = bool(payload.get("return_inverse", True))
            ret_cnt = bool(payload.get("return_counts", True))
            res_tuple = torch.unique(
                x, sorted=sorted_flag, return_inverse=ret_inv, return_counts=ret_cnt
            )
            if not ret_inv and not ret_cnt:
                vals = res_tuple
                out_d: dict[str, Any] = {
                    "values": [int(v) for v in vals.tolist()] if is_int else canon_tensor(vals)
                }
                return out_d
            idx_pos = 1
            vals = res_tuple[0]
            out_d = {"values": [int(v) for v in vals.tolist()] if is_int else canon_tensor(vals)}
            if ret_inv:
                inv = res_tuple[idx_pos]
                idx_pos += 1
                out_d["inverse"] = [int(v) for v in inv.reshape(-1).tolist()]
            if ret_cnt:
                cnts = res_tuple[idx_pos]
                out_d["counts"] = [int(v) for v in cnts.reshape(-1).tolist()]
            return out_d

        if fn == "bincount":
            x = make_tensor(payload["x"], require_i32=True)
            if x.ndim != 1:
                raise err_cls("SHAPE_MISMATCH", "bincount input must be 1D")
            if x.numel() > 0 and (x < 0).any().item():
                raise err_cls("INVALID_ARGUMENT", "bincount input must be non-negative")
            minlength = int(payload.get("minlength", 0))
            if minlength < 0:
                raise err_cls("INVALID_ARGUMENT", "bincount minlength must be >= 0")
            if payload.get("weights") is not None:
                w = make_tensor(payload["weights"])
                if w.shape != x.shape:
                    raise err_cls("SHAPE_MISMATCH", "bincount weights shape must match input")
                out = torch.bincount(x, weights=w, minlength=minlength)
                return {"shape": list(out.shape), "values": canon_tensor(out.float())}
            out = torch.bincount(x, minlength=minlength)
            return {"shape": list(out.shape), "values": [int(v) for v in out.tolist()]}

        raise err_cls("INVALID_ARGUMENT", f"Unknown hp_math_set_ops fn '{fn}'")

    def _eval_adv_indexing_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        do_bwd = bool(payload.get("backward", False))

        if fn in ("scatter", "scatter_add"):
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            index = make_tensor(payload["index"], require_i32=True)
            src = make_tensor(payload["src"]).clone().requires_grad_(do_bwd)
            if index.ndim != x.ndim or src.ndim != x.ndim:
                raise err_cls("SHAPE_MISMATCH", f"{fn} expects index and src with same ndim as x")
            if index.numel() > 0 and ((index < 0).any().item() or (index >= x.shape[dim]).any().item()):
                raise err_cls("OUT_OF_BOUNDS", f"{fn} index out of bounds for dim {dim}")
            try:
                out = x.scatter(dim, index, src) if fn == "scatter" else x.scatter_add(dim, index, src)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_src"] = canon_tensor(src.grad)
            return res

        if fn == "scatter_scalar":
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            index = make_tensor(payload["index"], require_i32=True)
            val = float(payload["value"])
            if index.ndim != x.ndim:
                raise err_cls("SHAPE_MISMATCH", "scatter_scalar expects index with same ndim as x")
            if index.numel() > 0 and ((index < 0).any().item() or (index >= x.shape[dim]).any().item()):
                raise err_cls("OUT_OF_BOUNDS", f"scatter_scalar index out of bounds for dim {dim}")
            out = x.scatter(dim, index, val)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "take_along_dim":
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            indices = make_tensor(payload["indices"], require_i32=True)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            if indices.ndim != x.ndim:
                raise err_cls("SHAPE_MISMATCH", "take_along_dim expects indices with same ndim as x")
            if indices.numel() > 0 and (
                (indices < -x.shape[dim]).any().item() or (indices >= x.shape[dim]).any().item()
            ):
                raise err_cls("OUT_OF_BOUNDS", "take_along_dim index out of bounds")
            out = torch.take_along_dim(x, indices, dim=dim)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("index_add", "index_copy"):
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            index = make_tensor(payload["index"], require_i32=True)
            source = make_tensor(payload["source"]).clone().requires_grad_(do_bwd)
            if index.ndim != 1:
                raise err_cls("SHAPE_MISMATCH", f"{fn} index must be 1D")
            if index.numel() > 0 and ((index < 0).any().item() or (index >= x.shape[dim]).any().item()):
                raise err_cls("OUT_OF_BOUNDS", f"{fn} index out of bounds")
            if fn == "index_add":
                alpha = float(payload.get("alpha", 1.0))
                out = x.index_add(dim, index, source, alpha=alpha)
            else:
                out = x.index_copy(dim, index, source)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_source"] = canon_tensor(source.grad)
            return res

        if fn == "index_fill":
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            index = make_tensor(payload["index"], require_i32=True)
            val = float(payload["value"])
            if index.ndim != 1:
                raise err_cls("SHAPE_MISMATCH", "index_fill index must be 1D")
            if index.numel() > 0 and ((index < 0).any().item() or (index >= x.shape[dim]).any().item()):
                raise err_cls("OUT_OF_BOUNDS", "index_fill index out of bounds")
            out = x.index_fill(dim, index, val)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("adv_index", "adv_index_put"):
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            idx_list = [make_tensor(spec, require_i32=True) for spec in payload["indices"]]
            if not idx_list or len(idx_list) > x.ndim:
                raise err_cls("SHAPE_MISMATCH", "adv_index requires 1..=x.ndim index tensors")
            for d, idx in enumerate(idx_list):
                if idx.numel() > 0 and (
                    (idx < -x.shape[d]).any().item() or (idx >= x.shape[d]).any().item()
                ):
                    raise err_cls("OUT_OF_BOUNDS", f"adv_index out of bounds on dim {d}")
            try:
                if fn == "adv_index":
                    out = x[tuple(idx_list)]
                    res = {"shape": list(out.shape), "values": canon_tensor(out)}
                    if do_bwd:
                        _weighted_loss(out).backward()
                        res["grad_x"] = canon_tensor(x.grad)
                    return res
                values = make_tensor(payload["values"]).clone().requires_grad_(do_bwd)
                accumulate = bool(payload.get("accumulate", False))
                out = torch.index_put(x, tuple(idx_list), values, accumulate=accumulate)
                res = {"shape": list(out.shape), "values": canon_tensor(out)}
                if do_bwd:
                    _weighted_loss(out).backward()
                    res["grad_x"] = canon_tensor(x.grad)
                    res["grad_values"] = canon_tensor(values.grad)
                return res
            except (RuntimeError, IndexError) as exc:
                msg = str(exc).lower()
                if "out of bounds" in msg:
                    raise err_cls("OUT_OF_BOUNDS", str(exc)) from exc
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc

        raise err_cls("INVALID_ARGUMENT", f"Unknown hp_adv_indexing_ops fn '{fn}'")

    def _eval_autograd_higher_hooks_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn == "grad_create_graph":
            expr = str(payload["expr"])
            x = make_tensor(payload["x"]).clone().requires_grad_(True)
            if expr == "cubic":
                y = (x * x * x).sum()
            elif expr == "sin_sq":
                y = (torch.sin(x) * torch.sin(x)).sum()
            elif expr == "quadratic_mm":
                w = make_tensor(payload["w"]).clone()
                proj = torch.matmul(x, w)
                y = (proj * proj).sum()
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown grad_create_graph expr '{expr}'")
            (g1,) = torch.autograd.grad(y, (x,), create_graph=True)
            w_vals = [math.sin((i + 1) * 0.37 + 77.0 * 1.13) for i in range(g1.numel())]
            wg = torch.tensor(w_vals, dtype=g1.dtype).reshape(list(g1.shape))
            (g2,) = torch.autograd.grad((g1 * wg).sum(), (x,), create_graph=False)
            return {
                "y": canon_f32(y.item()),
                "grad1": canon_tensor(g1),
                "grad2": canon_tensor(g2),
            }

        if fn == "tensor_hook":
            x = make_tensor(payload["x"]).clone().requires_grad_(True)
            scale = float(payload.get("scale", 1.5))
            hook_scale = float(payload.get("hook_scale", 2.0))
            remove_second = bool(payload.get("remove_second", True))
            x.register_hook(lambda g: g * hook_scale)
            h2 = x.register_hook(lambda g: g + 10.0)
            if remove_second:
                h2.remove()
            loss = (x * x * scale).sum()
            loss.backward()
            return {"grad_x": canon_tensor(x.grad)}

        if fn == "custom_function":
            x = make_tensor(payload["x"]).clone().requires_grad_(True)
            scale = float(payload.get("scale", 1.5))
            bias = float(payload.get("bias", 0.25))
            out = _OracleCustomQuad.apply(x, scale, bias)
            _weighted_loss(out).backward()
            return {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "grad_x": canon_tensor(x.grad),
            }

        if fn == "module_hooks":
            x = make_tensor(payload["x"]).clone().requires_grad_(True)
            w = make_tensor(payload["weight"]).clone()
            b = make_tensor(payload["bias"]).clone()
            pre_scale = float(payload.get("pre_scale", 1.0))
            post_add = float(payload.get("post_add", 0.0))
            bwd_scale = float(payload.get("bwd_scale", 1.0))
            lin = nn.Linear(w.shape[1], w.shape[0], bias=True)
            with torch.no_grad():
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            lin.register_forward_pre_hook(lambda _m, inp: (inp[0] * pre_scale,))
            lin.register_forward_hook(lambda _m, _inp, out: out + post_add)
            lin.register_full_backward_hook(
                lambda _m, grad_in, _grad_out: tuple(
                    g * bwd_scale if g is not None else None for g in grad_in
                )
            )
            out = lin(x)
            _weighted_loss(out).backward()
            return {
                "shape": list(out.shape),
                "values": canon_tensor(out),
                "grad_x": canon_tensor(x.grad),
                "grad_w": canon_tensor(lin.weight.grad),
                "grad_b": canon_tensor(lin.bias.grad),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown hp_autograd_higher_hooks_ops fn '{fn}'")

    def _eval_fp8_dlpack_meta_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn == "fp8_roundtrip":
            dt = _parse_fp8_dtype(str(payload["dtype"]), err_cls)
            raw_vals = []
            for v in payload["values"]:
                if v == "nan":
                    raw_vals.append(float("nan"))
                elif v == "inf":
                    raw_vals.append(float("inf"))
                elif v == "-inf":
                    raw_vals.append(float("-inf"))
                else:
                    raw_vals.append(float(v))
            t = torch.tensor(raw_vals, dtype=torch.float32)
            t_fp8 = t.to(dt)
            raw_bytes = [int(b) for b in t_fp8.view(torch.uint8).tolist()]
            back = t_fp8.to(torch.float32).tolist()
            decoded: list[Any] = []
            for v in back:
                if math.isnan(v):
                    decoded.append("nan")
                elif math.isinf(v):
                    decoded.append("inf" if v > 0 else "-inf")
                else:
                    decoded.append(canon_f32(v))
            return {"bytes": raw_bytes, "decoded": decoded}

        if fn == "scaled_mm":
            a_f32 = make_tensor(payload["a"])
            b_f32 = make_tensor(payload["b"])
            if a_f32.ndim != 2 or b_f32.ndim != 2 or a_f32.shape[1] != b_f32.shape[0]:
                raise err_cls("SHAPE_MISMATCH", "scaled_mm expects 2D [M,K] and [K,N]")
            a_dt = _parse_fp8_dtype(str(payload.get("a_dtype", "f8e4m3fn")), err_cls)
            b_dt = _parse_fp8_dtype(str(payload.get("b_dtype", "f8e4m3fn")), err_cls)
            out_dt = _parse_dtype(str(payload.get("out_dtype", "f32")), err_cls)
            a_fp8 = a_f32.to(a_dt)
            b_fp8 = b_f32.to(b_dt).t().contiguous().t()
            scale_a = torch.tensor(float(payload.get("scale_a", 1.0)), dtype=torch.float32)
            scale_b = torch.tensor(float(payload.get("scale_b", 1.0)), dtype=torch.float32)
            bias = None
            if payload.get("bias") is not None:
                bias = make_tensor(payload["bias"]).to(out_dt)
                if bias.ndim != 1 or bias.shape[0] != b_f32.shape[1]:
                    raise err_cls("SHAPE_MISMATCH", "scaled_mm bias must be 1D [N]")
            out = torch._scaled_mm(
                a_fp8,
                b_fp8,
                scale_a=scale_a,
                scale_b=scale_b,
                bias=bias,
                out_dtype=out_dt,
                use_fast_accum=bool(payload.get("use_fast_accum", False)),
            )
            return {"shape": list(out.shape), "values": canon_tensor(out.float())}

        if fn == "float8_linear":
            do_bwd = bool(payload.get("backward", True))
            x = make_tensor(payload["x"]).clone().requires_grad_(do_bwd)
            w = make_tensor(payload["weight"]).clone().requires_grad_(do_bwd)
            if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
                raise err_cls("SHAPE_MISMATCH", "float8_linear expects x [B, K] and weight [N, K]")
            out = _OracleFloat8Matmul.apply(x, w)
            b = None
            if payload.get("bias") is not None:
                b = make_tensor(payload["bias"]).clone().requires_grad_(do_bwd)
                out = out + b
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if do_bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_w"] = canon_tensor(w.grad)
                if b is not None:
                    res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "finfo_iinfo":
            dt_name = str(payload["dtype"])
            dt = _parse_dtype(dt_name, err_cls)
            if dt.is_floating_point:
                fi = torch.finfo(dt)
                return {
                    "kind": "finfo",
                    "bits": int(fi.bits),
                    "eps": float(fi.eps),
                    "max": float(fi.max),
                    "min": float(fi.min),
                    "tiny": float(fi.tiny),
                    "smallest_normal": float(fi.smallest_normal),
                    "resolution": float(fi.resolution),
                }
            if dt == torch.bool:
                raise err_cls("DTYPE_MISMATCH", "finfo/iinfo not defined for bool")
            ii = torch.iinfo(dt)
            return {
                "kind": "iinfo",
                "bits": int(ii.bits),
                "min": int(ii.min),
                "max": int(ii.max),
            }

        if fn == "empty_like":
            x = make_tensor(payload["x"])
            dt_name = payload.get("dtype")
            dt = _parse_dtype(str(dt_name), err_cls) if dt_name is not None else x.dtype
            out = torch.empty_like(x, dtype=dt)
            return {
                "shape": list(out.shape),
                "strides": list(out.stride()),
                "dtype": str(dt_name if dt_name is not None else "f32"),
                "numel": int(out.numel()),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown hp_fp8_dlpack_meta_ops fn '{fn}'")

    def _eval_foreach_dist_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn == "foreach_scalar":
            op = str(payload["subop"])
            ts = [make_tensor(s).clone() for s in payload["tensors"]]
            scalar = float(payload["scalar"])
            inplace = bool(payload.get("inplace", False))
            if op == "add":
                if inplace:
                    torch._foreach_add_(ts, scalar)
                    out = ts
                else:
                    out = list(torch._foreach_add(ts, scalar))
            elif op == "mul":
                if inplace:
                    torch._foreach_mul_(ts, scalar)
                    out = ts
                else:
                    out = list(torch._foreach_mul(ts, scalar))
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown foreach_scalar op '{op}'")
            return {"outputs": [canon_tensor(t) for t in out]}

        if fn == "foreach_list":
            op = str(payload["subop"])
            a = [make_tensor(s).clone() for s in payload["a"]]
            b = [make_tensor(s).clone() for s in payload["b"]]
            if len(a) != len(b):
                raise err_cls("INVALID_ARGUMENT", "foreach_list requires equal list lengths")
            alpha = float(payload.get("alpha", 1.0))
            inplace = bool(payload.get("inplace", False))
            try:
                if op == "add":
                    if inplace:
                        torch._foreach_add_(a, b, alpha=alpha)
                        out = a
                    else:
                        out = list(torch._foreach_add(a, b, alpha=alpha))
                elif op == "sub":
                    if inplace:
                        torch._foreach_sub_(a, b, alpha=alpha)
                        out = a
                    else:
                        out = list(torch._foreach_sub(a, b, alpha=alpha))
                elif op == "mul":
                    if inplace:
                        torch._foreach_mul_(a, b)
                        out = a
                    else:
                        out = list(torch._foreach_mul(a, b))
                elif op == "div":
                    if inplace:
                        torch._foreach_div_(a, b)
                        out = a
                    else:
                        out = list(torch._foreach_div(a, b))
                else:
                    raise err_cls("INVALID_ARGUMENT", f"Unknown foreach_list op '{op}'")
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {"outputs": [canon_tensor(t) for t in out]}

        if fn == "foreach_lerp":
            start = [make_tensor(s).clone() for s in payload["start"]]
            end = [make_tensor(s).clone() for s in payload["end"]]
            if len(start) != len(end):
                raise err_cls("INVALID_ARGUMENT", "foreach_lerp requires equal list lengths")
            w = float(payload["weight"])
            out = list(torch._foreach_lerp(start, end, w))
            return {"outputs": [canon_tensor(t) for t in out]}

        if fn == "foreach_unary":
            op = str(payload["subop"])
            ts = [make_tensor(s).clone() for s in payload["tensors"]]
            if op == "neg":
                out = list(torch._foreach_neg(ts))
            elif op == "abs":
                out = list(torch._foreach_abs(ts))
            elif op == "sqrt":
                out = list(torch._foreach_sqrt(ts))
            elif op == "reciprocal":
                out = list(torch._foreach_reciprocal(ts))
            elif op == "clamp_min":
                b = float(payload["bound"])
                torch._foreach_clamp_min_(ts, b)
                out = ts
            elif op == "clamp_max":
                b = float(payload["bound"])
                torch._foreach_clamp_max_(ts, b)
                out = ts
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown foreach_unary op '{op}'")
            return {"outputs": [canon_tensor(t) for t in out]}

        if fn == "foreach_norm":
            ts = [make_tensor(s) for s in payload["tensors"]]
            ord_raw = payload.get("ord", 2.0)
            ord_val = float("inf") if ord_raw == "inf" else float(ord_raw)
            norms = torch._foreach_norm(ts, ord=ord_val)
            return {"norms": [canon_f32(n.item()) for n in norms]}

        if fn == "dist_collective":
            coll = str(payload["collective"])
            ranks = [make_tensor(s).clone() for s in payload["ranks"]]
            ws = len(ranks)
            if ws < 1:
                raise err_cls("INVALID_ARGUMENT", "dist_collective requires >= 1 rank")
            if coll == "all_reduce":
                rop = str(payload.get("reduce_op", "sum"))
                stacked = torch.stack(ranks, dim=0)
                if rop == "sum":
                    reduced = stacked.sum(dim=0)
                elif rop == "avg":
                    reduced = stacked.mean(dim=0)
                elif rop == "min":
                    reduced = stacked.min(dim=0).values
                elif rop == "max":
                    reduced = stacked.max(dim=0).values
                elif rop == "product":
                    reduced = stacked.prod(dim=0)
                else:
                    raise err_cls("INVALID_ARGUMENT", f"Unknown reduce_op '{rop}'")
                return {"rank_outputs": [canon_tensor(reduced) for _ in range(ws)]}
            if coll == "broadcast":
                src_rank = int(payload.get("src_rank", 0))
                if src_rank < 0 or src_rank >= ws:
                    raise err_cls("OUT_OF_BOUNDS", "broadcast src_rank out of bounds")
                src = ranks[src_rank]
                return {"rank_outputs": [canon_tensor(src) for _ in range(ws)]}
            if coll == "all_gather":
                gathered = torch.cat(ranks, dim=0)
                return {"rank_outputs": [canon_tensor(gathered) for _ in range(ws)]}
            if coll == "reduce_scatter":
                rop = str(payload.get("reduce_op", "sum"))
                stacked = torch.stack(ranks, dim=0)
                if rop == "sum":
                    reduced = stacked.sum(dim=0)
                elif rop == "avg":
                    reduced = stacked.mean(dim=0)
                else:
                    raise err_cls("INVALID_ARGUMENT", f"Unsupported reduce_scatter op '{rop}'")
                if reduced.shape[0] % ws != 0:
                    raise err_cls("SHAPE_MISMATCH", "reduce_scatter dim 0 must be divisible by world_size")
                chunks = torch.chunk(reduced, ws, dim=0)
                return {"rank_outputs": [canon_tensor(c) for c in chunks]}
            raise err_cls("INVALID_ARGUMENT", f"Unknown collective '{coll}'")

        if fn == "dist_ddp_step":
            w1 = make_tensor(payload["w1"]).clone().requires_grad_(True)
            b1 = make_tensor(payload["b1"]).clone().requires_grad_(True)
            w2 = make_tensor(payload["w2"]).clone().requires_grad_(True)
            inputs = [make_tensor(s) for s in payload["inputs"]]
            targets = [make_tensor(s, require_i32=True) for s in payload["targets"]]
            lr = float(payload.get("lr", 0.05))
            if len(inputs) != len(targets) or not inputs:
                raise err_cls("INVALID_ARGUMENT", "dist_ddp_step requires matching non-empty inputs/targets")
            ws = len(inputs)
            g_w1 = torch.zeros_like(w1)
            g_b1 = torch.zeros_like(b1)
            g_w2 = torch.zeros_like(w2)
            for x_r, t_r in zip(inputs, targets):
                w1_r = w1.detach().clone().requires_grad_(True)
                b1_r = b1.detach().clone().requires_grad_(True)
                w2_r = w2.detach().clone().requires_grad_(True)
                h = F.silu(F.linear(x_r, w1_r, b1_r))
                logits = F.linear(h, w2_r)
                loss = F.cross_entropy(logits, t_r)
                loss.backward()
                g_w1 += w1_r.grad / ws
                g_b1 += b1_r.grad / ws
                g_w2 += w2_r.grad / ws
            opt = torch.optim.AdamW([w1, b1, w2], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
            w1.grad = g_w1
            b1.grad = g_b1
            w2.grad = g_w2
            opt.step()
            return {
                "w1": canon_tensor(w1),
                "b1": canon_tensor(b1),
                "w2": canon_tensor(w2),
            }

        if fn == "dist_sharded_muon_adamw":
            ws = int(payload.get("world_size", 2))
            muon_params = [make_tensor(s).clone().requires_grad_(True) for s in payload["muon_params"]]
            adam_params = [make_tensor(s).clone().requires_grad_(True) for s in payload["adam_params"]]
            muon_grads_per_rank = [
                [make_tensor(s) for s in rank_gs] for rank_gs in payload["muon_grads_per_rank"]
            ]
            adam_grads_per_rank = [
                [make_tensor(s) for s in rank_gs] for rank_gs in payload["adam_grads_per_rank"]
            ]
            if len(muon_grads_per_rank) != ws or len(adam_grads_per_rank) != ws:
                raise err_cls("INVALID_ARGUMENT", "grad lists must match world_size")
            muon_lr = float(payload.get("muon_lr", 0.02))
            adam_lr = float(payload.get("adam_lr", 0.01))
            steps = int(payload.get("steps", 2))
            muon_opt = torch.optim.Muon(
                muon_params,
                lr=muon_lr,
                weight_decay=0.01,
                momentum=0.95,
                nesterov=True,
                ns_steps=5,
                eps=1e-7,
                adjust_lr_fn="original",
            )
            adam_opt = torch.optim.AdamW(
                adam_params, lr=adam_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
            )
            avg_muon = [
                sum(muon_grads_per_rank[r][i] for r in range(ws)) / ws
                for i in range(len(muon_params))
            ]
            avg_adam = [
                sum(adam_grads_per_rank[r][i] for r in range(ws)) / ws
                for i in range(len(adam_params))
            ]
            for _ in range(steps):
                for p, g in zip(muon_params, avg_muon):
                    p.grad = g.clone()
                for p, g in zip(adam_params, avg_adam):
                    p.grad = g.clone()
                muon_opt.step()
                adam_opt.step()
            return {
                "muon_params": [canon_tensor(p) for p in muon_params],
                "adam_params": [canon_tensor(p) for p in adam_params],
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown hp_foreach_dist_ops fn '{fn}'")

    return {
        "hp_scan_transform_einsum_ops": _eval_scan_transform_einsum_ops,
        "hp_math_set_ops": _eval_math_set_ops,
        "hp_adv_indexing_ops": _eval_adv_indexing_ops,
        "hp_autograd_higher_hooks_ops": _eval_autograd_higher_hooks_ops,
        "hp_fp8_dlpack_meta_ops": _eval_fp8_dlpack_meta_ops,
        "hp_foreach_dist_ops": _eval_foreach_dist_ops,
    }
