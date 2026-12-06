"""PyTorch 2.14.1 Golden Oracle handlers for Wave 11 Drop-In Completeness (Groups 23-26)."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F


def _weighted_loss(out: torch.Tensor) -> torch.Tensor:
    if out.ndim == 0:
        return out
    numel = out.numel()
    w_vals = [math.sin((i + 1) * 0.37 + 91.0 * 1.13) for i in range(numel)]
    weight = torch.tensor(w_vals, dtype=out.dtype).reshape(list(out.shape))
    return (out * weight).sum()


def _make_typed_tensor(
    spec: dict[str, Any],
    make_tensor: Callable[..., torch.Tensor],
    err_cls: type[Exception],
) -> torch.Tensor:
    dt = spec.get("dtype")
    if dt in ("complex64", "complex128"):
        shape = spec.get("shape")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise err_cls("INVALID_ARGUMENT", f"Invalid complex shape: {shape!r}")
        re, im = spec.get("real"), spec.get("imag")
        if not isinstance(re, list) or not isinstance(im, list) or len(re) != len(im):
            raise err_cls("INVALID_ARGUMENT", "Complex spec requires matching real and imag lists")
        r_dt = torch.float64 if dt == "complex128" else torch.float32
        return torch.complex(torch.tensor(re, dtype=r_dt).reshape(shape), torch.tensor(im, dtype=r_dt).reshape(shape))

    if "data" in spec and any(isinstance(v, str) for v in spec["data"]):
        vals = [
            float("nan") if v == "nan" else (float("inf") if v == "inf" else (float("-inf") if v == "-inf" else float(v)))
            for v in spec["data"]
        ]
        t = torch.tensor(vals, dtype=torch.float32).reshape(spec["shape"])
    else:
        t = make_tensor(spec)

    dtype_map = {
        "f32": torch.float32,
        "f64": torch.float64,
        "i32": torch.int32,
        "i64": torch.int64,
        "i8": torch.int8,
        "u8": torch.uint8,
        "bool": torch.bool,
    }
    if dt is not None:
        if dt not in dtype_map:
            raise err_cls("DTYPE_MISMATCH", f"Unsupported dtype '{dt}'")
        t = t.to(dtype_map[dt])
    return t


def _canon_nonfinite(t: torch.Tensor, canon_f32: Callable[[float], float]) -> list[Any]:
    out: list[Any] = []
    for v in t.detach().contiguous().reshape(-1).tolist():
        if isinstance(v, bool):
            out.append(v)
        elif math.isnan(float(v)):
            out.append("nan")
        elif math.isinf(float(v)):
            out.append("inf" if float(v) > 0 else "-inf")
        else:
            out.append(canon_f32(float(v)))
    return out


def _canon_complex(t: torch.Tensor, canon_f32: Callable[[float], float]) -> dict[str, list[float]]:
    flat = t.detach().contiguous().reshape(-1)
    return {
        "real": [canon_f32(float(v)) for v in flat.real.tolist()],
        "imag": [canon_f32(float(v)) for v in flat.imag.tolist()],
    }


def build_dropin_handlers(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    def _t(spec: dict[str, Any]) -> torch.Tensor:
        return _make_typed_tensor(spec, make_tensor, err_cls)

    def _dropin_ergonomics_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn == "eye":
            n = int(payload["n"])
            m = int(payload["m"]) if payload.get("m") is not None else n
            if n < 0 or m < 0:
                raise err_cls("INVALID_ARGUMENT", "eye dimensions must be non-negative")
            out = torch.eye(n, m, dtype=torch.float32)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "logspace":
            steps = int(payload["steps"])
            if steps < 0:
                raise err_cls("INVALID_ARGUMENT", "logspace steps must be non-negative")
            out = torch.logspace(
                float(payload["start"]),
                float(payload["end"]),
                steps,
                base=float(payload.get("base", 10.0)),
                dtype=torch.float32,
            )
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn in ("tril_indices", "triu_indices"):
            row, col, off = int(payload["row"]), int(payload["col"]), int(payload.get("offset", 0))
            if row < 0 or col < 0:
                raise err_cls("INVALID_ARGUMENT", "row and col must be non-negative")
            out = torch.tril_indices(row, col, offset=off) if fn == "tril_indices" else torch.triu_indices(row, col, offset=off)
            return {"shape": list(out.shape), "values": [int(v) for v in out.reshape(-1).tolist()]}
        if fn == "diag_embed":
            x = _t(payload["x"])
            out = torch.diag_embed(x, offset=int(payload.get("offset", 0)), dim1=int(payload.get("dim1", -2)), dim2=int(payload.get("dim2", -1)))
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "diagflat":
            x = _t(payload["x"])
            out = torch.diagflat(x, offset=int(payload.get("offset", 0)))
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "unravel_index":
            idx = _t(payload["indices"]).to(torch.int64)
            shape = tuple(int(d) for d in payload["target_shape"])
            if any(d <= 0 for d in shape):
                raise err_cls("INVALID_ARGUMENT", "target_shape dimensions must be > 0")
            coords = torch.unravel_index(idx, shape)
            return {"coords": [[int(v) for v in c.reshape(-1).tolist()] for c in coords], "shape": list(coords[0].shape)}
        if fn in ("allclose", "isclose"):
            a, b = _t(payload["a"]), _t(payload["b"])
            rtol = float(payload.get("rtol", 1e-5))
            atol = float(payload.get("atol", 1e-8))
            eq_nan = bool(payload.get("equal_nan", False))
            if fn == "allclose":
                return {"result": bool(torch.allclose(a, b, rtol=rtol, atol=atol, equal_nan=eq_nan))}
            out = torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=eq_nan)
            return {"shape": list(out.shape), "values": [bool(v) for v in out.reshape(-1).tolist()]}
        if fn == "equal":
            a, b = _t(payload["a"]), _t(payload["b"])
            return {"result": bool(torch.equal(a, b))}
        if fn in ("isfinite", "isposinf", "isneginf", "signbit"):
            x = _t(payload["x"])
            out = getattr(torch, fn)(x)
            return {"shape": list(out.shape), "values": [bool(v) for v in out.reshape(-1).tolist()]}
        if fn == "sgn":
            x = _t(payload["x"])
            out = torch.sgn(x)
            if out.is_complex():
                return {"shape": list(out.shape), **_canon_complex(out, canon_f32)}
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "logical_xor":
            a, b = _t(payload["a"]), _t(payload["b"])
            out = torch.logical_xor(a, b)
            return {"shape": list(out.shape), "values": [bool(v) for v in out.reshape(-1).tolist()]}
        if fn == "checkpoint_roundtrip":
            a, b = _t(payload["a"]), _t(payload["b"])
            meta = str(payload.get("meta", "wave11"))
            return {"meta": meta, "a": canon_tensor(a), "b": canon_tensor(b), "sum": canon_f32(float(a.sum().item() + b.sum().item()))}
        raise err_cls("INVALID_ARGUMENT", f"Unknown dropin_ergonomics_ops fn: {fn}")

    def _dropin_stats_math_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        need_grad = bool(payload.get("grad", False))
        if fn in ("median", "nanmedian"):
            x = _t(payload["x"]).requires_grad_(need_grad)
            if payload.get("dim") is None:
                out = torch.median(x) if fn == "median" else torch.nanmedian(x)
                res: dict[str, Any] = {"shape": list(out.shape), "values": _canon_nonfinite(out, canon_f32)}
                if need_grad:
                    out.backward()
                    res["grad_x"] = canon_tensor(x.grad)
                return res
            dim = validate_dim(int(payload["dim"]), x.ndim)
            keepdim = bool(payload.get("keepdim", False))
            vals, idx = torch.median(x, dim=dim, keepdim=keepdim) if fn == "median" else torch.nanmedian(x, dim=dim, keepdim=keepdim)
            res = {"shape": list(vals.shape), "values": _canon_nonfinite(vals, canon_f32), "indices": [int(v) for v in idx.reshape(-1).tolist()]}
            if need_grad:
                _weighted_loss(vals).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res
        if fn in ("quantile", "nanquantile"):
            x = _t(payload["x"]).requires_grad_(need_grad)
            q_raw = payload["q"]
            q_val = torch.tensor(q_raw, dtype=x.dtype) if isinstance(q_raw, list) else float(q_raw)
            if isinstance(q_raw, list):
                if any(float(v) < 0.0 or float(v) > 1.0 for v in q_raw):
                    raise err_cls("INVALID_ARGUMENT", "q must be in [0, 1]")
            elif float(q_raw) < 0.0 or float(q_raw) > 1.0:
                raise err_cls("INVALID_ARGUMENT", "q must be in [0, 1]")
            dim = validate_dim(int(payload["dim"]), x.ndim) if payload.get("dim") is not None else None
            keepdim = bool(payload.get("keepdim", False))
            interp = str(payload.get("interpolation", "linear"))
            op = torch.quantile if fn == "quantile" else torch.nanquantile
            out = op(x, q_val, dim=dim, keepdim=keepdim, interpolation=interp)
            res = {"shape": list(out.shape), "values": _canon_nonfinite(out, canon_f32)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res
        if fn == "mode":
            x = _t(payload["x"]).requires_grad_(need_grad)
            dim = validate_dim(int(payload.get("dim", -1)), x.ndim)
            keepdim = bool(payload.get("keepdim", False))
            vals, idx = torch.mode(x, dim=dim, keepdim=keepdim)
            res = {"shape": list(vals.shape), "values": canon_tensor(vals), "indices": [int(v) for v in idx.reshape(-1).tolist()]}
            if need_grad:
                _weighted_loss(vals).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res
        if fn == "kthvalue":
            x = _t(payload["x"]).requires_grad_(need_grad)
            dim = validate_dim(int(payload.get("dim", -1)), x.ndim)
            k = int(payload["k"])
            if k < 1 or k > x.shape[dim]:
                raise err_cls("INVALID_ARGUMENT", f"k={k} out of range for dim size {x.shape[dim]}")
            keepdim = bool(payload.get("keepdim", False))
            vals, idx = torch.kthvalue(x, k, dim=dim, keepdim=keepdim)
            res = {"shape": list(vals.shape), "values": canon_tensor(vals), "indices": [int(v) for v in idx.reshape(-1).tolist()]}
            if need_grad:
                _weighted_loss(vals).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res
        if fn in ("nansum", "nanmean"):
            x = _t(payload["x"]).requires_grad_(need_grad)
            dims = [validate_dim(int(d), x.ndim) for d in payload["dims"]] if payload.get("dims") is not None else None
            keepdim = bool(payload.get("keepdim", False))
            op = torch.nansum if fn == "nansum" else torch.nanmean
            out = op(x, dim=dims, keepdim=keepdim) if dims is not None else op(x)
            res = {"shape": list(out.shape), "values": _canon_nonfinite(out, canon_f32)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res
        if fn in ("cov", "corrcoef"):
            x = _t(payload["x"]).requires_grad_(need_grad)
            if fn == "cov":
                out = torch.cov(x, correction=int(payload.get("correction", 1)))
            else:
                out = torch.corrcoef(x)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res
        if fn in ("std_mean", "var_mean"):
            x = _t(payload["x"]).requires_grad_(need_grad)
            dims = [validate_dim(int(d), x.ndim) for d in payload["dims"]] if payload.get("dims") is not None else None
            corr = int(payload.get("correction", 1))
            keepdim = bool(payload.get("keepdim", False))
            op = torch.std_mean if fn == "std_mean" else torch.var_mean
            s, m = op(x, dim=dims, correction=corr, keepdim=keepdim)
            res = {"shape": list(s.shape), "stat": canon_tensor(s), "mean": canon_tensor(m)}
            if need_grad:
                (_weighted_loss(s) + _weighted_loss(m)).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res
        unary_math = {
            "log2": torch.log2,
            "log10": torch.log10,
            "deg2rad": torch.deg2rad,
            "rad2deg": torch.rad2deg,
            "frac": torch.frac,
        }
        if fn in unary_math:
            x = _t(payload["x"]).requires_grad_(need_grad)
            out = unary_math[fn](x)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res
        binary_math = {
            "logaddexp": torch.logaddexp,
            "logaddexp2": torch.logaddexp2,
            "fmax": torch.fmax,
            "fmin": torch.fmin,
            "float_power": torch.float_power,
        }
        if fn in binary_math:
            a = _t(payload["a"]).requires_grad_(need_grad)
            b = _t(payload["b"]).requires_grad_(need_grad)
            out = binary_math[fn](a, b)
            res = {"shape": list(out.shape), "values": _canon_nonfinite(out, canon_f32)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_a"] = canon_tensor(a.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res
        if fn in ("hsplit", "vsplit", "dsplit"):
            x = _t(payload["x"])
            sec = payload["sections"]
            parts = getattr(torch, fn)(x, sec)
            return {"shapes": [list(p.shape) for p in parts], "parts": [canon_tensor(p) for p in parts]}
        if fn in ("atleast_1d", "atleast_2d", "atleast_3d", "ravel"):
            x = _t(payload["x"])
            out = getattr(torch, fn)(x)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "as_strided":
            x = _t(payload["x"]).requires_grad_(need_grad)
            size = tuple(int(s) for s in payload["size"])
            stride = tuple(int(s) for s in payload["stride"])
            off = int(payload.get("storage_offset", 0))
            if any(s < 0 for s in size) or any(s < 0 for s in stride) or off < 0:
                raise err_cls("INVALID_ARGUMENT", "as_strided size/stride/offset must be non-negative")
            max_idx = off + sum((sz - 1) * st for sz, st in zip(size, stride) if sz > 0)
            if (all(sz > 0 for sz in size) and max_idx >= x.numel()) or (not all(sz > 0 for sz in size) and off > x.numel()):
                raise err_cls("INVALID_ARGUMENT", "as_strided exceeds underlying storage size")
            out = torch.as_strided(x, size, stride, off)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res
        raise err_cls("INVALID_ARGUMENT", f"Unknown dropin_stats_math_ops fn: {fn}")

    def _dropin_scatter_blas_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        need_grad = bool(payload.get("grad", False))
        if fn == "scatter_reduce":
            x = _t(payload["input"]).requires_grad_(need_grad)
            idx = _t(payload["index"]).to(torch.int64)
            src = _t(payload["src"]).requires_grad_(need_grad)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            reduce = str(payload["reduce"])
            if reduce not in ("sum", "prod", "mean", "amax", "amin"):
                raise err_cls("INVALID_ARGUMENT", f"Unsupported scatter_reduce mode: {reduce}")
            inc = bool(payload.get("include_self", True))
            out = x.scatter_reduce(dim, idx, src, reduce=reduce, include_self=inc)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(x.grad)
                res["grad_src"] = canon_tensor(src.grad)
            return res
        if fn == "index_reduce":
            x = _t(payload["input"]).requires_grad_(need_grad)
            idx = _t(payload["index"]).to(torch.int64)
            src = _t(payload["source"]).requires_grad_(need_grad)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            reduce = str(payload["reduce"])
            inc = bool(payload.get("include_self", True))
            out = x.index_reduce(dim, idx, src, reduce=reduce, include_self=inc)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(x.grad)
                res["grad_source"] = canon_tensor(src.grad)
            return res
        if fn == "segment_reduce":
            data = _t(payload["data"]).requires_grad_(need_grad)
            reduce = str(payload["reduce"])
            lengths = _t(payload["lengths"]).to(torch.int64) if payload.get("lengths") is not None else None
            offsets = _t(payload["offsets"]).to(torch.int64) if payload.get("offsets") is not None else None
            axis = validate_dim(int(payload.get("axis", 0)), data.ndim)
            initial = payload.get("initial")
            out = torch.segment_reduce(data, reduce=reduce, lengths=lengths, offsets=offsets, axis=axis, initial=initial)
            res = {"shape": list(out.shape), "values": _canon_nonfinite(out, canon_f32)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_data"] = canon_tensor(data.grad)
            return res
        if fn == "take":
            x = _t(payload["input"]).requires_grad_(need_grad)
            idx = _t(payload["index"]).to(torch.int64)
            out = torch.take(x, idx)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(x.grad)
            return res
        if fn == "put":
            x = _t(payload["input"]).requires_grad_(need_grad)
            idx = _t(payload["index"]).to(torch.int64)
            src = _t(payload["source"]).requires_grad_(need_grad)
            acc = bool(payload.get("accumulate", False))
            out = x.put(idx, src, accumulate=acc)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(x.grad)
                res["grad_source"] = canon_tensor(src.grad)
            return res
        if fn == "masked_scatter":
            x = _t(payload["input"]).requires_grad_(need_grad)
            mask = _t(payload["mask"]).to(torch.bool)
            src = _t(payload["source"]).requires_grad_(need_grad)
            out = x.masked_scatter(mask, src)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(x.grad)
                res["grad_source"] = canon_tensor(src.grad)
            return res
        if fn == "unique_consecutive":
            x = _t(payload["input"])
            dim = validate_dim(int(payload["dim"]), x.ndim) if payload.get("dim") is not None else None
            vals, inv, cnts = torch.unique_consecutive(x, return_inverse=True, return_counts=True, dim=dim)
            return {
                "shape": list(vals.shape),
                "values": canon_tensor(vals),
                "inverse": [int(v) for v in inv.reshape(-1).tolist()],
                "counts": [int(v) for v in cnts.reshape(-1).tolist()],
            }
        if fn == "select_scatter":
            x = _t(payload["input"]).requires_grad_(need_grad)
            src = _t(payload["src"]).requires_grad_(need_grad)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            idx = int(payload["index"])
            out = torch.select_scatter(x, src, dim, idx)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(x.grad)
                res["grad_src"] = canon_tensor(src.grad)
            return res
        if fn == "slice_scatter":
            x = _t(payload["input"]).requires_grad_(need_grad)
            src = _t(payload["src"]).requires_grad_(need_grad)
            dim = validate_dim(int(payload.get("dim", 0)), x.ndim)
            out = torch.slice_scatter(x, src, dim=dim, start=payload.get("start"), end=payload.get("end"), step=int(payload.get("step", 1)))
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(x.grad)
                res["grad_src"] = canon_tensor(src.grad)
            return res
        if fn == "diagonal_scatter":
            x = _t(payload["input"]).requires_grad_(need_grad)
            src = _t(payload["src"]).requires_grad_(need_grad)
            out = torch.diagonal_scatter(x, src, offset=int(payload.get("offset", 0)), dim1=int(payload.get("dim1", 0)), dim2=int(payload.get("dim2", 1)))
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(x.grad)
                res["grad_src"] = canon_tensor(src.grad)
            return res
        if fn in ("bmm", "mm", "mv", "dot", "vdot", "inner"):
            a = _t(payload["a"])
            b = _t(payload["b"])
            if fn == "bmm" and (a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]):
                raise err_cls("SHAPE_MISMATCH", "bmm requires 3D [B,M,K] and [B,K,N]")
            if fn == "mm" and (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]):
                raise err_cls("SHAPE_MISMATCH", "mm requires 2D [M,K] and [K,N]")
            if fn == "mv" and (a.ndim != 2 or b.ndim != 1 or a.shape[1] != b.shape[0]):
                raise err_cls("SHAPE_MISMATCH", "mv requires 2D [M,K] and 1D [K]")
            if fn in ("dot", "vdot") and (a.ndim != 1 or b.ndim != 1 or a.shape[0] != b.shape[0]):
                raise err_cls("SHAPE_MISMATCH", f"{fn} requires equal-length 1D tensors")
            if need_grad and not a.is_complex():
                a = a.requires_grad_(True)
                b = b.requires_grad_(True)
            out = getattr(torch, fn)(a, b)
            if out.is_complex():
                return {"shape": list(out.shape), **_canon_complex(out, canon_f32)}
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_a"] = canon_tensor(a.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res
        if fn == "baddbmm":
            inp = _t(payload["input"]).requires_grad_(need_grad)
            b1 = _t(payload["batch1"]).requires_grad_(need_grad)
            b2 = _t(payload["batch2"]).requires_grad_(need_grad)
            out = torch.baddbmm(inp, b1, b2, beta=float(payload.get("beta", 1.0)), alpha=float(payload.get("alpha", 1.0)))
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(inp.grad)
                res["grad_b1"] = canon_tensor(b1.grad)
                res["grad_b2"] = canon_tensor(b2.grad)
            return res
        if fn == "addr":
            inp = _t(payload["input"]).requires_grad_(need_grad)
            v1 = _t(payload["vec1"]).requires_grad_(need_grad)
            v2 = _t(payload["vec2"]).requires_grad_(need_grad)
            out = torch.addr(inp, v1, v2, beta=float(payload.get("beta", 1.0)), alpha=float(payload.get("alpha", 1.0)))
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(inp.grad)
                res["grad_v1"] = canon_tensor(v1.grad)
                res["grad_v2"] = canon_tensor(v2.grad)
            return res
        if fn == "pdist":
            x = _t(payload["input"]).requires_grad_(need_grad)
            p = float(payload.get("p", 2.0))
            if p < 0.0:
                raise err_cls("INVALID_ARGUMENT", "pdist p must be >= 0")
            out = F.pdist(x, p=p)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(x.grad)
            return res
        raise err_cls("INVALID_ARGUMENT", f"Unknown dropin_scatter_blas_ops fn: {fn}")

    def _dropin_linalg_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        need_grad = bool(payload.get("grad", False))
        if fn == "matrix_exp":
            a = _t(payload["a"]).requires_grad_(need_grad)
            out = torch.linalg.matrix_exp(a)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_a"] = canon_tensor(a.grad)
            return res
        if fn == "matrix_power":
            a = _t(payload["a"]).requires_grad_(need_grad)
            n = int(payload["n"])
            out = torch.linalg.matrix_power(a, n)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_a"] = canon_tensor(a.grad)
            return res
        if fn == "matrix_rank":
            a = _t(payload["a"])
            herm = bool(payload.get("hermitian", False))
            atol = payload.get("atol")
            rtol = payload.get("rtol")
            out = torch.linalg.matrix_rank(a, atol=atol, rtol=rtol, hermitian=herm)
            return {"shape": list(out.shape), "values": [int(v) for v in out.reshape(-1).tolist()]}
        if fn == "multi_dot":
            mats = [_t(m).requires_grad_(need_grad) for m in payload["tensors"]]
            out = torch.linalg.multi_dot(mats)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grads"] = [canon_tensor(m.grad) for m in mats]
            return res
        if fn == "vecdot":
            x, y = _t(payload["x"]), _t(payload["y"])
            dim = int(payload.get("dim", -1))
            if need_grad and not x.is_complex():
                x = x.requires_grad_(True)
                y = y.requires_grad_(True)
            out = torch.linalg.vecdot(x, y, dim=dim)
            if out.is_complex():
                return {"shape": list(out.shape), **_canon_complex(out, canon_f32)}
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_y"] = canon_tensor(y.grad)
            return res
        if fn == "linalg_norm":
            a = _t(payload["a"])
            ord_raw = payload.get("ord")
            ord_val = float("inf") if ord_raw == "inf" else (float("-inf") if ord_raw == "-inf" else ord_raw)
            dim = payload.get("dim")
            out = torch.linalg.norm(a, ord=ord_val, dim=dim, keepdim=bool(payload.get("keepdim", False)))
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "geqrf_householder":
            a = _t(payload["a"])
            h, tau = torch.geqrf(a)
            q = torch.linalg.householder_product(h, tau)
            # Sign-invariant verification: Q^T Q = I and R = Q^T A matches upper tri
            qtq = q.transpose(-2, -1) @ q
            rec = q @ torch.triu(h[: q.shape[-1], :])
            return {
                "q_shape": list(q.shape),
                "qtq_err": canon_f32(float((qtq - torch.eye(q.shape[-1])).abs().max().item())),
                "rec_err": canon_f32(float((rec - a).abs().max().item())),
            }
        if fn == "ldl_factor_solve":
            a, b = _t(payload["a"]), _t(payload["b"])
            ld, pivots = torch.linalg.ldl_factor(a, hermitian=bool(payload.get("hermitian", False)))
            x = torch.linalg.ldl_solve(ld, pivots, b, hermitian=bool(payload.get("hermitian", False)))
            return {
                "shape": list(x.shape),
                "values": canon_tensor(x),
                "res_err": canon_f32(float((a @ x - b).abs().max().item())),
            }
        if fn == "cholesky_ex_solve":
            a, b = _t(payload["a"]), _t(payload["b"])
            l, info = torch.linalg.cholesky_ex(a)
            if int(info.item()) != 0:
                return {"info": int(info.item())}
            x = torch.cholesky_solve(b, l)
            return {"info": 0, "shape": list(x.shape), "values": canon_tensor(x)}
        if fn == "solve_ex":
            a, b = _t(payload["a"]), _t(payload["b"])
            x, info = torch.linalg.solve_ex(a, b)
            return {"info": int(info.item()), "shape": list(x.shape), "values": canon_tensor(x) if int(info.item()) == 0 else []}
        if fn == "tensorsolve":
            a, b = _t(payload["a"]), _t(payload["b"])
            dims = payload.get("dims")
            x = torch.linalg.tensorsolve(a, b, dims=dims)
            return {"shape": list(x.shape), "values": canon_tensor(x)}
        if fn == "tensorinv":
            a = _t(payload["a"])
            ind = int(payload.get("ind", 2))
            x = torch.linalg.tensorinv(a, ind=ind)
            return {"shape": list(x.shape), "values": canon_tensor(x)}
        if fn == "svd_lowrank":
            a = _t(payload["a"])
            q = int(payload.get("q", 2))
            u, s, v = torch.svd_lowrank(a, q=q, niter=4)
            rec = u @ torch.diag(s) @ v.T
            return {"s": canon_tensor(s), "rec_err": canon_f32(float((rec - a).abs().max().item()))}
        raise err_cls("INVALID_ARGUMENT", f"Unknown dropin_linalg_ops fn: {fn}")

    def _dropin_tails_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        special_unary = {
            "modified_bessel_i0": torch.special.modified_bessel_i0,
            "modified_bessel_i1": torch.special.modified_bessel_i1,
            "modified_bessel_k0": torch.special.modified_bessel_k0,
            "modified_bessel_k1": torch.special.modified_bessel_k1,
            "scaled_modified_bessel_k0": torch.special.scaled_modified_bessel_k0,
            "scaled_modified_bessel_k1": torch.special.scaled_modified_bessel_k1,
            "spherical_bessel_j0": torch.special.spherical_bessel_j0,
            "airy_ai": torch.special.airy_ai,
        }
        if fn in special_unary:
            x = _t(payload["x"])
            out = special_unary[fn](x)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        cheb_map = {
            "chebyshev_v": torch.special.chebyshev_polynomial_v,
            "chebyshev_w": torch.special.chebyshev_polynomial_w,
            "shifted_chebyshev_t": torch.special.shifted_chebyshev_polynomial_t,
            "shifted_chebyshev_u": torch.special.shifted_chebyshev_polynomial_u,
            "shifted_chebyshev_v": torch.special.shifted_chebyshev_polynomial_v,
            "shifted_chebyshev_w": torch.special.shifted_chebyshev_polynomial_w,
        }
        if fn in cheb_map:
            x = _t(payload["x"])
            n = _t(payload["n"]).to(torch.int64)
            out = cheb_map[fn](x, n)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "nuttall":
            m = int(payload["m"])
            if m < 0:
                raise err_cls("INVALID_ARGUMENT", "window length must be non-negative")
            out = torch.signal.windows.nuttall(m, sym=bool(payload.get("sym", True)), dtype=torch.float32)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "general_cosine":
            m = int(payload["m"])
            a = [float(v) for v in payload["a"]]
            out = torch.signal.windows.general_cosine(m, a=a, sym=bool(payload.get("sym", True)), dtype=torch.float32)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "general_hamming":
            m = int(payload["m"])
            out = torch.signal.windows.general_hamming(m, alpha=float(payload.get("alpha", 0.54)), sym=bool(payload.get("sym", True)), dtype=torch.float32)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn in ("hfft2", "ihfft2", "hfftn", "ihfftn"):
            x = _t(payload["x"])
            norm = payload.get("norm", "backward")
            s = payload.get("s")
            out = getattr(torch.fft, fn)(x, s=s, norm=norm)
            if out.is_complex():
                return {"shape": list(out.shape), **_canon_complex(out, canon_f32)}
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "masked_median":
            x = _t(payload["x"])
            m = _t(payload["mask"]).to(torch.bool)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            # Match PyTorch masked.median semantics on each slice
            x_masked = torch.where(m, x, torch.tensor(float("nan"), dtype=x.dtype))
            vals, _ = torch.nanmedian(x_masked, dim=dim, keepdim=bool(payload.get("keepdim", False)))
            out_mask = m.any(dim=dim, keepdim=bool(payload.get("keepdim", False)))
            safe_vals = torch.where(out_mask, vals, torch.zeros_like(vals))
            return {"shape": list(vals.shape), "values": canon_tensor(safe_vals), "mask": [bool(v) for v in out_mask.reshape(-1).tolist()]}
        if fn == "masked_logaddexp":
            a, ma = _t(payload["a"]), _t(payload["mask_a"]).to(torch.bool)
            b, mb = _t(payload["b"]), _t(payload["mask_b"]).to(torch.bool)
            out_mask = ma & mb
            vals = torch.where(out_mask, torch.logaddexp(a, b), torch.zeros_like(a))
            return {"shape": list(vals.shape), "values": canon_tensor(vals), "mask": [bool(v) for v in out_mask.reshape(-1).tolist()]}
        raise err_cls("INVALID_ARGUMENT", f"Unknown dropin_tails_ops fn: {fn}")

    def _dropin_nn_optim_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        need_grad = bool(payload.get("grad", False))
        if fn == "relu6":
            x = _t(payload["x"]).requires_grad_(need_grad)
            out = F.relu6(x)
        elif fn == "hardshrink":
            x = _t(payload["x"]).requires_grad_(need_grad)
            out = F.hardshrink(x, lambd=float(payload.get("lambd", 0.5)))
        elif fn == "softshrink":
            x = _t(payload["x"]).requires_grad_(need_grad)
            out = F.softshrink(x, lambd=float(payload.get("lambd", 0.5)))
        elif fn == "tanhshrink":
            x = _t(payload["x"]).requires_grad_(need_grad)
            out = F.tanhshrink(x)
        elif fn == "threshold":
            x = _t(payload["x"]).requires_grad_(need_grad)
            out = F.threshold(x, float(payload["threshold"]), float(payload["value"]))
        elif fn == "softmin":
            x = _t(payload["x"]).requires_grad_(need_grad)
            out = F.softmin(x, dim=int(payload.get("dim", -1)))
        elif fn == "normalize_lp":
            x = _t(payload["x"]).requires_grad_(need_grad)
            out = F.normalize(x, p=float(payload.get("p", 2.0)), dim=int(payload.get("dim", 1)), eps=float(payload.get("eps", 1e-12)))
        elif fn in ("lp_pool1d", "lp_pool2d", "lp_pool3d"):
            x = _t(payload["x"]).requires_grad_(need_grad)
            out = getattr(F, fn)(x, float(payload.get("norm_type", 2.0)), payload["kernel_size"], stride=payload.get("stride"))
        elif fn == "pad3d_modes":
            x = _t(payload["x"]).requires_grad_(need_grad)
            pad = tuple(int(p) for p in payload["pad"])
            mode = str(payload.get("mode", "constant"))
            out = F.pad(x, pad, mode=mode, value=float(payload.get("value", 0.0))) if mode == "constant" else F.pad(x, pad, mode=mode)
        elif fn == "max_unpool1d":
            x = _t(payload["x"]).requires_grad_(need_grad)
            k = int(payload["kernel_size"])
            pooled, idx = F.max_pool1d(x, k, return_indices=True)
            out = F.max_unpool1d(pooled, idx, k, output_size=x.shape)
        elif fn == "soft_margin_loss":
            x = _t(payload["x"]).requires_grad_(need_grad)
            y = _t(payload["y"])
            out = F.soft_margin_loss(x, y, reduction=str(payload.get("reduction", "mean")))
        elif fn == "multi_margin_loss":
            x = _t(payload["x"]).requires_grad_(need_grad)
            y = _t(payload["y"]).to(torch.int64)
            out = F.multi_margin_loss(x, y, p=int(payload.get("p", 1)), margin=float(payload.get("margin", 1.0)), reduction=str(payload.get("reduction", "mean")))
        elif fn == "multilabel_soft_margin_loss":
            x = _t(payload["x"]).requires_grad_(need_grad)
            y = _t(payload["y"])
            out = F.multilabel_soft_margin_loss(x, y, reduction=str(payload.get("reduction", "mean")))
        elif fn == "multilabel_margin_loss":
            x = _t(payload["x"]).requires_grad_(need_grad)
            y = _t(payload["y"]).to(torch.int64)
            out = F.multilabel_margin_loss(x, y, reduction=str(payload.get("reduction", "mean")))
        elif fn in ("adamax_step", "asgd_step", "rprop_step"):
            p0 = _t(payload["param"]).clone().requires_grad_(True)
            g0 = _t(payload["grad"])
            steps = int(payload.get("steps", 3))
            lr = float(payload.get("lr", 0.05))
            if fn == "adamax_step":
                opt = torch.optim.Adamax([p0], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=float(payload.get("weight_decay", 0.0)))
            elif fn == "asgd_step":
                opt = torch.optim.ASGD([p0], lr=lr, lambd=1e-4, alpha=0.75, t0=1.0, weight_decay=float(payload.get("weight_decay", 0.0)))
            else:
                opt = torch.optim.Rprop([p0], lr=lr, etas=(0.5, 1.2), step_sizes=(1e-6, 50.0))
            for _ in range(steps):
                opt.zero_grad()
                p0.grad = g0.clone()
                opt.step()
            return {"shape": list(p0.shape), "values": canon_tensor(p0)}
        elif fn in ("constant_lr", "multiplicative_lr", "cosine_warm_restarts", "cyclic_lr", "sequential_lr", "chained_scheduler"):
            p = nn.Parameter(torch.ones(2))
            opt = torch.optim.SGD([p], lr=float(payload.get("lr", 0.1)))
            n_steps = int(payload.get("steps", 6))
            if fn == "constant_lr":
                sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=float(payload.get("factor", 0.5)), total_iters=int(payload.get("total_iters", 3)))
            elif fn == "multiplicative_lr":
                fac = float(payload.get("factor", 0.8))
                sched = torch.optim.lr_scheduler.MultiplicativeLR(opt, lr_lambda=lambda _e: fac)
            elif fn == "cosine_warm_restarts":
                sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=int(payload.get("t_0", 3)), T_mult=int(payload.get("t_mult", 1)), eta_min=float(payload.get("eta_min", 0.001)))
            elif fn == "cyclic_lr":
                sched = torch.optim.lr_scheduler.CyclicLR(opt, base_lr=0.01, max_lr=0.1, step_size_up=2, mode="triangular", cycle_momentum=False)
            elif fn == "sequential_lr":
                s1 = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.2, end_factor=1.0, total_iters=3)
                s2 = torch.optim.lr_scheduler.ConstantLR(opt, factor=0.5, total_iters=3)
                sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[s1, s2], milestones=[3])
            else:
                s1 = torch.optim.lr_scheduler.ConstantLR(opt, factor=0.5, total_iters=3)
                s2 = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)
                sched = torch.optim.lr_scheduler.ChainedScheduler([s1, s2], optimizer=opt)
            lrs = [canon_f32(opt.param_groups[0]["lr"])]
            for _ in range(n_steps):
                opt.step()
                sched.step()
                lrs.append(canon_f32(opt.param_groups[0]["lr"]))
            return {"lrs": lrs}
        else:
            raise err_cls("INVALID_ARGUMENT", f"Unknown dropin_nn_optim_ops fn: {fn}")

        res = {"shape": list(out.shape), "values": canon_tensor(out)}
        if need_grad:
            _weighted_loss(out).backward()
            res["grad_x"] = canon_tensor(x.grad)
        return res

    def _dropin_dist_sparse_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        need_grad = bool(payload.get("grad", False))
        if fn == "transformed_dist":
            loc = _t(payload["loc"]).requires_grad_(need_grad)
            scale = _t(payload["scale"]).requires_grad_(need_grad)
            val = _t(payload["value"])
            td = D.TransformedDistribution(D.Normal(loc, scale), [D.AffineTransform(loc=1.0, scale=2.0), D.ExpTransform()])
            lp = td.log_prob(val)
            res: dict[str, Any] = {"shape": list(lp.shape), "values": canon_tensor(lp)}
            if need_grad:
                _weighted_loss(lp).backward()
                res["grad_loc"] = canon_tensor(loc.grad)
                res["grad_scale"] = canon_tensor(scale.grad)
            return res
        if fn == "dist_log_prob":
            kind = str(payload["kind"])
            val = _t(payload["value"])
            if kind == "student_t":
                d = D.StudentT(df=_t(payload["df"]), loc=_t(payload["loc"]), scale=_t(payload["scale"]))
            elif kind == "log_normal":
                d = D.LogNormal(loc=_t(payload["loc"]), scale=_t(payload["scale"]))
            elif kind == "cauchy":
                d = D.Cauchy(loc=_t(payload["loc"]), scale=_t(payload["scale"]))
            elif kind == "half_normal":
                d = D.HalfNormal(scale=_t(payload["scale"]))
            elif kind == "half_cauchy":
                d = D.HalfCauchy(scale=_t(payload["scale"]))
            elif kind == "pareto":
                d = D.Pareto(scale=_t(payload["scale"]), alpha=_t(payload["alpha"]))
            elif kind == "weibull":
                d = D.Weibull(scale=_t(payload["scale"]), concentration=_t(payload["concentration"]))
            elif kind == "chi2":
                d = D.Chi2(df=_t(payload["df"]))
            elif kind == "poisson":
                d = D.Poisson(rate=_t(payload["rate"]))
            elif kind == "geometric":
                d = D.Geometric(probs=_t(payload["probs"]))
            elif kind == "binomial":
                d = D.Binomial(total_count=int(payload["total_count"]), probs=_t(payload["probs"]))
            elif kind == "negative_binomial":
                d = D.NegativeBinomial(total_count=_t(payload["total_count"]), probs=_t(payload["probs"]))
            elif kind == "von_mises":
                d = D.VonMises(loc=_t(payload["loc"]), concentration=_t(payload["concentration"]))
            elif kind == "independent_normal":
                d = D.Independent(D.Normal(_t(payload["loc"]), _t(payload["scale"])), 1)
            elif kind == "mixture_normal":
                mix = D.Categorical(probs=_t(payload["mix_probs"]))
                comp = D.Normal(_t(payload["loc"]), _t(payload["scale"]))
                d = D.MixtureSameFamily(mix, comp)
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown distribution kind: {kind}")
            lp = d.log_prob(val)
            return {"shape": list(lp.shape), "values": canon_tensor(lp)}
        if fn == "csc_to_dense":
            ccol = _t(payload["ccol_indices"]).to(torch.int64)
            row = _t(payload["row_indices"]).to(torch.int64)
            vals = _t(payload["values"])
            size = tuple(int(s) for s in payload["size"])
            csc = torch.sparse_csc_tensor(ccol, row, vals, size=size)
            dense = csc.to_dense()
            return {"shape": list(dense.shape), "values": canon_tensor(dense)}
        if fn == "spdiags":
            diags = _t(payload["diagonals"])
            offs = _t(payload["offsets"]).to(torch.int64)
            shape = tuple(int(s) for s in payload["target_shape"])
            sp = torch.sparse.spdiags(diags, offs, shape)
            dense = sp.to_dense()
            return {"shape": list(dense.shape), "values": canon_tensor(dense)}
        if fn == "spsolve":
            a_dense = _t(payload["a"]).requires_grad_(need_grad)
            b = _t(payload["b"]).requires_grad_(need_grad)
            x = torch.linalg.solve(a_dense, b)
            res = {"shape": list(x.shape), "values": canon_tensor(x)}
            if need_grad:
                _weighted_loss(x).backward()
                res["grad_b"] = canon_tensor(b.grad)
            return res
        if fn == "sparse_softmax":
            idx = _t(payload["indices"]).to(torch.int64)
            vals = _t(payload["values"])
            size = tuple(int(s) for s in payload["size"])
            dim = int(payload.get("dim", 1))
            coo = torch.sparse_coo_tensor(idx, vals, size=size).coalesce()
            out = torch.sparse.softmax(coo, dim=dim).to_dense()
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        raise err_cls("INVALID_ARGUMENT", f"Unknown dropin_dist_sparse_ops fn: {fn}")

    return {
        "dropin_ergonomics_ops": _dropin_ergonomics_ops,
        "dropin_stats_math_ops": _dropin_stats_math_ops,
        "dropin_scatter_blas_ops": _dropin_scatter_blas_ops,
        "dropin_linalg_ops": _dropin_linalg_ops,
        "dropin_tails_ops": _dropin_tails_ops,
        "dropin_nn_optim_ops": _dropin_nn_optim_ops,
        "dropin_dist_sparse_ops": _dropin_dist_sparse_ops,
    }
