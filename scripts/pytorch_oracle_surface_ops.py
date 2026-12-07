"""PyTorch 2.14.1 Golden Oracle handlers for Wave 12 Surface, GPU & Compile (Groups 27-30)."""

from __future__ import annotations

import math
import threading
import warnings
from typing import Any, Callable

_ANOMALY_LOCK = threading.Lock()

import torch
import torch.autograd.functional as AF
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import torch.nn.utils.fusion as fusion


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


def _make_typed_tensor(
    spec: dict[str, Any],
    make_tensor: Callable[..., torch.Tensor],
    err_cls: type[Exception],
) -> torch.Tensor:
    dt = spec.get("dtype")
    if dt in ("complex64", "complex128", "c64", "c128"):
        shape = spec.get("shape")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise err_cls("INVALID_ARGUMENT", f"Invalid complex shape: {shape!r}")
        re, im = spec.get("real"), spec.get("imag")
        if not isinstance(re, list) or not isinstance(im, list) or len(re) != len(im):
            raise err_cls("INVALID_ARGUMENT", "Complex spec requires matching real and imag lists")
        r_dt = torch.float64 if dt in ("complex128", "c128") else torch.float32
        return torch.complex(
            torch.tensor(re, dtype=r_dt).reshape(shape),
            torch.tensor(im, dtype=r_dt).reshape(shape),
        )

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
            raise err_cls("DTYPE_MISMATCH", f"Unsupported tensor dtype '{dt}'")
        t = t.to(dtype_map[dt])
    return t


def _canon_complex(t: torch.Tensor, canon_f32: Callable[[float], float]) -> dict[str, list[float]]:
    flat = t.detach().contiguous().reshape(-1)
    return {
        "real": [canon_f32(float(v)) for v in flat.real.tolist()],
        "imag": [canon_f32(float(v)) for v in flat.imag.tolist()],
    }


def _check_positive_shape(shape: Any, err_cls: type[Exception]) -> list[int]:
    if not isinstance(shape, list) or not all(isinstance(d, int) and d > 0 for d in shape):
        raise err_cls("INVALID_ARGUMENT", f"Expected positive integer shape, got {shape!r}")
    return shape


def _check_nonneg_shape(shape: Any, err_cls: type[Exception]) -> list[int]:
    if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise err_cls("INVALID_ARGUMENT", f"Expected non-negative integer shape, got {shape!r}")
    return shape


def build_surface_handlers(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    def _t(spec: dict[str, Any]) -> torch.Tensor:
        return _make_typed_tensor(spec, make_tensor, err_cls)

    def _want_bwd(payload: dict[str, Any]) -> bool:
        return bool(payload.get("backward", payload.get("grad", False)))

    # ------------------------------------------------------------------
    # 1. surf_types_init_ops
    # ------------------------------------------------------------------
    dtype_table: dict[str, torch.dtype] = {
        "f32": torch.float32,
        "f64": torch.float64,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
        "i64": torch.int64,
        "i32": torch.int32,
        "i8": torch.int8,
        "u8": torch.uint8,
        "bool": torch.bool,
        "c64": torch.complex64,
        "c128": torch.complex128,
        "f8e4m3": torch.float8_e4m3fn,
        "f8e5m2": torch.float8_e5m2,
    }

    def _surf_types_init_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn == "dtype_props":
            name = str(payload.get("dtype", ""))
            if name not in dtype_table:
                raise err_cls("INVALID_ARGUMENT", f"Unknown canonical dtype '{name}'")
            dt = dtype_table[name]
            return {
                "dtype": name,
                "is_floating_point": bool(dt.is_floating_point),
                "is_complex": bool(dt.is_complex),
                "is_signed": bool(dt.is_signed),
                "itemsize": int(dt.itemsize),
            }

        if fn == "init_fan":
            shape = _check_positive_shape(payload.get("shape"), err_cls)
            if len(shape) < 2:
                raise err_cls("INVALID_ARGUMENT", "init_fan requires shape with ndim >= 2")
            nonlin = str(payload.get("nonlinearity", "linear"))
            param = payload.get("param")
            t = torch.empty(shape, dtype=torch.float32)
            fan_in, fan_out = init._calculate_fan_in_and_fan_out(t)
            try:
                gain = init.calculate_gain(nonlin, param)
            except ValueError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            return {
                "fan_in": int(fan_in),
                "fan_out": int(fan_out),
                "gain": canon_f32(float(gain)),
            }

        if fn == "init_eye":
            shape = _check_nonneg_shape(payload.get("shape"), err_cls)
            if len(shape) != 2:
                raise err_cls("INVALID_ARGUMENT", "init_eye requires 2D shape [rows, cols]")
            t = torch.empty(shape, dtype=torch.float32)
            init.eye_(t)
            return {"shape": list(t.shape), "values": canon_tensor(t)}

        if fn == "init_dirac":
            shape = _check_positive_shape(payload.get("shape"), err_cls)
            groups = int(payload.get("groups", 1))
            if len(shape) not in (3, 4, 5):
                raise err_cls("INVALID_ARGUMENT", "init_dirac requires 3D, 4D, or 5D shape")
            if groups <= 0 or shape[0] % groups != 0:
                raise err_cls("INVALID_ARGUMENT", f"init_dirac out_channels={shape[0]} not divisible by groups={groups}")
            t = torch.empty(shape, dtype=torch.float32)
            init.dirac_(t, groups=groups)
            return {"shape": list(t.shape), "values": canon_tensor(t)}

        if fn == "init_constant":
            shape = _check_nonneg_shape(payload.get("shape"), err_cls)
            val = float(payload["val"])
            t = torch.empty(shape, dtype=torch.float32)
            init.constant_(t, val)
            return {"shape": list(t.shape), "values": canon_tensor(t)}

        if fn == "init_orthogonal_check":
            shape = _check_positive_shape(payload.get("shape"), err_cls)
            if len(shape) < 2:
                raise err_cls("INVALID_ARGUMENT", "init_orthogonal_check requires shape with ndim >= 2")
            gain = float(payload.get("gain", 1.0))
            gen = torch.Generator().manual_seed(int(payload.get("seed", 42)))
            t = torch.empty(shape, dtype=torch.float32)
            init.orthogonal_(t, gain=gain, generator=gen)
            rows = shape[0]
            cols = t.numel() // rows
            mat = t.reshape(rows, cols)
            gram = mat @ mat.T if rows <= cols else mat.T @ mat
            eye_k = torch.eye(min(rows, cols), dtype=torch.float32)
            orth_err = float((gram - (gain * gain) * eye_k).abs().max().item())
            frob = float(torch.linalg.norm(mat).item())
            return {
                "shape": list(t.shape),
                "gram_shape": list(gram.shape),
                "gram_values": canon_tensor(gram),
                "gain_sq": canon_f32(gain * gain),
                "frobenius_norm": canon_f32(frob),
                "orth_ok": bool(orth_err < 1e-4),
            }

        if fn == "init_trunc_normal_stats":
            shape = _check_positive_shape(payload.get("shape"), err_cls)
            mean = float(payload.get("mean", 0.0))
            std = float(payload.get("std", 1.0))
            a = float(payload.get("a", -2.0))
            b = float(payload.get("b", 2.0))
            if std <= 0.0 or a >= b:
                raise err_cls("INVALID_ARGUMENT", "trunc_normal requires std > 0 and a < b")
            gen = torch.Generator().manual_seed(int(payload.get("seed", 7)))
            t = torch.empty(shape, dtype=torch.float32)
            init.trunc_normal_(t, mean=mean, std=std, a=a, b=b, generator=gen)
            within = bool(float(t.min().item()) >= a - 1e-6 and float(t.max().item()) <= b + 1e-6)
            return {
                "shape": list(t.shape),
                "numel": int(t.numel()),
                "within_bounds": within,
                "all_finite": bool(torch.isfinite(t).all().item()),
            }

        if fn == "size_numel":
            shape = _check_nonneg_shape(payload.get("shape"), err_cls)
            sz = torch.Size(shape)
            res: dict[str, Any] = {
                "shape": list(sz),
                "ndim": len(sz),
                "numel": int(sz.numel()),
            }
            if payload.get("dim") is not None:
                d = validate_dim(int(payload["dim"]), len(sz))
                res["dim_size"] = int(sz[d])
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown surf_types_init_ops fn '{fn}'")

    # ------------------------------------------------------------------
    # 2. surf_math_reduce_ops
    # ------------------------------------------------------------------
    def _surf_math_reduce_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_bwd(payload)

        if fn in ("acosh", "asinh", "atanh"):
            x = _t(payload["x"]).requires_grad_(bwd)
            out = getattr(torch, fn)(x)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("acosh_c64", "asinh_c64", "atanh_c64"):
            x = _t(payload["x"]).requires_grad_(bwd)
            if not x.is_complex():
                raise err_cls("DTYPE_MISMATCH", f"{fn} requires complex tensor input")
            out = getattr(torch, fn[:-4])(x)
            res = {"shape": list(out.shape), **_canon_complex(out, canon_f32)}
            if bwd:
                _complex_weighted_loss(out).backward()
                cg = _canon_complex(x.grad, canon_f32)
                res["grad_x_real"] = cg["real"]
                res["grad_x_imag"] = cg["imag"]
            return res

        if fn == "logsumexp":
            x = _t(payload["x"]).requires_grad_(bwd)
            raw_dims = payload.get("dims")
            if raw_dims is None:
                if payload.get("dim") is None:
                    raise err_cls("INVALID_ARGUMENT", "logsumexp requires 'dims'")
                raw_dims = [int(payload["dim"])]
            if not isinstance(raw_dims, list) or len(raw_dims) == 0:
                raise err_cls("INVALID_ARGUMENT", "logsumexp requires non-empty dims list")
            dims = [validate_dim(int(d), x.ndim) for d in raw_dims]
            keepdim = bool(payload.get("keepdim", False))
            out = torch.logsumexp(x, dim=dims, keepdim=keepdim)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("amax", "amin"):
            x = _t(payload["x"]).requires_grad_(bwd)
            raw_dims = payload.get("dims")
            keepdim = bool(payload.get("keepdim", False))
            op = torch.amax if fn == "amax" else torch.amin
            if raw_dims is not None:
                if not isinstance(raw_dims, list) or len(raw_dims) == 0:
                    raise err_cls("INVALID_ARGUMENT", f"{fn} dims must be a non-empty list")
                dims = [validate_dim(int(d), x.ndim) for d in raw_dims]
                out = op(x, dim=dims, keepdim=keepdim)
            else:
                out = op(x, dim=tuple(range(x.ndim)), keepdim=keepdim) if keepdim else op(x)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "aminmax":
            x = _t(payload["x"]).requires_grad_(bwd)
            keepdim = bool(payload.get("keepdim", False))
            if payload.get("dim") is not None:
                d = validate_dim(int(payload["dim"]), x.ndim)
                out = torch.aminmax(x, dim=d, keepdim=keepdim)
            else:
                out = torch.aminmax(x)
            res = {
                "shape": list(out.min.shape),
                "min_values": canon_tensor(out.min),
                "max_values": canon_tensor(out.max),
            }
            if bwd:
                loss = _weighted_loss(out.min) + 0.5 * _weighted_loss(out.max)
                loss.backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "prod":
            x = _t(payload["x"]).requires_grad_(bwd)
            keepdim = bool(payload.get("keepdim", False))
            if payload.get("dim") is not None:
                d = validate_dim(int(payload["dim"]), x.ndim)
                out = torch.prod(x, dim=d, keepdim=keepdim)
            else:
                out = torch.prod(x)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "count_nonzero":
            x = _t(payload["x"])
            if payload.get("dim") is not None:
                d = validate_dim(int(payload["dim"]), x.ndim)
                out = torch.count_nonzero(x, dim=d)
            else:
                out = torch.count_nonzero(x)
            return {"shape": list(out.shape), "values": [int(v) for v in out.reshape(-1).tolist()]}

        if fn == "argwhere":
            x = _t(payload["x"])
            out = torch.argwhere(x)
            return {"shape": list(out.shape), "values": [int(v) for v in out.reshape(-1).tolist()]}

        if fn == "fliplr":
            x = _t(payload["x"])
            if x.ndim < 2:
                raise err_cls("INVALID_ARGUMENT", f"fliplr requires ndim >= 2, got ndim={x.ndim}")
            out = torch.fliplr(x)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "flipud":
            x = _t(payload["x"])
            if x.ndim < 1:
                raise err_cls("INVALID_ARGUMENT", f"flipud requires ndim >= 1, got ndim={x.ndim}")
            out = torch.flipud(x)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "broadcast_to":
            x = _t(payload["x"])
            target_shape = _check_nonneg_shape(payload.get("shape"), err_cls)
            try:
                out = torch.broadcast_to(x, target_shape)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "broadcast_shapes":
            raw_shapes = payload.get("shapes")
            if not isinstance(raw_shapes, list) or len(raw_shapes) == 0:
                raise err_cls("INVALID_ARGUMENT", "broadcast_shapes requires non-empty list of shapes")
            shapes = [tuple(_check_nonneg_shape(s, err_cls)) for s in raw_shapes]
            try:
                out = torch.broadcast_shapes(*shapes)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {"shape": list(out)}

        raise err_cls("INVALID_ARGUMENT", f"Unknown surf_math_reduce_ops fn '{fn}'")

    # ------------------------------------------------------------------
    # 3. surf_algebra_ops
    # ------------------------------------------------------------------
    def _surf_algebra_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_bwd(payload)

        if fn in ("addcmul", "addcdiv"):
            inp = _t(payload["input"]).requires_grad_(bwd)
            t1 = _t(payload["tensor1"]).requires_grad_(bwd)
            t2 = _t(payload["tensor2"]).requires_grad_(bwd)
            val = float(payload.get("value", 1.0))
            try:
                out = torch.addcmul(inp, t1, t2, value=val) if fn == "addcmul" else torch.addcdiv(inp, t1, t2, value=val)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(inp.grad)
                res["grad_t1"] = canon_tensor(t1.grad)
                res["grad_t2"] = canon_tensor(t2.grad)
            return res

        if fn == "addmv":
            inp = _t(payload["input"]).requires_grad_(bwd)
            mat = _t(payload["mat"]).requires_grad_(bwd)
            vec = _t(payload["vec"]).requires_grad_(bwd)
            beta = float(payload.get("beta", 1.0))
            alpha = float(payload.get("alpha", 1.0))
            if inp.ndim != 1 or mat.ndim != 2 or vec.ndim != 1 or mat.shape[0] != inp.shape[0] or mat.shape[1] != vec.shape[0]:
                raise err_cls("SHAPE_MISMATCH", f"Incompatible addmv shapes: input={list(inp.shape)}, mat={list(mat.shape)}, vec={list(vec.shape)}")
            out = torch.addmv(inp, mat, vec, beta=beta, alpha=alpha)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(inp.grad)
                res["grad_mat"] = canon_tensor(mat.grad)
                res["grad_vec"] = canon_tensor(vec.grad)
            return res

        if fn == "addbmm":
            inp = _t(payload["input"]).requires_grad_(bwd)
            b1 = _t(payload["batch1"]).requires_grad_(bwd)
            b2 = _t(payload["batch2"]).requires_grad_(bwd)
            beta = float(payload.get("beta", 1.0))
            alpha = float(payload.get("alpha", 1.0))
            if b1.ndim != 3 or b2.ndim != 3 or b1.shape[0] != b2.shape[0] or b1.shape[2] != b2.shape[1]:
                raise err_cls("SHAPE_MISMATCH", f"Incompatible addbmm batch shapes: {list(b1.shape)} vs {list(b2.shape)}")
            try:
                out = torch.addbmm(inp, b1, b2, beta=beta, alpha=alpha)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_input"] = canon_tensor(inp.grad)
                res["grad_batch1"] = canon_tensor(b1.grad)
                res["grad_batch2"] = canon_tensor(b2.grad)
            return res

        if fn in ("cross", "cross_c64"):
            a = _t(payload["a"]).requires_grad_(bwd)
            b = _t(payload["b"]).requires_grad_(bwd)
            d = validate_dim(int(payload.get("dim", -1)), a.ndim)
            if a.ndim != b.ndim or a.shape[d] != 3 or b.shape[d] != 3:
                raise err_cls("SHAPE_MISMATCH", f"cross requires dimension {d} of size 3, got {list(a.shape)} and {list(b.shape)}")
            try:
                out = torch.linalg.cross(a, b, dim=d)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            if fn == "cross_c64":
                res = {"shape": list(out.shape), **_canon_complex(out, canon_f32)}
                if bwd:
                    _complex_weighted_loss(out).backward()
                    ga = _canon_complex(a.grad, canon_f32)
                    gb = _canon_complex(b.grad, canon_f32)
                    res["grad_a_real"] = ga["real"]
                    res["grad_a_imag"] = ga["imag"]
                    res["grad_b_real"] = gb["real"]
                    res["grad_b_imag"] = gb["imag"]
                return res
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_a"] = canon_tensor(a.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "combinations":
            x = _t(payload["x"])
            r = int(payload.get("r", 2))
            with_rep = bool(payload.get("with_replacement", False))
            if x.ndim != 1 or r < 0:
                raise err_cls("INVALID_ARGUMENT", "combinations requires 1D tensor and r >= 0")
            out = torch.combinations(x, r=r, with_replacement=with_rep)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "gradient":
            x = _t(payload["x"])
            edge_order = int(payload.get("edge_order", 1))
            if edge_order not in (1, 2):
                raise err_cls("INVALID_ARGUMENT", "gradient edge_order must be 1 or 2")
            dim_raw = payload.get("dim")
            dim_arg: Any = None
            if isinstance(dim_raw, list):
                dim_arg = tuple(validate_dim(int(d), x.ndim) for d in dim_raw)
            elif dim_raw is not None:
                dim_arg = validate_dim(int(dim_raw), x.ndim)

            spacing_raw = payload.get("spacing", 1.0)
            if isinstance(spacing_raw, list):
                spacing_arg: Any = [float(s) for s in spacing_raw]
            else:
                spacing_arg = float(spacing_raw)

            kwargs: dict[str, Any] = {"spacing": spacing_arg, "edge_order": edge_order}
            if dim_arg is not None:
                kwargs["dim"] = dim_arg
            outs = torch.gradient(x, **kwargs)
            return {
                "outputs": [{"shape": list(o.shape), "values": canon_tensor(o)} for o in outs]
            }

        if fn == "histogramdd":
            x = _t(payload["x"])
            bins = payload["bins"]
            density = bool(payload.get("density", False))
            rng_raw = payload.get("range")
            flat_rng: list[float] | None = None
            if rng_raw is not None:
                if isinstance(rng_raw, list) and len(rng_raw) > 0 and isinstance(rng_raw[0], list):
                    flat_rng = [float(v) for pair in rng_raw for v in pair]
                else:
                    flat_rng = [float(v) for v in rng_raw]
            hist, bin_edges = torch.histogramdd(x, bins=bins, range=flat_rng, density=density)
            return {
                "shape": list(hist.shape),
                "hist": canon_tensor(hist),
                "bin_edges": [canon_tensor(e) for e in bin_edges],
            }

        if fn == "cholesky_inverse":
            u = _t(payload["u"]).requires_grad_(bwd)
            upper = bool(payload.get("upper", False))
            if u.ndim < 2 or u.shape[-1] != u.shape[-2]:
                raise err_cls("SHAPE_MISMATCH", f"cholesky_inverse requires square matrix, got {list(u.shape)}")
            out = torch.cholesky_inverse(u, upper=upper)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_u"] = canon_tensor(u.grad)
            return res

        if fn == "lu_unpack":
            lu_data = _t(payload["lu_data"])
            lu_pivots = _t(payload["lu_pivots"]).to(torch.int32)
            unpack_data = bool(payload.get("unpack_data", True))
            unpack_pivots = bool(payload.get("unpack_pivots", True))
            p, l_mat, u_mat = torch.lu_unpack(
                lu_data, lu_pivots, unpack_data=unpack_data, unpack_pivots=unpack_pivots
            )
            return {
                "p": {"shape": list(p.shape), "values": canon_tensor(p)} if p is not None else None,
                "l": {"shape": list(l_mat.shape), "values": canon_tensor(l_mat)} if l_mat is not None else None,
                "u": {"shape": list(u_mat.shape), "values": canon_tensor(u_mat)} if u_mat is not None else None,
            }

        if fn == "linalg_polar":
            a = _t(payload["a"]).requires_grad_(bwd)
            if a.ndim < 2 or a.shape[-2] < a.shape[-1]:
                raise err_cls("SHAPE_MISMATCH", f"linalg_polar requires M >= N, got {list(a.shape)}")
            u, p = torch.linalg.polar(a)
            res = {
                "u_shape": list(u.shape),
                "u_values": canon_tensor(u),
                "p_shape": list(p.shape),
                "p_values": canon_tensor(p),
            }
            if bwd:
                loss = _weighted_loss(u) + 0.5 * _weighted_loss(p)
                loss.backward()
                res["grad_a"] = canon_tensor(a.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown surf_algebra_ops fn '{fn}'")

    # ------------------------------------------------------------------
    # 4. surf_inplace_ops
    # ------------------------------------------------------------------
    unary_inplace_set = {
        "abs_", "neg_", "exp_", "log_", "sqrt_", "rsqrt_",
        "sin_", "cos_", "tanh_", "sigmoid_", "relu_", "silu_", "gelu_",
        "floor_", "ceil_", "round_", "trunc_", "reciprocal_", "square_",
        "erf_", "erfc_", "expm1_", "log1p_",
    }

    def _surf_inplace_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        subop = str(payload.get("subop", ""))

        if fn == "inplace_binary":
            x = _t(payload["x"]).clone()
            y_raw = payload["y"]
            y: Any = _t(y_raw) if isinstance(y_raw, dict) else float(y_raw)
            try:
                if subop == "add_":
                    x.add_(y, alpha=float(payload.get("alpha", 1.0)))
                elif subop == "sub_":
                    x.sub_(y, alpha=float(payload.get("alpha", 1.0)))
                elif subop == "mul_":
                    x.mul_(y)
                elif subop == "div_":
                    x.div_(y)
                elif subop == "pow_":
                    x.pow_(y)
                else:
                    raise err_cls("INVALID_ARGUMENT", f"Unknown inplace_binary subop '{subop}'")
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {"shape": list(x.shape), "values": canon_tensor(x)}

        if fn == "inplace_clamp":
            x = _t(payload["x"]).clone()
            if subop == "clamp_":
                lo = float(payload["min"]) if payload.get("min") is not None else None
                hi = float(payload["max"]) if payload.get("max") is not None else None
                x.clamp_(min=lo, max=hi)
            elif subop == "clamp_min_":
                x.clamp_min_(float(payload["min"]))
            elif subop == "clamp_max_":
                x.clamp_max_(float(payload["max"]))
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown inplace_clamp subop '{subop}'")
            return {"shape": list(x.shape), "values": canon_tensor(x)}

        if fn == "inplace_unary":
            if subop not in unary_inplace_set:
                raise err_cls("INVALID_ARGUMENT", f"Unknown inplace_unary subop '{subop}'")
            x = _t(payload["x"]).clone()
            if subop == "silu_":
                F.silu(x, inplace=True)
            elif subop == "gelu_":
                x.copy_(F.gelu(x))
            else:
                getattr(x, subop)()
            return {"shape": list(x.shape), "values": canon_tensor(x)}

        if fn == "inplace_fused":
            x = _t(payload["x"]).clone()
            t1 = _t(payload["t1"])
            t2 = _t(payload["t2"])
            val = float(payload.get("value", 1.0))
            try:
                if subop == "addcmul_":
                    x.addcmul_(t1, t2, value=val)
                elif subop == "addcdiv_":
                    x.addcdiv_(t1, t2, value=val)
                else:
                    raise err_cls("INVALID_ARGUMENT", f"Unknown inplace_fused subop '{subop}'")
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {"shape": list(x.shape), "values": canon_tensor(x)}

        if fn == "fill_diagonal_":
            x = _t(payload["x"]).clone()
            if x.ndim < 2:
                raise err_cls("INVALID_ARGUMENT", "fill_diagonal_ requires tensor with ndim >= 2")
            fill_val = float(payload["fill_value"])
            wrap = bool(payload.get("wrap", False))
            x.fill_diagonal_(fill_val, wrap=wrap)
            return {"shape": list(x.shape), "values": canon_tensor(x)}

        if fn == "index_put_":
            x = _t(payload["x"]).clone()
            idx_specs = payload["indices"]
            if not isinstance(idx_specs, list) or len(idx_specs) == 0:
                raise err_cls("INVALID_ARGUMENT", "index_put_ requires non-empty indices list")
            idxs = tuple(_t(s).to(torch.int64) for s in idx_specs)
            vals = _t(payload["values"])
            acc = bool(payload.get("accumulate", False))
            try:
                x.index_put_(idxs, vals, accumulate=acc)
            except IndexError as exc:
                raise err_cls("OUT_OF_BOUNDS", str(exc)) from exc
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {"shape": list(x.shape), "values": canon_tensor(x)}

        if fn == "inplace_version_check":
            mode = str(payload.get("mode", ""))
            x = _t(payload["x"])
            delta = float(payload.get("delta", 1.0))
            if mode == "leaf_requires_grad":
                leaf = x.clone().requires_grad_(True)
                try:
                    leaf.add_(delta)
                except RuntimeError as exc:
                    raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
                raise err_cls("BACKEND_ERROR", "Expected leaf in-place mutation to fail")
            if mode == "non_leaf":
                base = x.clone().requires_grad_(True)
                y = base * 2.0
                v0 = int(y._version)
                y.add_(delta)
                v1 = int(y._version)
                return {
                    "version_bumped": bool(v1 > v0),
                    "delta_version": int(v1 - v0),
                    "shape": list(y.shape),
                    "values": canon_tensor(y),
                }
            if mode == "no_grad":
                t = x.clone().requires_grad_(True)
                v0 = int(t._version)
                with torch.no_grad():
                    t.add_(delta)
                v1 = int(t._version)
                return {
                    "version_bumped": bool(v1 > v0),
                    "delta_version": int(v1 - v0),
                    "shape": list(t.shape),
                    "values": canon_tensor(t),
                }
            raise err_cls("INVALID_ARGUMENT", f"Unknown inplace_version_check mode '{mode}'")

        raise err_cls("INVALID_ARGUMENT", f"Unknown surf_inplace_ops fn '{fn}'")

    # ------------------------------------------------------------------
    # 5. surf_nn_autograd_ops
    # ------------------------------------------------------------------
    def _surf_nn_autograd_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_bwd(payload)

        if fn == "params_vector_roundtrip":
            ps = [_t(spec) for spec in payload["params"]]
            scale = float(payload.get("scale", 1.0))
            bias = float(payload.get("bias", 0.0))
            vec = nn.utils.parameters_to_vector(ps)
            vec_mod = vec * scale + bias
            targets = [torch.zeros_like(p) for p in ps]
            nn.utils.vector_to_parameters(vec_mod, targets)
            return {
                "vector_shape": list(vec.shape),
                "vector_values": canon_tensor(vec),
                "reconstructed": [{"shape": list(t.shape), "values": canon_tensor(t)} for t in targets],
            }

        if fn == "fuse_conv_bn":
            conv_w = _t(payload["conv_w"])
            conv_b = _t(payload["conv_b"]) if payload.get("conv_b") is not None else None
            bn_rm = _t(payload["bn_rm"])
            bn_rv = _t(payload["bn_rv"])
            bn_eps = float(payload.get("bn_eps", 1e-5))
            bn_w = _t(payload["bn_w"]) if payload.get("bn_w") is not None else None
            bn_b = _t(payload["bn_b"]) if payload.get("bn_b") is not None else None
            x = _t(payload["x"])
            stride = int(payload.get("stride", 1))
            padding = int(payload.get("padding", 0))
            if conv_w.ndim not in (3, 4, 5):
                raise err_cls("INVALID_ARGUMENT", f"fuse_conv_bn expects 3D/4D/5D conv_w, got {conv_w.ndim}D")
            c_out, c_in = conv_w.shape[0], conv_w.shape[1]
            if (
                bn_rm.shape != (c_out,)
                or bn_rv.shape != (c_out,)
                or (bn_w is not None and bn_w.shape != (c_out,))
                or (bn_b is not None and bn_b.shape != (c_out,))
                or (conv_b is not None and conv_b.shape != (c_out,))
                or x.ndim != conv_w.ndim
                or x.shape[1] != c_in
            ):
                raise err_cls("SHAPE_MISMATCH", "fuse_conv_bn channel or rank mismatch")
            fused_w, fused_b = fusion.fuse_conv_bn_weights(conv_w, conv_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b)
            conv_fn = {3: F.conv1d, 4: F.conv2d, 5: F.conv3d}[conv_w.ndim]
            out_fused = conv_fn(x, fused_w, fused_b, stride=stride, padding=padding)
            out_seq = F.batch_norm(
                conv_fn(x, conv_w, conv_b, stride=stride, padding=padding),
                bn_rm,
                bn_rv,
                bn_w,
                bn_b,
                training=False,
                eps=bn_eps,
            )
            max_diff = float((out_fused - out_seq).abs().max().item())
            return {
                "fused_w_shape": list(fused_w.shape),
                "fused_w_values": canon_tensor(fused_w),
                "fused_b_values": canon_tensor(fused_b),
                "out_shape": list(out_fused.shape),
                "out_values": canon_tensor(out_fused),
                "seq_match": bool(max_diff < 1e-4),
            }

        if fn == "fuse_linear_bn":
            lin_w = _t(payload["lin_w"])
            lin_b = _t(payload["lin_b"]) if payload.get("lin_b") is not None else None
            bn_rm = _t(payload["bn_rm"])
            bn_rv = _t(payload["bn_rv"])
            bn_eps = float(payload.get("bn_eps", 1e-5))
            bn_w = _t(payload["bn_w"])
            bn_b = _t(payload["bn_b"])
            x = _t(payload["x"])
            if lin_w.ndim != 2 or x.ndim != 2 or x.shape[1] != lin_w.shape[1] or bn_rm.shape != (lin_w.shape[0],):
                raise err_cls("SHAPE_MISMATCH", "fuse_linear_bn shape mismatch")
            fused_w, fused_b = fusion.fuse_linear_bn_weights(lin_w, lin_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b)
            out_fused = F.linear(x, fused_w, fused_b)
            out_seq = F.batch_norm(F.linear(x, lin_w, lin_b), bn_rm, bn_rv, bn_w, bn_b, training=False, eps=bn_eps)
            max_diff = float((out_fused - out_seq).abs().max().item())
            return {
                "fused_w_shape": list(fused_w.shape),
                "fused_w_values": canon_tensor(fused_w),
                "fused_b_values": canon_tensor(fused_b),
                "out_shape": list(out_fused.shape),
                "out_values": canon_tensor(out_fused),
                "seq_match": bool(max_diff < 1e-4),
            }

        if fn == "lazy_conv_transpose":
            dims = int(payload["dims"])
            if dims not in (1, 2, 3):
                raise err_cls("INVALID_ARGUMENT", "lazy_conv_transpose dims must be 1, 2, or 3")
            x = _t(payload["x"]).requires_grad_(bwd)
            w = _t(payload["weight"])
            b = _t(payload["bias"]) if payload.get("bias") is not None else None
            stride = int(payload.get("stride", 1))
            padding = int(payload.get("padding", 0))
            out_pad = int(payload.get("output_padding", 0))
            cls = {1: nn.LazyConvTranspose1d, 2: nn.LazyConvTranspose2d, 3: nn.LazyConvTranspose3d}[dims]
            mod = cls(
                out_channels=int(w.shape[1]),
                kernel_size=tuple(int(k) for k in w.shape[2:]),
                stride=stride,
                padding=padding,
                output_padding=out_pad,
                bias=(b is not None),
            )
            with torch.no_grad():
                _ = mod(x.detach())
                mod.weight.copy_(w)
                if b is not None and mod.bias is not None:
                    mod.bias.copy_(b)
            out = mod(x)
            res: dict[str, Any] = {
                "materialized_in_channels": int(mod.in_channels),
                "weight_shape": list(mod.weight.shape),
                "shape": list(out.shape),
                "values": canon_tensor(out),
            }
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "lazy_instance_norm":
            dims = int(payload["dims"])
            if dims not in (1, 2, 3):
                raise err_cls("INVALID_ARGUMENT", "lazy_instance_norm dims must be 1, 2, or 3")
            x = _t(payload["x"]).requires_grad_(bwd)
            w = _t(payload["weight"])
            b = _t(payload["bias"])
            eps = float(payload.get("eps", 1e-5))
            cls = {1: nn.LazyInstanceNorm1d, 2: nn.LazyInstanceNorm2d, 3: nn.LazyInstanceNorm3d}[dims]
            mod = cls(eps=eps, affine=True)
            with torch.no_grad():
                _ = mod(x.detach())
                mod.weight.copy_(w)
                mod.bias.copy_(b)
            out = mod(x)
            res = {
                "materialized_num_features": int(mod.num_features),
                "shape": list(out.shape),
                "values": canon_tensor(out),
            }
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "gradgradcheck_case":
            target = str(payload["target"])
            x = _t(payload["x"]).to(torch.float64).requires_grad_(True)
            if target == "asinh":
                func = torch.asinh
                inputs = (x,)
            elif target == "logsumexp":
                func = lambda t: torch.logsumexp(t, dim=-1)
                inputs = (x,)
            elif target == "addcmul":
                t1 = _t(payload["t1"]).to(torch.float64).requires_grad_(True)
                t2 = _t(payload["t2"]).to(torch.float64).requires_grad_(True)
                val = float(payload.get("value", 1.5))
                func = lambda a, b, c: torch.addcmul(a, b, c, value=val)
                inputs = (x, t1, t2)
            elif target == "sin_sq":
                func = lambda t: torch.sin(t * t)
                inputs = (x,)
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown gradgradcheck target '{target}'")
            passed = bool(torch.autograd.gradgradcheck(func, inputs, eps=1e-6, atol=1e-4, rtol=1e-3))
            y = func(*inputs)
            g1_tuple = torch.autograd.grad(y.sum(), inputs, create_graph=True)
            g2_terms = [(g * g).sum() for g in g1_tuple if g.requires_grad]
            if g2_terms:
                g2_loss = sum(g2_terms)
                g2_raw = torch.autograd.grad(g2_loss, inputs, allow_unused=True)
                g2_tuple = tuple(
                    torch.zeros_like(inp) if g is None else g for inp, g in zip(inputs, g2_raw)
                )
            else:
                g2_tuple = tuple(torch.zeros_like(inp) for inp in inputs)
            return {
                "target": target,
                "passed": passed,
                "first_grad": [canon_tensor(g) for g in g1_tuple],
                "second_grad": [canon_tensor(g) for g in g2_tuple],
            }

        if fn == "autograd_functional":
            subop = str(payload["subop"])
            x = _t(payload["x"])

            def _vec_poly(t: torch.Tensor) -> torch.Tensor:
                return torch.stack([
                    t[0] * t[0] + t[1] * t[2],
                    torch.sin(t[1]) + t[2] * t[2],
                    t[0] * t[2] - t[1],
                ])

            def _cubic_quad(t: torch.Tensor) -> torch.Tensor:
                return (t * t * t).sum() + 0.5 * (t[:-1] * t[1:]).sum()

            if subop in ("vjp", "jvp"):
                v = _t(payload["v"])
                out, deriv = AF.vjp(_vec_poly, x, v) if subop == "vjp" else AF.jvp(_vec_poly, x, v)
                return {
                    "out_shape": list(out.shape),
                    "out_values": canon_tensor(out),
                    "deriv_shape": list(deriv.shape),
                    "deriv_values": canon_tensor(deriv),
                }
            if subop == "jacobian":
                jac = AF.jacobian(_vec_poly, x)
                return {"shape": list(jac.shape), "values": canon_tensor(jac)}
            if subop == "hessian":
                hess = AF.hessian(_cubic_quad, x)
                return {"shape": list(hess.shape), "values": canon_tensor(hess)}
            if subop in ("vhp", "hvp"):
                v = _t(payload["v"])
                out, deriv = AF.vhp(_cubic_quad, x, v) if subop == "vhp" else AF.hvp(_cubic_quad, x, v)
                return {
                    "out_value": canon_f32(float(out.item())),
                    "deriv_shape": list(deriv.shape),
                    "deriv_values": canon_tensor(deriv),
                }
            raise err_cls("INVALID_ARGUMENT", f"Unknown autograd_functional subop '{subop}'")

        if fn == "detect_anomaly_check":
            trigger_nan = bool(payload.get("trigger_nan", True))
            detected = False
            with _ANOMALY_LOCK, warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                try:
                    with torch.autograd.detect_anomaly():
                        if trigger_nan:
                            x = torch.tensor([0.0, 1.0], dtype=torch.float32, requires_grad=True)
                            (x / x).sum().backward()
                        else:
                            x = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
                            (x * x).sum().backward()
                except RuntimeError:
                    detected = True
            return {"trigger_nan": trigger_nan, "detected": detected}

        raise err_cls("INVALID_ARGUMENT", f"Unknown surf_nn_autograd_ops fn '{fn}'")

    # ------------------------------------------------------------------
    # 6. surf_dist_tails_ops
    # ------------------------------------------------------------------
    def _surf_dist_tails_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn == "transform_eval":
            kind = str(payload["kind"])
            x = _t(payload["x"])
            if kind == "softmax":
                tr: D.Transform = D.transforms.SoftmaxTransform()
            elif kind == "corr_cholesky":
                tr = D.transforms.CorrCholeskyTransform()
            elif kind == "cat":
                lengths = [int(v) for v in payload.get("lengths", [2, 2])]
                tr = D.transforms.CatTransform(
                    [D.transforms.ExpTransform(), D.transforms.AffineTransform(1.0, 2.0)],
                    dim=-1,
                    lengths=lengths,
                )
            elif kind == "stack":
                tr = D.transforms.StackTransform(
                    [D.transforms.ExpTransform(), D.transforms.SigmoidTransform()],
                    dim=-1,
                )
            elif kind == "cdf_normal":
                loc = float(payload.get("loc", 0.0))
                scale = float(payload.get("scale", 1.0))
                tr = D.transforms.CumulativeDistributionTransform(D.Normal(loc, scale))
            elif kind == "independent":
                reint = int(payload.get("reinterpreted_batch_ndims", 1))
                tr = D.transforms.IndependentTransform(D.transforms.ExpTransform(), reint)
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown transform kind '{kind}'")

            y = tr(x)
            x_rec = tr.inv(y)
            try:
                ladj = tr.log_abs_det_jacobian(x, y)
                ladj_shape: list[int] | None = list(ladj.shape)
                ladj_vals: list[float] | None = canon_tensor(ladj)
            except NotImplementedError:
                ladj_shape = None
                ladj_vals = None
            return {
                "y_shape": list(y.shape),
                "y_values": canon_tensor(y),
                "x_rec_shape": list(x_rec.shape),
                "x_rec_values": canon_tensor(x_rec),
                "ladj_shape": ladj_shape,
                "ladj_values": ladj_vals,
            }

        if fn == "dist_eval":
            kind = str(payload["kind"])
            val = _t(payload["value"])
            try:
                if kind == "low_rank_mvn":
                    dist: D.Distribution = D.LowRankMultivariateNormal(
                        loc=_t(payload["loc"]),
                        cov_factor=_t(payload["cov_factor"]),
                        cov_diag=_t(payload["cov_diag"]),
                        validate_args=True,
                    )
                elif kind == "lkj_cholesky":
                    conc_raw = payload["concentration"]
                    conc = _t(conc_raw) if isinstance(conc_raw, dict) else float(conc_raw)
                    dist = D.LKJCholesky(dim=int(payload["dim"]), concentration=conc, validate_args=True)
                elif kind == "logistic_normal":
                    dist = D.LogisticNormal(loc=_t(payload["loc"]), scale=_t(payload["scale"]), validate_args=True)
                elif kind == "kumaraswamy":
                    dist = D.Kumaraswamy(
                        concentration1=_t(payload["concentration1"]),
                        concentration0=_t(payload["concentration0"]),
                        validate_args=True,
                    )
                elif kind == "inverse_gamma":
                    dist = D.InverseGamma(
                        concentration=_t(payload["concentration"]),
                        rate=_t(payload["rate"]),
                        validate_args=True,
                    )
                elif kind == "fisher_snedecor":
                    dist = D.FisherSnedecor(df1=_t(payload["df1"]), df2=_t(payload["df2"]), validate_args=True)
                elif kind == "generalized_pareto":
                    dist = D.GeneralizedPareto(
                        loc=_t(payload["loc"]),
                        scale=_t(payload["scale"]),
                        concentration=_t(payload["concentration"]),
                        validate_args=True,
                    )
                elif kind == "continuous_bernoulli":
                    dist = D.ContinuousBernoulli(probs=_t(payload["probs"]), validate_args=True)
                elif kind == "one_hot_cat_st":
                    dist = D.OneHotCategoricalStraightThrough(probs=_t(payload["probs"]), validate_args=True)
                else:
                    raise err_cls("INVALID_ARGUMENT", f"Unknown distribution kind '{kind}'")
                lp = dist.log_prob(val)
            except ValueError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc

            def _opt_stat(getter: Callable[[], torch.Tensor]) -> dict[str, Any] | None:
                try:
                    t = getter()
                except NotImplementedError:
                    return None
                if not bool(torch.isfinite(t).all().item()):
                    return None
                return {"shape": list(t.shape), "values": canon_tensor(t)}

            return {
                "log_prob": {"shape": list(lp.shape), "values": canon_tensor(lp)},
                "mean": _opt_stat(lambda: dist.mean),
                "variance": _opt_stat(lambda: dist.variance),
                "entropy": _opt_stat(lambda: dist.entropy()),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown surf_dist_tails_ops fn '{fn}'")

    # ------------------------------------------------------------------
    # 7. surf_compile_ops
    # ------------------------------------------------------------------
    def _run_compile_graph(
        graph: str,
        inputs: list[torch.Tensor],
        params: dict[str, Any],
    ) -> torch.Tensor:
        if graph == "permute":
            x = inputs[0]
            dims = [int(d) for d in params["dims"]]
            if len(dims) != x.ndim:
                raise err_cls("INVALID_ARGUMENT", f"permute dims length {len(dims)} != ndim {x.ndim}")
            return x.permute(*dims)
        if graph == "slice":
            x = inputs[0]
            dim = validate_dim(int(params["dim"]), x.ndim)
            start = int(params["start"])
            end = int(params["end"])
            step = int(params.get("step", 1))
            if step <= 0:
                raise err_cls("INVALID_ARGUMENT", "slice step must be > 0")
            sl = [slice(None)] * x.ndim
            sl[dim] = slice(start, end, step)
            return x[tuple(sl)]
        if graph == "select":
            x = inputs[0]
            dim = validate_dim(int(params["dim"]), x.ndim)
            idx = int(params["index"])
            if idx < -x.shape[dim] or idx >= x.shape[dim]:
                raise err_cls(
                    "OUT_OF_BOUNDS",
                    f"select index {idx} out of range for dim {dim} of size {x.shape[dim]}",
                )
            return x.select(dim, idx)
        if graph == "unsqueeze":
            x = inputs[0]
            dim = int(params["dim"])
            return x.unsqueeze(dim)
        if graph == "squeeze":
            x = inputs[0]
            dim = params.get("dim")
            return x.squeeze(int(dim)) if dim is not None else x.squeeze()
        if graph == "cat":
            dim = validate_dim(int(params.get("dim", 0)), inputs[0].ndim)
            return torch.cat(inputs, dim=dim)
        if graph == "stack":
            dim = int(params.get("dim", 0))
            return torch.stack(inputs, dim=dim)
        if graph == "log_softmax":
            x = inputs[0]
            dim = validate_dim(int(params.get("dim", -1)), x.ndim)
            return F.log_softmax(x, dim=dim)
        if graph == "logsumexp":
            x = inputs[0]
            dims = [validate_dim(int(d), x.ndim) for d in params["dims"]]
            keepdim = bool(params.get("keepdim", False))
            return torch.logsumexp(x, dim=dims, keepdim=keepdim)
        if graph == "amax":
            x = inputs[0]
            dims = [validate_dim(int(d), x.ndim) for d in params["dims"]]
            keepdim = bool(params.get("keepdim", False))
            return torch.amax(x, dim=dims, keepdim=keepdim)
        if graph == "amin":
            x = inputs[0]
            dims = [validate_dim(int(d), x.ndim) for d in params["dims"]]
            keepdim = bool(params.get("keepdim", False))
            return torch.amin(x, dim=dims, keepdim=keepdim)
        if graph == "conv3d":
            x, w = inputs[0], inputs[1]
            b = inputs[2] if len(inputs) > 2 else None
            return F.conv3d(
                x,
                w,
                b,
                stride=int(params.get("stride", 1)),
                padding=int(params.get("padding", 0)),
            )
        if graph == "interpolate":
            x = inputs[0]
            mode = str(params.get("mode", "bilinear"))
            size = [int(s) for s in params["size"]]
            if mode == "nearest":
                return F.interpolate(x, size=size, mode="nearest")
            return F.interpolate(
                x,
                size=size,
                mode=mode,
                align_corners=bool(params.get("align_corners", False)),
            )
        if graph == "grid_sample":
            x, grid = inputs[0], inputs[1]
            return F.grid_sample(
                x,
                grid,
                mode=str(params.get("mode", "bilinear")),
                padding_mode=str(params.get("padding_mode", "zeros")),
                align_corners=bool(params.get("align_corners", False)),
            )
        if graph == "addcmul":
            x, t1, t2 = inputs[0], inputs[1], inputs[2]
            return torch.addcmul(x, t1, t2, value=float(params.get("value", 1.0)))

        # Composed multi-op Wave 12 graphs
        if graph == "comp_permute_cat_lse_addcmul":
            a, b, c, d = inputs[0], inputs[1], inputs[2], inputs[3]
            a_p = a.permute(0, 2, 1)
            cat_ab = torch.cat([a_p, b], dim=1)
            lse = torch.logsumexp(cat_ab, dim=[2], keepdim=True)
            return torch.addcmul(c, lse, d, value=float(params.get("value", 0.5)))
        if graph == "comp_conv3d_amax":
            x, w, b = inputs[0], inputs[1], inputs[2]
            y = F.conv3d(x, w, b, stride=1, padding=0)
            return torch.amax(y, dim=[2, 3], keepdim=False)
        if graph == "comp_interpolate_grid_sample":
            x, grid = inputs[0], inputs[1]
            up = F.interpolate(x, size=[4, 4], mode="bilinear", align_corners=False)
            return F.grid_sample(up, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        if graph == "comp_stack_log_softmax_amin":
            a, b = inputs[0], inputs[1]
            st = torch.stack([a, b], dim=1)
            ls = F.log_softmax(st, dim=-1)
            return torch.amin(ls, dim=[1], keepdim=False)
        if graph == "comp_slice_select_unsq_sq":
            x = inputs[0]
            sl = x[:, 1:4:2, :]
            sel = sl.select(1, 0)
            u = sel.unsqueeze(1)
            return u.squeeze(1)

        raise err_cls("INVALID_ARGUMENT", f"Unknown surf_compile_ops graph '{graph}'")

    def _surf_compile_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        graph = str(payload.get("graph", ""))
        raw_inputs = payload.get("inputs")
        if not isinstance(raw_inputs, list) or len(raw_inputs) == 0:
            raise err_cls("INVALID_ARGUMENT", "surf_compile_ops requires non-empty 'inputs' list")
        params = dict(payload.get("params") or {})

        if fn == "compile_forward":
            inputs = [_t(s) for s in raw_inputs]
            out = _run_compile_graph(graph, inputs, params)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "compile_aot_backward":
            inputs = [_t(s).requires_grad_(True) for s in raw_inputs]
            out = _run_compile_graph(graph, inputs, params)
            loss = _weighted_loss(out)
            loss.backward()
            return {
                "loss": canon_f32(float(loss.item())),
                "out_shape": list(out.shape),
                "out_values": canon_tensor(out),
                "grads": [canon_tensor(t.grad) for t in inputs],
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown surf_compile_ops fn '{fn}'")

    return {
        "surf_types_init_ops": _surf_types_init_ops,
        "surf_math_reduce_ops": _surf_math_reduce_ops,
        "surf_algebra_ops": _surf_algebra_ops,
        "surf_inplace_ops": _surf_inplace_ops,
        "surf_nn_autograd_ops": _surf_nn_autograd_ops,
        "surf_dist_tails_ops": _surf_dist_tails_ops,
        "surf_compile_ops": _surf_compile_ops,
    }
