"""PyTorch 2.14.1 Golden Oracle handlers for Wave 10 Complementary Math & Discrete GPU (Groups 19-22)."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch


def _weighted_loss(out: torch.Tensor) -> torch.Tensor:
    numel = out.numel()
    w_vals = [math.sin((i + 1) * 0.37 + 91.0 * 1.13) for i in range(numel)]
    weight = torch.tensor(w_vals, dtype=out.dtype).reshape(list(out.shape))
    return (out * weight).sum()


def _make_complex_tensor(spec: dict[str, Any], err_cls: type[Exception]) -> torch.Tensor:
    shape = spec.get("shape")
    if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise err_cls("INVALID_ARGUMENT", f"Invalid complex shape: {shape!r}")
    re = spec.get("real")
    im = spec.get("imag")
    if not isinstance(re, list) or not isinstance(im, list) or len(re) != len(im):
        raise err_cls("INVALID_ARGUMENT", "Complex tensor spec requires matching 'real' and 'imag' lists")
    dtype = torch.complex128 if spec.get("dtype") == "complex128" else torch.complex64
    r_dt = torch.float64 if dtype == torch.complex128 else torch.float32
    rt = torch.tensor(re, dtype=r_dt).reshape(shape)
    it = torch.tensor(im, dtype=r_dt).reshape(shape)
    return torch.complex(rt, it)


def _canon_complex(t: torch.Tensor, canon_f32: Callable[[float], float]) -> dict[str, list[float]]:
    flat = t.detach().contiguous().reshape(-1)
    return {
        "real": [canon_f32(float(v)) for v in flat.real.tolist()],
        "imag": [canon_f32(float(v)) for v in flat.imag.tolist()],
    }


def _sorted_complex_pairs(t: torch.Tensor, canon_f32: Callable[[float], float]) -> dict[str, list[float]]:
    flat = t.detach().contiguous().reshape(-1)
    pairs = [(float(r), float(i)) for r, i in zip(flat.real.tolist(), flat.imag.tolist())]
    pairs.sort(key=lambda p: (round(p[0], 4), round(p[1], 4)))
    return {
        "real": [canon_f32(p[0]) for p in pairs],
        "imag": [canon_f32(p[1]) for p in pairs],
    }


def _make_typed_tensor(
    spec: dict[str, Any],
    make_tensor: Callable[..., torch.Tensor],
    err_cls: type[Exception],
) -> torch.Tensor:
    dt = spec.get("dtype")
    if dt in ("complex64", "complex128"):
        return _make_complex_tensor(spec, err_cls)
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


def build_comp_handlers(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    def _comp_special_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        need_grad = bool(payload.get("grad", False))

        unary_map = {
            "entr": torch.special.entr,
            "expit": torch.special.expit,
            "exp2": torch.special.exp2,
            "erfcx": torch.special.erfcx,
            "ndtr": torch.special.ndtr,
            "log_ndtr": torch.special.log_ndtr,
            "sinc": torch.special.sinc,
            "i0": torch.special.i0,
            "i0e": torch.special.i0e,
            "i1": torch.special.i1,
            "i1e": torch.special.i1e,
            "bessel_j0": torch.special.bessel_j0,
            "bessel_j1": torch.special.bessel_j1,
            "bessel_y0": torch.special.bessel_y0,
            "bessel_y1": torch.special.bessel_y1,
        }
        if fn in unary_map:
            x = _make_typed_tensor(payload["x"], make_tensor, err_cls).to(torch.float32)
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            out = unary_map[fn](x)
            if payload.get("check_nonfinite"):
                flat = out.detach().reshape(-1).tolist()
                return {
                    "shape": list(out.shape),
                    "is_neg_inf": [math.isinf(v) and v < 0 for v in flat],
                    "is_nan": [math.isnan(v) for v in flat],
                    "finite_values": [canon_f32(v) if math.isfinite(v) else 0.0 for v in flat],
                }
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "logit":
            x = _make_typed_tensor(payload["x"], make_tensor, err_cls).to(torch.float32)
            eps = payload.get("eps")
            if eps is not None:
                eps = float(eps)
                if eps < 0.0 or eps > 0.5:
                    raise err_cls("INVALID_ARGUMENT", "logit eps must be in [0, 0.5]")
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            out = torch.special.logit(x, eps=eps)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "polygamma":
            n = int(payload["n"])
            if n < 0:
                raise err_cls("INVALID_ARGUMENT", f"polygamma order n must be >= 0, got {n}")
            x = _make_typed_tensor(payload["x"], make_tensor, err_cls).to(torch.float32)
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            out = torch.special.polygamma(n, x)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "multigammaln":
            p = int(payload["p"])
            if p < 1:
                raise err_cls("INVALID_ARGUMENT", f"multigammaln p must be >= 1, got {p}")
            x = _make_typed_tensor(payload["x"], make_tensor, err_cls).to(torch.float32)
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            out = torch.special.multigammaln(x, p)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("xlogy", "xlog1py"):
            x = _make_typed_tensor(payload["x"], make_tensor, err_cls).to(torch.float32)
            y = _make_typed_tensor(payload["y"], make_tensor, err_cls).to(torch.float32)
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
                y = y.detach().clone().requires_grad_(True)
            op = torch.special.xlogy if fn == "xlogy" else torch.special.xlog1py
            out = op(x, y)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None and y.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
                res["grad_y"] = canon_tensor(y.grad)
            return res

        if fn in ("gammainc", "gammaincc"):
            a = _make_typed_tensor(payload["a"], make_tensor, err_cls).to(torch.float32)
            x = _make_typed_tensor(payload["x"], make_tensor, err_cls).to(torch.float32)
            if bool(payload.get("grad_a", False)):
                raise err_cls("INVALID_ARGUMENT", f"the derivative for '{fn}: input' is not implemented")
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            op = torch.special.gammainc if fn == "gammainc" else torch.special.gammaincc
            out = op(a, x)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "zeta":
            x = _make_typed_tensor(payload["x"], make_tensor, err_cls).to(torch.float32)
            q = _make_typed_tensor(payload["q"], make_tensor, err_cls).to(torch.float32)
            grad_q = bool(payload.get("grad_q", False))
            if need_grad:
                raise err_cls("INVALID_ARGUMENT", "the derivative for 'zeta: x' is not implemented")
            if grad_q:
                q = q.detach().clone().requires_grad_(True)
            out = torch.special.zeta(x, q)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if grad_q:
                _weighted_loss(out).backward()
                assert q.grad is not None
                res["grad_q"] = canon_tensor(q.grad)
            return res

        poly_map = {
            "chebyshev_t": torch.special.chebyshev_polynomial_t,
            "chebyshev_u": torch.special.chebyshev_polynomial_u,
            "hermite_h": torch.special.hermite_polynomial_h,
            "hermite_he": torch.special.hermite_polynomial_he,
            "laguerre_l": torch.special.laguerre_polynomial_l,
            "legendre_p": torch.special.legendre_polynomial_p,
        }
        if fn in poly_map:
            x = _make_typed_tensor(payload["x"], make_tensor, err_cls).to(torch.float32)
            n = _make_typed_tensor(payload["n"], make_tensor, err_cls).to(torch.int64)
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            out = poly_map[fn](x, n)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown comp_special_ops fn: {fn}")

    def _comp_windows_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        m = int(payload["m"])
        if m < 0:
            raise err_cls("INVALID_ARGUMENT", f"window length must be >= 0, got {m}")
        sym = bool(payload.get("sym", True))

        if fn == "kaiser":
            beta = float(payload.get("beta", 12.0))
            if beta < 0.0:
                raise err_cls("INVALID_ARGUMENT", f"kaiser beta must be >= 0, got {beta}")
            out = torch.signal.windows.kaiser(m, beta=beta, sym=sym, dtype=torch.float32)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "kaiser_window":
            periodic = bool(payload.get("periodic", True))
            beta = float(payload.get("beta", 12.0))
            if beta < 0.0:
                raise err_cls("INVALID_ARGUMENT", f"kaiser_window beta must be >= 0, got {beta}")
            out = torch.kaiser_window(m, periodic=periodic, beta=beta, dtype=torch.float32)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "gaussian":
            std = float(payload.get("std", 1.0))
            if std <= 0.0:
                raise err_cls("INVALID_ARGUMENT", f"gaussian std must be > 0, got {std}")
            out = torch.signal.windows.gaussian(m, std=std, sym=sym, dtype=torch.float32)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "cosine":
            out = torch.signal.windows.cosine(m, sym=sym, dtype=torch.float32)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        if fn == "exponential":
            tau = float(payload.get("tau", 1.0))
            if tau <= 0.0:
                raise err_cls("INVALID_ARGUMENT", f"exponential tau must be > 0, got {tau}")
            center = payload.get("center")
            if center is not None:
                center = float(center)
                if sym:
                    raise err_cls("INVALID_ARGUMENT", "exponential window cannot set center when sym=True")
            out = torch.signal.windows.exponential(m, center=center, tau=tau, sym=sym, dtype=torch.float32)
            return {"shape": list(out.shape), "values": canon_tensor(out)}
        raise err_cls("INVALID_ARGUMENT", f"Unknown comp_windows_ops fn: {fn}")

    def _comp_distance_search_grid_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        need_grad = bool(payload.get("grad", False))

        if fn == "cdist":
            p_raw = payload.get("p", 2.0)
            p = float("inf") if p_raw == "inf" else float(p_raw)
            if p < 0.0:
                raise err_cls("INVALID_ARGUMENT", f"cdist p must be >= 0, got {p}")
            x1 = make_tensor(payload["x1"]).to(torch.float32)
            x2 = make_tensor(payload["x2"]).to(torch.float32)
            if x1.ndim < 2 or x2.ndim < 2 or x1.shape[-1] != x2.shape[-1]:
                raise err_cls("SHAPE_MISMATCH", "cdist requires rank >= 2 and matching last dim")
            if need_grad:
                x1 = x1.detach().clone().requires_grad_(True)
                x2 = x2.detach().clone().requires_grad_(True)
            out = torch.cdist(x1, x2, p=p)
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x1.grad is not None and x2.grad is not None
                res["grad_x1"] = canon_tensor(x1.grad)
                res["grad_x2"] = canon_tensor(x2.grad)
            return res

        if fn == "tensordot":
            a = make_tensor(payload["a"]).to(torch.float32)
            b = make_tensor(payload["b"]).to(torch.float32)
            if need_grad:
                a = a.detach().clone().requires_grad_(True)
                b = b.detach().clone().requires_grad_(True)
            dims = payload["dims"]
            if isinstance(dims, int):
                out = torch.tensordot(a, b, dims=dims)
            else:
                out = torch.tensordot(a, b, dims=(list(dims[0]), list(dims[1])))
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert a.grad is not None and b.grad is not None
                res["grad_a"] = canon_tensor(a.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "einsum_opt":
            eq = str(payload["equation"])
            ops = [make_tensor(s).to(torch.float32) for s in payload["operands"]]
            if need_grad:
                ops = [t.detach().clone().requires_grad_(True) for t in ops]
            out = torch.einsum(eq, *ops)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grads"] = [canon_tensor(t.grad) for t in ops if t.grad is not None]
            return res

        if fn in ("searchsorted", "bucketize"):
            seq = make_tensor(payload["boundaries"]).to(torch.float32)
            vals = make_tensor(payload["values"]).to(torch.float32)
            right = bool(payload.get("right", False))
            out_int32 = bool(payload.get("out_int32", False))
            if fn == "bucketize":
                if seq.ndim != 1:
                    raise err_cls("SHAPE_MISMATCH", "bucketize boundaries must be 1D")
                out = torch.bucketize(vals, seq, out_int32=out_int32, right=right)
            else:
                out = torch.searchsorted(seq, vals, out_int32=out_int32, right=right)
            return {
                "shape": list(out.shape),
                "dtype": "i32" if out_int32 else "i64",
                "int_values": [int(v) for v in out.reshape(-1).tolist()],
            }

        if fn == "histc":
            x = make_tensor(payload["x"]).to(torch.float32)
            bins = int(payload.get("bins", 100))
            if bins <= 0:
                raise err_cls("INVALID_ARGUMENT", f"histc bins must be > 0, got {bins}")
            lo = float(payload.get("min", 0.0))
            hi = float(payload.get("max", 0.0))
            out = torch.histc(x, bins=bins, min=lo, max=hi)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "histogram":
            x = make_tensor(payload["x"]).to(torch.float32)
            bins_spec = payload["bins"]
            density = bool(payload.get("density", False))
            weight = make_tensor(payload["weight"]).to(torch.float32) if payload.get("weight") is not None else None
            if isinstance(bins_spec, int):
                if bins_spec <= 0:
                    raise err_cls("INVALID_ARGUMENT", "histogram bins must be > 0")
                rng = payload.get("range")
                rng_t = (float(rng[0]), float(rng[1])) if rng is not None else None
                hist, edges = torch.histogram(x, bins=bins_spec, range=rng_t, weight=weight, density=density)
            else:
                edges_in = make_tensor(bins_spec).to(torch.float32)
                hist, edges = torch.histogram(x, bins=edges_in, weight=weight, density=density)
            return {
                "hist_shape": list(hist.shape),
                "hist": canon_tensor(hist),
                "edges": canon_tensor(edges),
            }

        if fn == "isin":
            elems = _make_typed_tensor(payload["elements"], make_tensor, err_cls)
            test_elems = _make_typed_tensor(payload["test_elements"], make_tensor, err_cls)
            assume_unique = bool(payload.get("assume_unique", False))
            invert = bool(payload.get("invert", False))
            out = torch.isin(elems, test_elems, assume_unique=assume_unique, invert=invert)
            return {
                "shape": list(out.shape),
                "bool_values": [bool(v) for v in out.reshape(-1).tolist()],
            }

        if fn == "meshgrid":
            ts = [make_tensor(s).to(torch.float32) for s in payload["tensors"]]
            indexing = str(payload.get("indexing", "ij"))
            if indexing not in ("ij", "xy"):
                raise err_cls("INVALID_ARGUMENT", f"meshgrid indexing must be 'ij' or 'xy', got {indexing}")
            outs = torch.meshgrid(*ts, indexing=indexing)
            return {
                "shapes": [list(t.shape) for t in outs],
                "values": [canon_tensor(t) for t in outs],
            }

        if fn == "cartesian_prod":
            ts = [make_tensor(s).to(torch.float32) for s in payload["tensors"]]
            out = torch.cartesian_prod(*ts)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "block_diag":
            ts = [make_tensor(s).to(torch.float32) for s in payload["tensors"]]
            if need_grad:
                ts = [t.detach().clone().requires_grad_(True) for t in ts]
            out = torch.block_diag(*ts)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                res["grads"] = [canon_tensor(t.grad) for t in ts if t.grad is not None]
            return res

        if fn == "vander":
            x = make_tensor(payload["x"]).to(torch.float32)
            n_val = payload.get("n")
            increasing = bool(payload.get("increasing", False))
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            out = torch.vander(x, N=int(n_val) if n_val is not None else None, increasing=increasing)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown comp_distance_search_grid_ops fn: {fn}")

    def _comp_scan_calc_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        need_grad = bool(payload.get("grad", False))

        if fn in ("cummax", "cummin"):
            x = make_tensor(payload["x"]).to(torch.float32)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            vals, idxs = torch.cummax(x, dim=dim) if fn == "cummax" else torch.cummin(x, dim=dim)
            res: dict[str, Any] = {
                "shape": list(vals.shape),
                "values": canon_tensor(vals),
                "indices": [int(v) for v in idxs.reshape(-1).tolist()],
            }
            if need_grad:
                _weighted_loss(vals).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "logcumsumexp":
            x = make_tensor(payload["x"]).to(torch.float32)
            dim = validate_dim(int(payload["dim"]), x.ndim)
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            out = torch.logcumsumexp(x, dim=dim)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "diff":
            x = make_tensor(payload["x"]).to(torch.float32)
            n = int(payload.get("n", 1))
            if n < 0:
                raise err_cls("INVALID_ARGUMENT", f"diff n must be >= 0, got {n}")
            dim = validate_dim(int(payload.get("dim", -1)), x.ndim)
            prepend = make_tensor(payload["prepend"]).to(torch.float32) if payload.get("prepend") is not None else None
            append = make_tensor(payload["append"]).to(torch.float32) if payload.get("append") is not None else None
            if need_grad:
                x = x.detach().clone().requires_grad_(True)
            out = torch.diff(x, n=n, dim=dim, prepend=prepend, append=append)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert x.grad is not None
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("trapezoid", "cumulative_trapezoid"):
            y = make_tensor(payload["y"]).to(torch.float32)
            dim = validate_dim(int(payload.get("dim", -1)), y.ndim)
            x = make_tensor(payload["x"]).to(torch.float32) if payload.get("x") is not None else None
            dx = float(payload.get("dx", 1.0))
            if need_grad:
                y = y.detach().clone().requires_grad_(True)
                if x is not None:
                    x = x.detach().clone().requires_grad_(True)
            op = torch.trapezoid if fn == "trapezoid" else torch.cumulative_trapezoid
            out = op(y, x=x, dim=dim) if x is not None else op(y, dx=dx, dim=dim)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert y.grad is not None
                res["grad_y"] = canon_tensor(y.grad)
                if x is not None and x.grad is not None:
                    res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn in ("hypot", "copysign", "nextafter", "heaviside"):
            a = make_tensor(payload["a"]).to(torch.float32)
            b = make_tensor(payload["b"]).to(torch.float32)
            if need_grad:
                a = a.detach().clone().requires_grad_(True)
                b = b.detach().clone().requires_grad_(True)
            op = getattr(torch, fn)
            out = op(a, b)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert a.grad is not None and b.grad is not None
                res["grad_a"] = canon_tensor(a.grad)
                res["grad_b"] = canon_tensor(b.grad)
            return res

        if fn == "frexp":
            x = make_tensor(payload["x"]).to(torch.float32)
            mant, exp = torch.frexp(x)
            return {
                "shape": list(mant.shape),
                "mantissa": canon_tensor(mant),
                "exponent": [int(v) for v in exp.reshape(-1).tolist()],
            }

        if fn == "ldexp":
            a = make_tensor(payload["a"]).to(torch.float32)
            b = _make_typed_tensor(payload["b"], make_tensor, err_cls).to(torch.int32)
            if need_grad:
                a = a.detach().clone().requires_grad_(True)
            out = torch.ldexp(a, b)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if need_grad:
                _weighted_loss(out).backward()
                assert a.grad is not None
                res["grad_a"] = canon_tensor(a.grad)
            return res

        raise err_cls("INVALID_ARGUMENT", f"Unknown comp_scan_calc_ops fn: {fn}")

    def _comp_bitwise_layout_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn in ("gcd", "lcm", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "bitwise_right_shift"):
            a = _make_typed_tensor(payload["a"], make_tensor, err_cls)
            b = _make_typed_tensor(payload["b"], make_tensor, err_cls)
            op = getattr(torch, fn)
            out = op(a, b)
            if out.dtype == torch.bool:
                return {"shape": list(out.shape), "bool_values": [bool(v) for v in out.reshape(-1).tolist()]}
            return {"shape": list(out.shape), "int_values": [int(v) for v in out.reshape(-1).tolist()]}

        if fn == "bitwise_not":
            a = _make_typed_tensor(payload["a"], make_tensor, err_cls)
            out = torch.bitwise_not(a)
            if out.dtype == torch.bool:
                return {"shape": list(out.shape), "bool_values": [bool(v) for v in out.reshape(-1).tolist()]}
            return {"shape": list(out.shape), "int_values": [int(v) for v in out.reshape(-1).tolist()]}

        if fn in ("hstack", "vstack", "dstack", "column_stack"):
            ts = [make_tensor(s).to(torch.float32) for s in payload["tensors"]]
            out = getattr(torch, fn)(ts)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "tensor_split":
            x = make_tensor(payload["x"]).to(torch.float32)
            dim = validate_dim(int(payload.get("dim", 0)), x.ndim)
            spec = payload["indices_or_sections"]
            if isinstance(spec, int):
                if spec <= 0:
                    raise err_cls("INVALID_ARGUMENT", "tensor_split sections must be > 0")
                outs = torch.tensor_split(x, spec, dim=dim)
            else:
                outs = torch.tensor_split(x, [int(v) for v in spec], dim=dim)
            return {
                "shapes": [list(t.shape) for t in outs],
                "values": [canon_tensor(t) for t in outs],
            }

        if fn == "rot90":
            x = make_tensor(payload["x"]).to(torch.float32)
            k = int(payload.get("k", 1))
            dims = [int(d) for d in payload.get("dims", [0, 1])]
            if len(dims) != 2 or validate_dim(dims[0], x.ndim) == validate_dim(dims[1], x.ndim):
                raise err_cls("INVALID_ARGUMENT", "rot90 requires two distinct dims")
            out = torch.rot90(x, k=k, dims=dims)
            return {"shape": list(out.shape), "values": canon_tensor(out)}

        if fn == "broadcast_tensors":
            ts = [make_tensor(s).to(torch.float32) for s in payload["tensors"]]
            outs = torch.broadcast_tensors(*ts)
            return {
                "shapes": [list(t.shape) for t in outs],
                "values": [canon_tensor(t) for t in outs],
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown comp_bitwise_layout_ops fn: {fn}")

    def _comp_complex_linalg_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn in ("eig", "eigvals"):
            a = _make_typed_tensor(payload["a"], make_tensor, err_cls)
            if a.ndim < 2 or a.shape[-1] != a.shape[-2]:
                raise err_cls("SHAPE_MISMATCH", "eig requires square matrix with rank >= 2")
            if fn == "eigvals":
                w = torch.linalg.eigvals(a)
                return {"shape": list(w.shape), **_sorted_complex_pairs(w, canon_f32)}
            w, v = torch.linalg.eig(a)
            a_c = a.to(w.dtype)
            lhs = torch.matmul(a_c, v)
            rhs = v * w.unsqueeze(-2)
            residual = float((lhs - rhs).abs().max().item()) if a.numel() > 0 else 0.0
            return {
                "w_shape": list(w.shape),
                "v_shape": list(v.shape),
                "eigvals": _sorted_complex_pairs(w, canon_f32),
                "residual_ok": residual < 1e-3,
            }

        if fn == "complex_matmul":
            a = _make_complex_tensor(payload["a"], err_cls)
            b = _make_complex_tensor(payload["b"], err_cls)
            out = torch.matmul(a, b)
            return {"shape": list(out.shape), **_canon_complex(out, canon_f32)}

        if fn == "complex_cholesky":
            a = _make_complex_tensor(payload["a"], err_cls)
            upper = bool(payload.get("upper", False))
            out = torch.linalg.cholesky(a, upper=upper)
            return {"shape": list(out.shape), **_canon_complex(out, canon_f32)}

        if fn == "complex_solve":
            a = _make_complex_tensor(payload["a"], err_cls)
            b = _make_complex_tensor(payload["b"], err_cls)
            out = torch.linalg.solve(a, b)
            return {"shape": list(out.shape), **_canon_complex(out, canon_f32)}

        if fn == "complex_inv":
            a = _make_complex_tensor(payload["a"], err_cls)
            out = torch.linalg.inv(a)
            return {"shape": list(out.shape), **_canon_complex(out, canon_f32)}

        if fn == "complex_det_slogdet":
            a = _make_complex_tensor(payload["a"], err_cls)
            d = torch.linalg.det(a)
            sign, logabs = torch.linalg.slogdet(a)
            return {
                "det": _canon_complex(d, canon_f32),
                "sign": _canon_complex(sign, canon_f32),
                "logabsdet": canon_tensor(logabs),
            }

        if fn == "complex_qr":
            a = _make_complex_tensor(payload["a"], err_cls)
            q, r = torch.linalg.qr(a, mode="reduced")
            rec_err = float((torch.matmul(q, r) - a).abs().max().item())
            qh_q = torch.matmul(q.conj().transpose(-2, -1), q)
            eye = torch.eye(q.shape[-1], dtype=q.dtype).expand_as(qh_q)
            ortho_err = float((qh_q - eye).abs().max().item())
            return {
                "q_shape": list(q.shape),
                "r_shape": list(r.shape),
                "recon_ok": rec_err < 1e-3,
                "unitary_ok": ortho_err < 1e-3,
            }

        if fn == "complex_svd":
            a = _make_complex_tensor(payload["a"], err_cls)
            u, s, vh = torch.linalg.svd(a, full_matrices=False)
            rec = torch.matmul(u * s.to(u.dtype).unsqueeze(-2), vh)
            rec_err = float((rec - a).abs().max().item())
            return {
                "u_shape": list(u.shape),
                "s_shape": list(s.shape),
                "vh_shape": list(vh.shape),
                "singular_values": canon_tensor(s),
                "recon_ok": rec_err < 1e-3,
            }

        if fn == "complex_eigh":
            a = _make_complex_tensor(payload["a"], err_cls)
            w, v = torch.linalg.eigh(a)
            lhs = torch.matmul(a, v)
            rhs = v * w.to(v.dtype).unsqueeze(-2)
            rec_err = float((lhs - rhs).abs().max().item())
            return {
                "w_shape": list(w.shape),
                "v_shape": list(v.shape),
                "eigenvalues": canon_tensor(w),
                "recon_ok": rec_err < 1e-3,
            }

        if fn == "complex_pinv_norm":
            a = _make_complex_tensor(payload["a"], err_cls)
            pinv = torch.linalg.pinv(a)
            fnorm = torch.linalg.matrix_norm(a, ord="fro")
            cond_val = torch.linalg.cond(a)
            return {
                "pinv": _canon_complex(pinv, canon_f32),
                "fro_norm": canon_tensor(fnorm),
                "cond": canon_tensor(cond_val),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown comp_complex_linalg_ops fn: {fn}")

    def _comp_masked_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        x = make_tensor(payload["x"]).to(torch.float32)
        mask = make_tensor(payload["mask"]).to(torch.bool)
        if x.shape != mask.shape:
            try:
                torch.broadcast_shapes(x.shape, mask.shape)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        dim = validate_dim(int(payload.get("dim", -1)), x.ndim)
        keepdim = bool(payload.get("keepdim", False))
        need_grad = bool(payload.get("grad", False))
        if need_grad:
            x = x.detach().clone().requires_grad_(True)

        if fn in ("sum", "prod", "mean", "amax", "amin", "logsumexp"):
            out = getattr(torch.masked, fn)(x, dim=dim, keepdim=keepdim, mask=mask)
        elif fn in ("var", "std"):
            corr = int(payload.get("correction", 1))
            out = getattr(torch.masked, fn)(x, dim=dim, correction=corr, keepdim=keepdim, mask=mask)
        elif fn == "norm":
            ord_v = float(payload.get("ord", 2.0))
            out = torch.masked.norm(x, ord=ord_v, dim=dim, keepdim=keepdim, mask=mask)
        elif fn in ("softmax", "log_softmax", "softmin"):
            out = getattr(torch.masked, fn)(x, dim=dim, mask=mask)
        elif fn == "normalize":
            ord_v = float(payload.get("ord", 2.0))
            out = torch.masked.normalize(x, ord=ord_v, dim=dim, mask=mask)
        elif fn in ("cumsum", "cumprod"):
            out = getattr(torch.masked, fn)(x, dim=dim, mask=mask)
        elif fn == "masked_tensor_add_sum":
            y = make_tensor(payload["y"]).to(torch.float32)
            mask2 = make_tensor(payload["mask2"]).to(torch.bool)
            mt1 = torch.masked.masked_tensor(x, mask)
            mt2 = torch.masked.masked_tensor(y, mask2)
            out_mt = (mt1 + mt2).sum(dim=dim)
            return {
                "shape": list(out_mt.get_data().shape),
                "data": canon_tensor(out_mt.get_data()),
                "mask": [bool(v) for v in out_mt.get_mask().reshape(-1).tolist()],
            }
        else:
            raise err_cls("INVALID_ARGUMENT", f"Unknown comp_masked_ops fn: {fn}")

        if payload.get("check_nonfinite"):
            flat = out.detach().reshape(-1).tolist()
            return {
                "shape": list(out.shape),
                "is_nan": [math.isnan(v) for v in flat],
                "is_neg_inf": [math.isinf(v) and v < 0 for v in flat],
                "is_pos_inf": [math.isinf(v) and v > 0 for v in flat],
                "finite_values": [canon_f32(v) if math.isfinite(v) else 0.0 for v in flat],
            }

        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if need_grad:
            _weighted_loss(out).backward()
            assert x.grad is not None
            res["grad_x"] = canon_tensor(x.grad)
        return res

    return {
        "comp_special_ops": _comp_special_ops,
        "comp_windows_ops": _comp_windows_ops,
        "comp_distance_search_grid_ops": _comp_distance_search_grid_ops,
        "comp_scan_calc_ops": _comp_scan_calc_ops,
        "comp_bitwise_layout_ops": _comp_bitwise_layout_ops,
        "comp_complex_linalg_ops": _comp_complex_linalg_ops,
        "comp_masked_ops": _comp_masked_ops,
    }
