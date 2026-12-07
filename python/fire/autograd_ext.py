"""Wave 12 autograd controls (`detect_anomaly`, `enable_grad`, `set_grad_enabled`), `gradcheck`/`gradgradcheck`, and `fire.autograd.functional`."""

from __future__ import annotations

from ctypes import c_int32
import functools
import math
import sys
from types import ModuleType
from typing import Any, Callable, Sequence

from . import _ffi, autograd_fn, factories, memory, ops
from ._func_helpers import FLOAT_DTYPES, basis_tensor
from .tensor import Tensor, ones_like, randn, zeros, zeros_like

_SIGS_READY: bool = False


def _lib() -> Any:
    global _SIGS_READY
    lib = _ffi.get_lib()
    if not _SIGS_READY:
        for name, args, res in (
            ("fire_autograd_set_detect_anomaly", [c_int32, c_int32], c_int32),
            ("fire_autograd_is_anomaly_enabled", [], c_int32),
            ("fire_autograd_is_anomaly_check_nan_enabled", [], c_int32),
            ("fire_autograd_set_grad_enabled", [c_int32], c_int32),
        ):
            fn = getattr(lib, name)
            if fn.argtypes is None: fn.argtypes, fn.restype = args, res
        _SIGS_READY = True
    return lib


# Autograd anomaly detection & grad-mode context managers / decorators

def is_anomaly_enabled() -> bool:
    """Returns `True` if thread-local autograd anomaly detection is enabled."""
    return bool(_ffi.check_nonneg(_lib().fire_autograd_is_anomaly_enabled()))

def is_anomaly_check_nan_enabled() -> bool:
    """Returns `True` if NaN anomaly checking is enabled while anomaly detection is active."""
    return bool(_ffi.check_nonneg(_lib().fire_autograd_is_anomaly_check_nan_enabled()))

def _set_anomaly(mode: bool, check_nan: bool) -> None:
    _ffi.check_status(_lib().fire_autograd_set_detect_anomaly(int(bool(mode)), int(bool(check_nan))))

def _wrap_ctx(factory: Callable[[], Any], fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        with factory(): return fn(*args, **kwargs)
    return _wrapped


class detect_anomaly:
    """Context manager and decorator enabling autograd anomaly detection (`torch.autograd.detect_anomaly`)."""

    def __init__(self, check_nan: bool = True) -> None:
        self.check_nan, self._prev_mode, self._prev_nan = bool(check_nan), False, True

    def __enter__(self) -> None:
        self._prev_mode, self._prev_nan = is_anomaly_enabled(), is_anomaly_check_nan_enabled()
        _set_anomaly(True, self.check_nan)

    def __exit__(self, *args: Any) -> None: _set_anomaly(self._prev_mode, self._prev_nan)
    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]: return _wrap_ctx(lambda: detect_anomaly(self.check_nan), fn)


class set_detect_anomaly:
    """Function, context manager, and decorator setting anomaly detection (`torch.autograd.set_detect_anomaly`)."""

    def __init__(self, mode: bool, check_nan: bool = True) -> None:
        self.mode, self.check_nan, self._exited = bool(mode), bool(check_nan), False
        self._prev_mode, self._prev_nan = is_anomaly_enabled(), is_anomaly_check_nan_enabled()
        _set_anomaly(self.mode, self.check_nan)

    def __enter__(self) -> None:
        if self._exited:
            self._prev_mode, self._prev_nan = is_anomaly_enabled(), is_anomaly_check_nan_enabled()
            _set_anomaly(self.mode, self.check_nan)
            self._exited = False

    def __exit__(self, *args: Any) -> None:
        _set_anomaly(self._prev_mode, self._prev_nan)
        self._exited = True

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        self.__exit__()
        return _wrap_ctx(lambda: set_detect_anomaly(self.mode, self.check_nan), fn)


class no_grad:
    """Context manager and decorator disabling gradient calculation (`torch.no_grad`)."""

    def __init__(self) -> None: self._prev: int = 1
    def __enter__(self) -> None: self._prev = _ffi.check_nonneg(_lib().fire_autograd_set_grad_enabled(0))
    def __exit__(self, *args: Any) -> None: _ffi.check_nonneg(_lib().fire_autograd_set_grad_enabled(self._prev))
    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]: return _wrap_ctx(no_grad, fn)


class enable_grad:
    """Context manager and decorator enabling gradient calculation (`torch.enable_grad`)."""

    def __init__(self) -> None: self._prev: bool = True
    def __enter__(self) -> None: self._prev = bool(_ffi.check_nonneg(_lib().fire_autograd_set_grad_enabled(1)))
    def __exit__(self, *args: Any) -> None: _ffi.check_nonneg(_lib().fire_autograd_set_grad_enabled(int(self._prev)))
    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]: return _wrap_ctx(enable_grad, fn)


class set_grad_enabled:
    """Function, context manager, and decorator setting grad recording (`torch.set_grad_enabled`)."""

    def __init__(self, mode: bool) -> None:
        self.mode, self._exited = bool(mode), False
        self._prev: bool = bool(_ffi.check_nonneg(_lib().fire_autograd_set_grad_enabled(int(self.mode))))

    def __enter__(self) -> None:
        if self._exited:
            self._prev = bool(_ffi.check_nonneg(_lib().fire_autograd_set_grad_enabled(int(self.mode))))
            self._exited = False

    def __exit__(self, *args: Any) -> None:
        _ffi.check_nonneg(_lib().fire_autograd_set_grad_enabled(int(self._prev)))
        self._exited = True

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        self.__exit__()
        return _wrap_ctx(lambda: set_grad_enabled(self.mode), fn)


# Numerical `gradcheck` & 2nd-order `gradgradcheck`

def _flat_f64(t: Tensor) -> list[float]:
    if t.numel == 0: return []
    c = t.detach()
    if c.device != "cpu" or c.dtype != "f64": c = c.to(device="cpu", dtype="f64")
    return [float(v) for v in factories.tensor_flat_values(c)]

def _normalize_seq(obj: Any) -> tuple[Any, ...]:
    return (obj,) if isinstance(obj, Tensor) else (tuple(obj) if isinstance(obj, (tuple, list)) else (obj,))

def _clone_leaf_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(a.detach().requires_grad_(True) if (isinstance(a, Tensor) and a.requires_grad) else a for a in args)


def gradcheck(
    func: Callable[..., Any], inputs: Tensor | Sequence[Any], eps: float = 1e-6, atol: float = 1e-5,
    rtol: float = 1e-3, raise_exception: bool = True, nondet_tol: float = 0.0, check_undefined_grad: bool = True,
) -> bool:
    """Checks 1st-order analytical gradients against central finite differences (`torch.autograd.gradcheck`)."""
    _ = check_undefined_grad
    eps_f, atol_f, rtol_f, nd_tol = float(eps), float(atol), float(rtol), float(nondet_tol)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise _ffi.FireError(f"gradcheck eps must be finite and > 0, got {eps}", code="INVALID_ARGUMENT")
    in_tup = _normalize_seq(inputs)
    fresh_in = _clone_leaf_args(in_tup)
    diff_pos = [i for i, a in enumerate(fresh_in) if isinstance(a, Tensor) and a.requires_grad]
    diff_ins = [fresh_in[i] for i in diff_pos]
    if not diff_ins: return True
    out_seq = _normalize_seq(func(*fresh_in))
    float_out_pos = [i for i, o in enumerate(out_seq) if isinstance(o, Tensor) and o.dtype in FLOAT_DTYPES]
    float_outs = [out_seq[i] for i in float_out_pos]
    if not float_outs: return True

    total_in = sum(x.numel for x in diff_ins)
    analytical: list[list[float]] = []
    for out_t in float_outs:
        for r in range(out_t.numel):
            if not out_t.requires_grad:
                analytical.append([0.0] * total_in)
            else:
                ct = basis_tensor(out_t.shape, r, out_t.dtype, out_t.device)
                gs = autograd_fn.grad([out_t], diff_ins, grad_outputs=[ct], retain_graph=True, create_graph=False, allow_unused=True)
                row: list[float] = []
                for g, inp in zip(gs, diff_ins): row.extend([0.0] * inp.numel if g is None else _flat_f64(g))
                analytical.append(row)

    total_out = len(analytical)
    numerical: list[list[float]] = [[0.0] * total_in for _ in range(total_out)]
    col = 0
    for pos in diff_pos:
        orig_t: Tensor = in_tup[pos]
        for j in range(orig_t.numel):
            with memory.no_grad():
                delta = basis_tensor(orig_t.shape, j, orig_t.dtype, orig_t.device) * eps_f
                t_pos, t_neg = (orig_t.detach() + delta).detach(), (orig_t.detach() - delta).detach()
            t_pos.requires_grad_(True)
            t_neg.requires_grad_(True)
            pos_args, neg_args = list(_clone_leaf_args(in_tup)), list(_clone_leaf_args(in_tup))
            pos_args[pos], neg_args[pos] = t_pos, t_neg
            y_pos, y_neg = _normalize_seq(func(*pos_args)), _normalize_seq(func(*neg_args))
            row_idx = 0
            for opos in float_out_pos:
                vp, vn = _flat_f64(y_pos[opos]), _flat_f64(y_neg[opos])
                if len(vp) != len(vn):
                    msg = f"gradcheck: output {opos} numel changed under perturbation ({len(vp)} vs {len(vn)})"
                    if raise_exception: raise _ffi.FireError(msg, code="SHAPE_MISMATCH")
                    return False
                for a_p, a_n in zip(vp, vn):
                    numerical[row_idx][col] = (a_p - a_n) / (2.0 * eps_f)
                    row_idx += 1
            col += 1

    for r in range(total_out):
        for c in range(total_in):
            a_v, n_v = analytical[r][c], numerical[r][c]
            tol = atol_f + rtol_f * abs(n_v) + nd_tol
            if not (math.isfinite(a_v) and math.isfinite(n_v)) or abs(a_v - n_v) > tol:
                msg = f"Jacobian mismatch at ({r}, {c}): analytical={a_v:.8g}, numerical={n_v:.8g}, tol={tol:.8g}"
                if raise_exception: raise _ffi.FireError(msg, code="INVALID_ARGUMENT")
                return False
    return True


def gradgradcheck(
    func: Callable[..., Any], inputs: Tensor | Sequence[Any], grad_outputs: Tensor | Sequence[Tensor | None] | None = None,
    eps: float = 1e-6, atol: float = 1e-5, rtol: float = 1e-3, nondet_tol: float = 0.0,
    check_undefined_grad: bool = True, raise_exception: bool = True,
) -> bool:
    """Checks 2nd-order analytical gradients using `create_graph=True` + finite differences (`torch.autograd.gradgradcheck`)."""
    in_tup = _normalize_seq(inputs)
    out_seq = _normalize_seq(func(*_clone_leaf_args(in_tup)))
    if grad_outputs is None:
        gos: list[Tensor | None] = []
        for idx, o in enumerate(out_seq):
            if isinstance(o, Tensor) and o.dtype in FLOAT_DTYPES and o.requires_grad:
                with memory.no_grad(): g = randn(o.shape, seed=104729 + idx, device=o.device).to(dtype=o.dtype)
                gos.append(g.requires_grad_(True))
            else:
                gos.append(None)
        go_tup: tuple[Any, ...] = tuple(gos)
    else:
        go_tup = _normalize_seq(grad_outputs)
        if len(go_tup) != len(out_seq): raise _ffi.FireError(f"gradgradcheck: grad_outputs length ({len(go_tup)}) != outputs ({len(out_seq)})", code="INVALID_ARGUMENT")
    n_in = len(in_tup)

    def _first_order_fn(*all_args: Any) -> tuple[Tensor, ...]:
        cur_in, cur_go = all_args[:n_in], all_args[n_in:]
        outs = _normalize_seq(func(*cur_in))
        cur_diff = [t for t in cur_in if isinstance(t, Tensor) and t.requires_grad]
        pairs = [(o, g) for o, g in zip(outs, cur_go) if isinstance(o, Tensor) and o.requires_grad and isinstance(g, Tensor)]
        if not cur_diff or not pairs: return tuple(zeros_like(t) for t in cur_diff)
        gs = autograd_fn.grad([o for o, _ in pairs], cur_diff, grad_outputs=[g for _, g in pairs], create_graph=True, retain_graph=True, allow_unused=True)
        return tuple(zeros_like(t) if g is None else g for g, t in zip(gs, cur_diff))

    return gradcheck(_first_order_fn, (*in_tup, *go_tup), eps=eps, atol=atol, rtol=rtol, raise_exception=raise_exception, nondet_tol=nondet_tol, check_undefined_grad=check_undefined_grad)


# `fire.autograd.functional`: `vjp`, `jvp`, `jacobian`, `hessian`, `vhp`, `hvp`

def _as_tensor_tuple(x: Any, op: str) -> tuple[tuple[Tensor, ...], bool]:
    if isinstance(x, Tensor): return ((x,), True)
    if isinstance(x, (tuple, list)) and all(isinstance(t, Tensor) for t in x): return (tuple(x), False)
    raise _ffi.FireError(f"{op}: expected Tensor or tuple of Tensors, got {type(x).__name__}", code="INVALID_ARGUMENT")

def _prep_inputs(ins: tuple[Tensor, ...], create_graph: bool) -> tuple[Tensor, ...]:
    return tuple(t if (create_graph and t.requires_grad) else t.detach().requires_grad_(True) for t in ins)

def _resolve_v(v: Any, ref: tuple[Tensor, ...], op: str) -> tuple[Tensor, ...]:
    if v is None:
        if len(ref) == 1 and ref[0].numel == 1: return (ones_like(ref[0]),)
        raise _ffi.FireError(f"{op}: 'v' can only be None when target is a single scalar Tensor", code="INVALID_ARGUMENT")
    v_tup, _ = _as_tensor_tuple(v, op)
    if len(v_tup) != len(ref): raise _ffi.FireError(f"{op}: 'v' length ({len(v_tup)}) != expected ({len(ref)})", code="INVALID_ARGUMENT")
    for i, (vt, rt) in enumerate(zip(v_tup, ref)):
        if vt.shape != rt.shape: raise _ffi.FireError(f"{op}: v[{i}] shape {vt.shape} != expected {rt.shape}", code="SHAPE_MISMATCH")
    return v_tup

def _maybe_detach(t: Tensor, create_graph: bool) -> Tensor: return t if create_graph else t.detach()

def _scalar_1st_grads(func: Callable[..., Any], xs: tuple[Tensor, ...], strict: bool, op: str) -> tuple[Tensor, tuple[Tensor | None, ...]]:
    out_tup, _ = _as_tensor_tuple(func(*xs), op)
    if len(out_tup) != 1 or out_tup[0].numel != 1: raise _ffi.FireError(f"{op} expects func to return a single scalar Tensor", code="INVALID_ARGUMENT")
    out = out_tup[0]
    if not out.requires_grad:
        if strict: raise _ffi.FireError(f"{op}(strict=True): output does not require grad", code="INVALID_ARGUMENT")
        return (out, tuple(None for _ in xs))
    raw = autograd_fn.grad([out], xs, grad_outputs=[ones_like(out)], create_graph=True, retain_graph=True, allow_unused=True)
    if strict and any(g is None for g in raw): raise _ffi.FireError(f"{op}(strict=True): output is independent of input", code="INVALID_ARGUMENT")
    return (out, raw)


def vjp(func: Callable[..., Any], inputs: Tensor | Sequence[Tensor], v: Tensor | Sequence[Tensor] | None = None, create_graph: bool = False, strict: bool = False) -> tuple[Any, Any]:
    """Computes vector-Jacobian product `(outputs, vjp)` (`torch.autograd.functional.vjp`)."""
    in_tup, in_single = _as_tensor_tuple(inputs, "vjp")
    with enable_grad():
        leaf_ins = _prep_inputs(in_tup, create_graph)
        out_tup, out_single = _as_tensor_tuple(func(*leaf_ins), "vjp")
        v_tup = _resolve_v(v, out_tup, "vjp")
        if strict and any(not o.requires_grad for o in out_tup): raise _ffi.FireError("vjp(strict=True): output does not require grad", code="INVALID_ARGUMENT")
        active = [(o, vt) for o, vt in zip(out_tup, v_tup) if o.requires_grad]
        if not active:
            grads = [zeros_like(x) for x in leaf_ins]
        else:
            raw = autograd_fn.grad([o for o, _ in active], leaf_ins, grad_outputs=[vt for _, vt in active], retain_graph=create_graph, create_graph=create_graph, allow_unused=True)
            if strict and any(g is None for g in raw): raise _ffi.FireError("vjp(strict=True): output is independent of input", code="INVALID_ARGUMENT")
            grads = [zeros_like(x) if g is None else _maybe_detach(g, create_graph) for g, x in zip(raw, leaf_ins)]
        outs_final = tuple(_maybe_detach(o, create_graph) for o in out_tup)
    return (outs_final[0] if out_single else outs_final, grads[0] if in_single else tuple(grads))


def jvp(func: Callable[..., Any], inputs: Tensor | Sequence[Tensor], v: Tensor | Sequence[Tensor] | None = None, create_graph: bool = False, strict: bool = False) -> tuple[Any, Any]:
    """Computes Jacobian-vector product `(outputs, jvp)` (`torch.autograd.functional.jvp`)."""
    in_tup, _ = _as_tensor_tuple(inputs, "jvp")
    v_tup = _resolve_v(v, in_tup, "jvp")
    with enable_grad():
        leaf_ins = _prep_inputs(in_tup, create_graph)
        out_tup, out_single = _as_tensor_tuple(func(*leaf_ins), "jvp")
        if strict and any(not o.requires_grad for o in out_tup): raise _ffi.FireError("jvp(strict=True): output does not require grad", code="INVALID_ARGUMENT")
        active_idx = [i for i, o in enumerate(out_tup) if o.requires_grad]
        jvp_list: list[Tensor] = [zeros_like(o) for o in out_tup]
        if active_idx:
            active_outs = [out_tup[i] for i in active_idx]
            active_us = [zeros_like(o).requires_grad_(True) for o in active_outs]
            vjp_u = autograd_fn.grad(active_outs, leaf_ins, grad_outputs=active_us, create_graph=True, retain_graph=True, allow_unused=True)
            if strict and any(g is None for g in vjp_u): raise _ffi.FireError("jvp(strict=True): output is independent of input", code="INVALID_ARGUMENT")
            g_pairs = [(g, vt) for g, vt in zip(vjp_u, v_tup) if g is not None and g.requires_grad]
            if g_pairs:
                raw_j = autograd_fn.grad([g for g, _ in g_pairs], active_us, grad_outputs=[vt for _, vt in g_pairs], create_graph=create_graph, retain_graph=create_graph, allow_unused=True)
                if strict and any(j is None for j in raw_j): raise _ffi.FireError("jvp(strict=True): output is independent of input", code="INVALID_ARGUMENT")
                for i, j in zip(active_idx, raw_j):
                    if j is not None: jvp_list[i] = _maybe_detach(j, create_graph)
        outs_final = tuple(_maybe_detach(o, create_graph) for o in out_tup)
    return (outs_final[0] if out_single else outs_final, jvp_list[0] if out_single else tuple(jvp_list))


def jacobian(func: Callable[..., Any], inputs: Tensor | Sequence[Tensor], create_graph: bool = False, strict: bool = False, vectorize: bool = False, strategy: str = "reverse-mode") -> Any:
    """Computes exact Jacobian of `func` at `inputs` (`torch.autograd.functional.jacobian`)."""
    _ = vectorize
    if strategy not in ("reverse-mode", "forward-mode"):
        raise _ffi.FireError(f"jacobian strategy must be 'reverse-mode' or 'forward-mode', got '{strategy}'", code="INVALID_ARGUMENT")
    in_tup, in_single = _as_tensor_tuple(inputs, "jacobian")
    with enable_grad():
        leaf_ins = _prep_inputs(in_tup, create_graph)
        out_tup, out_single = _as_tensor_tuple(func(*leaf_ins), "jacobian")
        jacs: list[tuple[Tensor, ...]] = []
        if strategy == "forward-mode":
            per_out: list[list[Tensor]] = [[] for _ in out_tup]
            for j_idx, inp in enumerate(in_tup):
                cols: list[list[Tensor]] = [[] for _ in out_tup]
                for c in range(inp.numel):
                    vs = tuple(basis_tensor(t.shape, c, t.dtype, t.device) if k == j_idx else zeros_like(t) for k, t in enumerate(in_tup))
                    _, j_out = jvp(func, in_tup, v=vs, create_graph=create_graph, strict=strict)
                    for i_idx, jt in enumerate((j_out,) if out_single else j_out): cols[i_idx].append(jt)
                for i_idx, out_t in enumerate(out_tup):
                    tsh = out_t.shape + inp.shape
                    per_out[i_idx].append(zeros(tsh, dtype=out_t.dtype, device=out_t.device) if inp.numel == 0 else _maybe_detach(ops.stack(cols[i_idx], dim=out_t.ndim).reshape(tsh), create_graph))
            jacs = [tuple(row) for row in per_out]
        else:
            for out_t in out_tup:
                if out_t.numel == 0 or not out_t.requires_grad:
                    if out_t.numel > 0 and strict: raise _ffi.FireError("jacobian(strict=True): output does not require grad", code="INVALID_ARGUMENT")
                    jacs.append(tuple(zeros(out_t.shape + x.shape, dtype=x.dtype, device=x.device) for x in leaf_ins))
                    continue
                rows_per_in: list[list[Tensor]] = [[] for _ in leaf_ins]
                used = [False] * len(leaf_ins)
                for r in range(out_t.numel):
                    ct = basis_tensor(out_t.shape, r, out_t.dtype, out_t.device)
                    gs = autograd_fn.grad([out_t], leaf_ins, grad_outputs=[ct], retain_graph=True, create_graph=create_graph, allow_unused=True)
                    for j_idx, (g, x) in enumerate(zip(gs, leaf_ins)):
                        if g is not None: used[j_idx] = True
                        rows_per_in[j_idx].append(zeros_like(x) if g is None else _maybe_detach(g, create_graph))
                if strict and not all(used): raise _ffi.FireError("jacobian(strict=True): output is independent of input", code="INVALID_ARGUMENT")
                jacs.append(tuple(_maybe_detach(rows_per_in[j][0] if out_t.ndim == 0 else ops.stack(rows_per_in[j], dim=0).reshape(out_t.shape + x.shape), create_graph) for j, x in enumerate(leaf_ins)))
    if out_single: return jacs[0][0] if in_single else jacs[0]
    return tuple(row[0] for row in jacs) if in_single else tuple(jacs)


def hessian(func: Callable[..., Any], inputs: Tensor | Sequence[Tensor], create_graph: bool = False, strict: bool = False, vectorize: bool = False, outer_jacobian_strategy: str = "reverse-mode") -> Any:
    """Computes exact Hessian of scalar-valued `func` at `inputs` (`torch.autograd.functional.hessian`)."""
    in_tup, in_single = _as_tensor_tuple(inputs, "hessian")

    def _grad_fn(*xs: Tensor) -> Any:
        with enable_grad():
            _, raw = _scalar_1st_grads(func, xs, strict, "hessian")
            gs_t = tuple(zeros_like(x) if g is None else g for g, x in zip(raw, xs))
            return gs_t[0] if in_single else gs_t

    with enable_grad():
        return jacobian(_grad_fn, in_tup[0] if in_single else in_tup, create_graph=create_graph, strict=strict, vectorize=vectorize, strategy=outer_jacobian_strategy)


def _hv_product(func: Callable[..., Any], inputs: Tensor | Sequence[Tensor], v: Tensor | Sequence[Tensor] | None, create_graph: bool, strict: bool, op_name: str) -> tuple[Tensor, Any]:
    in_tup, in_single = _as_tensor_tuple(inputs, op_name)
    v_tup = _resolve_v(v, in_tup, op_name)
    with enable_grad():
        leaf_ins = _prep_inputs(in_tup, create_graph)
        out, grads = _scalar_1st_grads(func, leaf_ins, strict, op_name)
        active = [(g, vt) for g, vt in zip(grads, v_tup) if g is not None and g.requires_grad]
        if not active:
            if strict: raise _ffi.FireError(f"{op_name}(strict=True): 1st derivative is independent of input", code="INVALID_ARGUMENT")
            res = [zeros_like(x) for x in leaf_ins]
        else:
            raw_hv = autograd_fn.grad([g for g, _ in active], leaf_ins, grad_outputs=[vt for _, vt in active], create_graph=create_graph, retain_graph=create_graph, allow_unused=True)
            if strict and any(h is None for h in raw_hv): raise _ffi.FireError(f"{op_name}(strict=True): Hessian is independent of input", code="INVALID_ARGUMENT")
            res = [zeros_like(x) if h is None else _maybe_detach(h, create_graph) for h, x in zip(raw_hv, leaf_ins)]
        out_final = _maybe_detach(out, create_graph)
    return (out_final, res[0] if in_single else tuple(res))

def vhp(func: Callable[..., Any], inputs: Tensor | Sequence[Tensor], v: Tensor | Sequence[Tensor] | None = None, create_graph: bool = False, strict: bool = False) -> tuple[Tensor, Any]:
    """Computes vector-Hessian product `(func_output, v^T H)` (`torch.autograd.functional.vhp`)."""
    return _hv_product(func, inputs, v, create_graph, strict, "vhp")

def hvp(func: Callable[..., Any], inputs: Tensor | Sequence[Tensor], v: Tensor | Sequence[Tensor] | None = None, create_graph: bool = False, strict: bool = False) -> tuple[Tensor, Any]:
    """Computes Hessian-vector product `(func_output, H v)` (`torch.autograd.functional.hvp`)."""
    return _hv_product(func, inputs, v, create_graph, strict, "hvp")


def _build_autograd_modules() -> tuple[ModuleType, ModuleType]:
    from . import forward_ad as _forward_ad

    func_mod = sys.modules.get("fire.autograd.functional") or ModuleType("fire.autograd.functional")
    for k, val in (("vjp", vjp), ("jvp", jvp), ("jacobian", jacobian), ("hessian", hessian), ("vhp", vhp), ("hvp", hvp)): setattr(func_mod, k, val)
    func_mod.__all__ = ["vjp", "jvp", "jacobian", "hessian", "vhp", "hvp"]  # type: ignore[attr-defined]
    sys.modules["fire.autograd.functional"] = func_mod
    sys.modules["fire.autograd.forward_ad"] = _forward_ad
    ag_mod = sys.modules.get("fire.autograd") or ModuleType("fire.autograd")
    ag_mod.__path__ = []  # type: ignore[attr-defined]
    exports = (
        ("Function", autograd_fn.Function), ("FunctionCtx", autograd_fn.FunctionCtx), ("RemovableHandle", autograd_fn.RemovableHandle),
        ("grad", autograd_fn.grad), ("gradcheck", gradcheck), ("gradgradcheck", gradgradcheck),
        ("no_grad", no_grad), ("enable_grad", enable_grad), ("set_grad_enabled", set_grad_enabled),
        ("is_grad_enabled", memory.is_grad_enabled), ("inference_mode", ops.inference_mode), ("is_inference_mode", ops.is_inference_mode),
        ("detect_anomaly", detect_anomaly), ("set_detect_anomaly", set_detect_anomaly),
        ("is_anomaly_enabled", is_anomaly_enabled), ("is_anomaly_check_nan_enabled", is_anomaly_check_nan_enabled),
        ("functional", func_mod), ("forward_ad", _forward_ad),
    )
    for k, val in exports: setattr(ag_mod, k, val)
    ag_mod.__all__ = [k for k, _ in exports]  # type: ignore[attr-defined]
    sys.modules["fire.autograd"] = ag_mod
    return (ag_mod, func_mod)


autograd, functional = _build_autograd_modules()

__all__ = [
    "detect_anomaly", "set_detect_anomaly", "is_anomaly_enabled", "is_anomaly_check_nan_enabled",
    "no_grad", "enable_grad", "set_grad_enabled", "gradcheck", "gradgradcheck",
    "vjp", "jvp", "jacobian", "hessian", "vhp", "hvp", "autograd", "functional",
]
