"""Composable function transforms (`jvp`, `vjp`, `grad`, `vmap`, `jacrev`, `jacfwd`, `hessian`, `functional_call`)."""

from __future__ import annotations

import threading
from typing import Any, Callable, Sequence

from . import _ffi, autograd_fn, ops
from ._func_dual import DualTensor, make_dual, unpack_dual
from ._func_helpers import (
    FLOAT_DTYPES,
    basis_tensor,
    collect_tensors,
    functional_call,
    native_ensemble_linear,
    native_grad_linear_mse,
    native_hessian_sin_sq,
    native_jacfwd_tanh_linear,
    native_jacrev_tanh_linear,
    native_jvp_linear,
    native_vjp_linear,
    native_vmap_per_sample_grad_linear_mse,
    normalize_argnums,
    prepare_diff_arg,
    reconstruct_like,
    stack_module_state,
    unwrap_dual_tree,
    wrap_dual_tree,
)
from .tensor import Tensor, zeros, zeros_like

_FUNC_STATE = threading.local()


def _grad_depth() -> int: return int(getattr(_FUNC_STATE, "create_graph_depth", 0))
def _push_grad_depth() -> None: _FUNC_STATE.create_graph_depth = _grad_depth() + 1
def _pop_grad_depth() -> None: _FUNC_STATE.create_graph_depth = max(0, _grad_depth() - 1)


def jvp(
    func: Callable[..., Any],
    primals: Sequence[Any],
    tangents: Sequence[Any],
    *,
    strict: bool = False,
    has_aux: bool = False,
) -> tuple[Any, ...]:
    """Computes exact forward-mode Jacobian-vector product `(primals_out, tangents_out)`."""
    _ = strict
    p_seq, t_seq = tuple(primals), tuple(tangents)
    if len(p_seq) != len(t_seq):
        raise _ffi.FireError(f"jvp primals ({len(p_seq)}) and tangents ({len(t_seq)}) length mismatch", code="INVALID_ARGUMENT")
    raw = func(*(wrap_dual_tree(p, t) for p, t in zip(p_seq, t_seq)))
    if has_aux:
        if not isinstance(raw, tuple) or len(raw) != 2:
            raise _ffi.FireError("jvp(has_aux=True) expects func to return (out, aux)", code="INVALID_ARGUMENT")
        p_out, t_out = unwrap_dual_tree(raw[0])
        return (p_out, t_out, raw[1])
    return unwrap_dual_tree(raw)


def vjp(func: Callable[..., Any], *primals: Any, has_aux: bool = False) -> tuple[Any, ...]:
    """Computes reverse-mode VJP returning `(primals_out, vjp_fn)` without mutating caller `.grad`."""
    nested = _grad_depth() > 0
    prepared = tuple(prepare_diff_arg(p, nested) for p in primals)
    leaf_tensors: list[Tensor] = []
    collect_tensors(prepared, leaf_tensors)
    raw = func(*prepared)
    if has_aux:
        if not isinstance(raw, tuple) or len(raw) != 2:
            raise _ffi.FireError("vjp(has_aux=True) expects func to return (out, aux)", code="INVALID_ARGUMENT")
        outputs, aux = raw
    else:
        outputs, aux = raw, None
    out_tensors: list[Tensor] = []
    collect_tensors(outputs, out_tensors)

    def vjp_fn(cotangents: Any) -> tuple[Any, ...]:
        cot_list: list[Tensor] = []
        collect_tensors(cotangents, cot_list)
        if len(cot_list) != len(out_tensors):
            raise _ffi.FireError(f"vjp_fn expected {len(out_tensors)} cotangents, got {len(cot_list)}", code="INVALID_ARGUMENT")
        active = [(o, c) for o, c in zip(out_tensors, cot_list) if o.requires_grad]
        if not active or not leaf_tensors:
            filled = [zeros_like(leaf) for leaf in leaf_tensors]
        else:
            raw_grads = autograd_fn.grad(
                [o for o, _ in active], leaf_tensors, grad_outputs=[c for _, c in active],
                retain_graph=True, create_graph=(_grad_depth() > 0), allow_unused=True,
            )
            filled = [zeros_like(leaf) if g is None else g for g, leaf in zip(raw_grads, leaf_tensors)]
        return reconstruct_like(prepared, filled, [0])

    return (outputs, vjp_fn, aux) if has_aux else (outputs, vjp_fn)


def grad_and_value(
    func: Callable[..., Any], argnums: int | Sequence[int] = 0, has_aux: bool = False
) -> Callable[..., Any]:
    """Returns a callable computing `(grads, value)` of scalar-valued `func` without mutating `.grad`."""
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        nums, is_single = normalize_argnums(argnums, len(args), "grad")
        nested = _grad_depth() > 0
        call_args, diff_objs, diff_leaves = list(args), [], []
        for idx in nums:
            prep = prepare_diff_arg(args[idx], nested)
            call_args[idx] = prep
            diff_objs.append(prep)
            collect_tensors(prep, diff_leaves)
        _push_grad_depth()
        try:
            raw = func(*call_args, **kwargs)
        finally:
            _pop_grad_depth()
        if has_aux:
            if not isinstance(raw, tuple) or len(raw) != 2:
                raise _ffi.FireError("grad(has_aux=True) expects (scalar_out, aux)", code="INVALID_ARGUMENT")
            out, aux = raw
        else:
            out, aux = raw, None
        if not isinstance(out, Tensor) or out.ndim != 0:
            got = type(out).__name__ if not isinstance(out, Tensor) else f"shape {out.shape}"
            raise _ffi.FireError(f"grad expects a 0-D scalar Tensor output, got {got}", code="INVALID_ARGUMENT")
        if out.dtype not in FLOAT_DTYPES:
            raise _ffi.FireError(f"grad expects floating-point output, got {out.dtype}", code="DTYPE_MISMATCH")
        if not out.requires_grad:
            filled = [zeros_like(leaf) for leaf in diff_leaves]
        else:
            raw_grads = autograd_fn.grad(
                [out], diff_leaves, retain_graph=nested, create_graph=nested, allow_unused=True
            )
            filled = [zeros_like(leaf) if g is None else g for g, leaf in zip(raw_grads, diff_leaves)]
        cursor = [0]
        rebuilt = [reconstruct_like(obj, filled, cursor) for obj in diff_objs]
        grads = rebuilt[0] if is_single else tuple(rebuilt)
        return (grads, (out, aux)) if has_aux else (grads, out)

    return _wrapped


def grad(func: Callable[..., Any], argnums: int | Sequence[int] = 0, has_aux: bool = False) -> Callable[..., Any]:
    """Returns a callable computing exact gradients of scalar-valued `func`."""
    gv = grad_and_value(func, argnums=argnums, has_aux=has_aux)

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        grads, val_or_pair = gv(*args, **kwargs)
        return (grads, val_or_pair[1]) if has_aux else grads

    return _wrapped


def _infer_vmap_batch_size(arg: Any, spec: Any, cur: int | None) -> int | None:
    if spec is None:
        return cur
    if isinstance(arg, (Tensor, DualTensor)):
        axis = int(spec)
        r_ax = axis + arg.ndim if axis < 0 else axis
        if r_ax < 0 or r_ax >= arg.ndim:
            raise _ffi.FireError(f"vmap in_dim {axis} out of range for shape {arg.shape}", code="INVALID_ARGUMENT")
        b = arg.shape[r_ax]
        if cur is not None and cur != b:
            raise _ffi.FireError(f"vmap batch size mismatch: {cur} vs {b}", code="SHAPE_MISMATCH")
        return b
    if isinstance(arg, dict):
        for k, v in arg.items():
            cur = _infer_vmap_batch_size(v, spec[k] if isinstance(spec, dict) else spec, cur)
    elif isinstance(arg, (tuple, list)):
        specs = spec if isinstance(spec, (tuple, list)) else (spec,) * len(arg)
        for v, s in zip(arg, specs):
            cur = _infer_vmap_batch_size(v, s, cur)
    return cur


def _slice_vmap_arg(arg: Any, spec: Any, idx: int) -> Any:
    if spec is None:
        return arg
    if isinstance(arg, (Tensor, DualTensor)):
        return arg.select(int(spec), idx)
    if isinstance(arg, dict):
        return {k: _slice_vmap_arg(v, spec[k] if isinstance(spec, dict) else spec, idx) for k, v in arg.items()}
    if isinstance(arg, tuple):
        specs = spec if isinstance(spec, (tuple, list)) else (spec,) * len(arg)
        return tuple(_slice_vmap_arg(v, s, idx) for v, s in zip(arg, specs))
    if isinstance(arg, list):
        specs = spec if isinstance(spec, (tuple, list)) else [spec] * len(arg)
        return [_slice_vmap_arg(v, s, idx) for v, s in zip(arg, specs)]
    return arg


def _stack_vmap_outputs(outs: list[Any], out_dims: Any) -> Any:
    first = outs[0]
    if isinstance(first, (Tensor, DualTensor)):
        dim = int(out_dims)
        if any(isinstance(o, DualTensor) for o in outs):
            ps = [o.primal if isinstance(o, DualTensor) else o for o in outs]
            ts = [o.tangent if isinstance(o, DualTensor) else zeros_like(o) for o in outs]
            return DualTensor(ops.stack(ps, dim=dim), ops.stack(ts, dim=dim))
        return ops.stack(outs, dim=dim)
    if isinstance(first, dict):
        return {k: _stack_vmap_outputs([o[k] for o in outs], out_dims[k] if isinstance(out_dims, dict) else out_dims) for k in first}
    if isinstance(first, tuple):
        specs = out_dims if isinstance(out_dims, (tuple, list)) else (out_dims,) * len(first)
        return tuple(_stack_vmap_outputs([o[i] for o in outs], specs[i]) for i in range(len(first)))
    if isinstance(first, list):
        specs = out_dims if isinstance(out_dims, (tuple, list)) else [out_dims] * len(first)
        return [_stack_vmap_outputs([o[i] for o in outs], specs[i]) for i in range(len(first))]
    return outs


def vmap(func: Callable[..., Any], in_dims: Any = 0, out_dims: Any = 0, *, out_dim: Any = None) -> Callable[..., Any]:
    """Vectorizing map transforming `func` over mapped batch axes (`in_dims` -> `out_dims`)."""
    eff_out = out_dims if out_dim is None else out_dim

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if isinstance(in_dims, (tuple, list)):
            if len(in_dims) != len(args):
                raise _ffi.FireError(f"vmap in_dims length {len(in_dims)} != args {len(args)}", code="INVALID_ARGUMENT")
            specs = tuple(in_dims)
        else:
            specs = (in_dims,) * len(args)
        batch_size: int | None = None
        for a, s in zip(args, specs):
            batch_size = _infer_vmap_batch_size(a, s, batch_size)
        if batch_size is None or batch_size == 0:
            raise _ffi.FireError("vmap requires at least one non-empty mapped Tensor input", code="INVALID_ARGUMENT")
        results = [func(*(_slice_vmap_arg(a, s, i) for a, s in zip(args, specs)), **kwargs) for i in range(batch_size)]
        return _stack_vmap_outputs(results, eff_out)

    return _wrapped


def _reverse_jacobian(out: Tensor, x_leaf: Tensor, create_graph: bool) -> Tensor:
    out_sh, in_sh = out.shape, x_leaf.shape
    jac_sh = out_sh + in_sh
    if out.numel == 0 or x_leaf.numel == 0 or not out.requires_grad:
        return zeros(jac_sh, dtype=x_leaf.dtype, device=x_leaf.device)
    if out.ndim == 0:
        g = autograd_fn.grad([out], [x_leaf], retain_graph=True, create_graph=create_graph, allow_unused=True)[0]
        return zeros_like(x_leaf) if g is None else g
    rows: list[Tensor] = []
    for i in range(out.numel):
        ct = basis_tensor(out_sh, i, out.dtype, out.device)
        g = autograd_fn.grad(
            [out], [x_leaf], grad_outputs=[ct], retain_graph=True, create_graph=create_graph, allow_unused=True
        )[0]
        rows.append(zeros_like(x_leaf) if g is None else g)
    return ops.stack(rows, dim=0).reshape(jac_sh)


def _jacrev_tree(out: Any, leaves: list[Tensor], is_single: bool, create_graph: bool) -> Any:
    if isinstance(out, Tensor):
        jacs = tuple(_reverse_jacobian(out, leaf, create_graph=create_graph) for leaf in leaves)
        return jacs[0] if is_single else jacs
    if isinstance(out, tuple):
        return tuple(_jacrev_tree(v, leaves, is_single, create_graph) for v in out)
    if isinstance(out, list):
        return [_jacrev_tree(v, leaves, is_single, create_graph) for v in out]
    if isinstance(out, dict):
        return {k: _jacrev_tree(v, leaves, is_single, create_graph) for k, v in out.items()}
    raise _ffi.FireError(f"jacrev expects Tensor or pytree of Tensors, got {type(out).__name__}", code="INVALID_ARGUMENT")


def jacrev(func: Callable[..., Any], argnums: int | Sequence[int] = 0, *, has_aux: bool = False) -> Callable[..., Any]:
    """Computes exact reverse-mode Jacobian matching `torch.func.jacrev`."""
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        nums, is_single = normalize_argnums(argnums, len(args), "jacrev")
        nested = _grad_depth() > 0
        call_args, leaves = list(args), []
        for idx in nums:
            prep = prepare_diff_arg(args[idx], nested)
            if not isinstance(prep, Tensor):
                raise _ffi.FireError("jacrev differentiated argument must be a Tensor", code="INVALID_ARGUMENT")
            call_args[idx] = prep
            leaves.append(prep)
        _push_grad_depth()
        try:
            raw = func(*call_args, **kwargs)
        finally:
            _pop_grad_depth()
        if has_aux:
            if not isinstance(raw, tuple) or len(raw) != 2:
                raise _ffi.FireError("jacrev(has_aux=True) expects func to return (out, aux)", code="INVALID_ARGUMENT")
            out, aux = raw
        else:
            out, aux = raw, None
        res = _jacrev_tree(out, leaves, is_single, create_graph=nested)
        return (res, aux) if has_aux else res

    return _wrapped


def jacfwd(func: Callable[..., Any], argnums: int | Sequence[int] = 0, *, has_aux: bool = False) -> Callable[..., Any]:
    """Computes exact forward-mode Jacobian via `DualTensor` matching `torch.func.jacfwd`."""
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        nums, is_single = normalize_argnums(argnums, len(args), "jacfwd")
        const_duals = [DualTensor.constant(a.detach()) if isinstance(a, Tensor) else a for a in args]
        jacs: list[Tensor] = []
        aux_val: Any = None
        for idx in nums:
            x = args[idx]
            if not isinstance(x, Tensor) or x.dtype not in FLOAT_DTYPES:
                raise _ffi.FireError("jacfwd differentiated argument must be floating-point Tensor", code="DTYPE_MISMATCH")
            in_sh = x.shape
            cols: list[Tensor] = []
            out_sh: tuple[int, ...] | None = None
            for j in range(x.numel):
                duals = list(const_duals)
                duals[idx] = DualTensor(x.detach(), basis_tensor(in_sh, j, x.dtype, x.device))
                raw = func(*duals, **kwargs)
                out_d, aux_val = raw if has_aux else (raw, None)
                p_out, t_out = unwrap_dual_tree(out_d)
                if out_sh is None:
                    out_sh = p_out.shape
                cols.append(t_out)
            if out_sh is None:
                raw = func(*const_duals, **kwargs)
                out_d, aux_val = raw if has_aux else (raw, None)
                p_out, _ = unwrap_dual_tree(out_d)
                jacs.append(zeros(p_out.shape + in_sh, dtype=p_out.dtype, device=p_out.device))
            else:
                jacs.append(ops.stack(cols, dim=len(out_sh)).reshape(out_sh + in_sh))
        res: Any = jacs[0] if is_single else tuple(jacs)
        return (res, aux_val) if has_aux else res

    return _wrapped


def hessian(func: Callable[..., Any], argnums: int | Sequence[int] = 0) -> Callable[..., Any]:
    """Computes exact second-order Hessian (`jacrev(jacrev(func))`) matching `torch.func.hessian`."""
    return jacrev(jacrev(func, argnums=argnums), argnums=argnums)


__all__ = [
    "DualTensor", "make_dual", "unpack_dual",
    "jvp", "vjp", "grad", "grad_and_value", "vmap", "jacrev", "jacfwd", "hessian",
    "functional_call", "stack_module_state",
    "native_jvp_linear", "native_vjp_linear", "native_grad_linear_mse",
    "native_vmap_per_sample_grad_linear_mse", "native_jacrev_tanh_linear",
    "native_jacfwd_tanh_linear", "native_hessian_sin_sq", "native_ensemble_linear",
]
