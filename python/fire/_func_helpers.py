"""Pytree, basis-vector, `functional_call`, `stack_module_state`, and native FFI helpers for `fire.func`."""

from __future__ import annotations

from ctypes import byref, c_uint64
import struct
from typing import Any, Mapping, Sequence

from . import _ffi, ops
from ._func_dual import DualTensor
from .nn import Module, ModuleDict, _IndexedContainer
from .tensor import Tensor, zeros, zeros_like

FLOAT_DTYPES: frozenset[str] = frozenset({"f32", "f64", "f16", "bf16", "f8e4m3fn", "f8e5m2"})


def basis_tensor(shape: tuple[int, ...], flat_idx: int, dtype: str, device: str) -> Tensor:
    """Constructs a standard one-hot basis tensor with `1` at `flat_idx` matching `dtype`/`device`."""
    numel = 1
    for d in shape:
        numel *= d
    if flat_idx < 0 or flat_idx >= numel:
        raise _ffi.FireError(f"basis index {flat_idx} out of bounds for numel {numel}", code="OUT_OF_BOUNDS")
    if device == "meta":
        return zeros(shape, dtype=dtype, device="meta")
    if dtype == "f64":
        buf = bytearray(numel * 8)
        struct.pack_into("<d", buf, flat_idx * 8, 1.0)
        return Tensor.from_bytes(buf, shape, dtype="f64", device=device)
    buf = bytearray(numel * 4)
    struct.pack_into("<f", buf, flat_idx * 4, 1.0)
    t = Tensor.from_bytes(buf, shape, dtype="f32", device=device)
    return t if dtype == "f32" else t.to(dtype=dtype)


def normalize_argnums(argnums: int | Sequence[int], n_args: int, op: str) -> tuple[list[int], bool]:
    if isinstance(argnums, int) and not isinstance(argnums, bool):
        idx = int(argnums) + n_args if int(argnums) < 0 else int(argnums)
        if idx < 0 or idx >= n_args:
            raise _ffi.FireError(f"{op}: argnum {argnums} out of bounds for {n_args} args", code="INVALID_ARGUMENT")
        return ([idx], True)
    nums = [int(a) + n_args if int(a) < 0 else int(a) for a in argnums]
    if not nums:
        raise _ffi.FireError(f"{op}: argnums must be non-empty", code="INVALID_ARGUMENT")
    seen: set[int] = set()
    for a in nums:
        if a < 0 or a >= n_args:
            raise _ffi.FireError(f"{op}: argnum {a} out of bounds for {n_args} args", code="INVALID_ARGUMENT")
        if a in seen:
            raise _ffi.FireError(f"{op}: duplicate argnum {a}", code="INVALID_ARGUMENT")
        seen.add(a)
    return (nums, False)


def prepare_diff_arg(val: Any, nested: bool) -> Any:
    if isinstance(val, Tensor):
        if val.dtype not in FLOAT_DTYPES:
            raise _ffi.FireError(f"Differentiated input must be floating-point, got {val.dtype}", code="DTYPE_MISMATCH")
        return val if (nested and val.requires_grad) else val.detach().requires_grad_(True)
    if isinstance(val, dict):
        return {k: prepare_diff_arg(v, nested) for k, v in val.items()}
    if isinstance(val, tuple):
        return tuple(prepare_diff_arg(v, nested) for v in val)
    if isinstance(val, list):
        return [prepare_diff_arg(v, nested) for v in val]
    return val


def collect_tensors(obj: Any, out: list[Tensor]) -> None:
    if isinstance(obj, Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_tensors(v, out)
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            collect_tensors(v, out)


def reconstruct_like(template: Any, items: list[Tensor], cursor: list[int]) -> Any:
    if isinstance(template, Tensor):
        t = items[cursor[0]]
        cursor[0] += 1
        return t
    if isinstance(template, dict):
        return {k: reconstruct_like(v, items, cursor) for k, v in template.items()}
    if isinstance(template, tuple):
        return tuple(reconstruct_like(v, items, cursor) for v in template)
    if isinstance(template, list):
        return [reconstruct_like(v, items, cursor) for v in template]
    return template


def wrap_dual_tree(primal: Any, tangent: Any) -> Any:
    if isinstance(primal, Tensor):
        return DualTensor(primal, tangent)
    if isinstance(primal, dict):
        return {k: wrap_dual_tree(v, tangent[k]) for k, v in primal.items()}
    if isinstance(primal, tuple):
        return tuple(wrap_dual_tree(p, t) for p, t in zip(primal, tangent))
    if isinstance(primal, list):
        return [wrap_dual_tree(p, t) for p, t in zip(primal, tangent)]
    return primal


def unwrap_dual_tree(obj: Any) -> tuple[Any, Any]:
    if isinstance(obj, DualTensor):
        return (obj.primal, obj.tangent)
    if isinstance(obj, Tensor):
        return (obj, zeros_like(obj))
    if isinstance(obj, dict):
        p_d, t_d = {}, {}
        for k, v in obj.items():
            p_d[k], t_d[k] = unwrap_dual_tree(v)
        return (p_d, t_d)
    if isinstance(obj, tuple):
        pairs = [unwrap_dual_tree(v) for v in obj]
        return (tuple(p for p, _ in pairs), tuple(t for _, t in pairs))
    if isinstance(obj, list):
        pairs = [unwrap_dual_tree(v) for v in obj]
        return ([p for p, _ in pairs], [t for _, t in pairs])
    return (obj, obj)


def stack_module_state(models: Sequence[Module]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Stacks named parameters and buffers across homogeneous `models` along dim 0."""
    ms = list(models)
    if not ms:
        raise _ffi.FireError("stack_module_state requires at least one Module", code="INVALID_ARGUMENT")
    p_maps = [dict(m.named_parameters()) for m in ms]
    b_maps = [dict(m.named_buffers()) for m in ms]
    p_keys, b_keys = list(p_maps[0].keys()), list(b_maps[0].keys())
    for idx, (pm, bm) in enumerate(zip(p_maps[1:], b_maps[1:]), start=1):
        if set(pm.keys()) != set(p_keys) or set(bm.keys()) != set(b_keys):
            raise _ffi.FireError(f"stack_module_state: model[{idx}] state keys mismatch model[0]", code="INVALID_ARGUMENT")
    params = {k: ops.stack([pm[k].detach() for pm in p_maps], dim=0) for k in p_keys}
    buffers = {k: ops.stack([bm[k].detach() for bm in b_maps], dim=0) for k in b_keys}
    return (params, buffers)


def _resolve_target(module: Module, dotted_key: str) -> tuple[Module, str]:
    parts = dotted_key.split(".")
    cur: Any = module
    for seg in parts[:-1]:
        if isinstance(cur, _IndexedContainer):
            cur = cur[int(seg)]
        elif isinstance(cur, ModuleDict):
            cur = cur[seg]
        else:
            cur = getattr(cur, seg)
    return (cur, parts[-1])


def functional_call(
    module: Module,
    parameter_and_buffer_dicts: Mapping[str, Tensor] | Sequence[Mapping[str, Tensor]],
    args: Any = None,
    kwargs: dict[str, Any] | None = None,
    *,
    tie_weights: bool = True,
    strict: bool = False,
) -> Any:
    """Statelessly evaluates `module` with temporary parameter/buffer overrides, leaving `module` untouched."""
    _ = tie_weights
    merged: dict[str, Tensor] = {}
    if isinstance(parameter_and_buffer_dicts, Mapping):
        merged.update(parameter_and_buffer_dicts)
    else:
        for d in parameter_and_buffer_dicts:
            merged.update(d)
    if strict:
        expected, got = set(module.state_dict().keys()), set(merged.keys())
        if expected != got:
            raise _ffi.FireError(
                f"functional_call(strict=True) key mismatch: missing={sorted(expected - got)}, unexpected={sorted(got - expected)}",
                code="INVALID_ARGUMENT",
            )
    saved: list[tuple[Module, str, Any]] = []
    try:
        for key, val in merged.items():
            owner, attr = _resolve_target(module, key)
            saved.append((owner, attr, getattr(owner, attr)))
            object.__setattr__(owner, attr, val)
        call_args = () if args is None else (args if isinstance(args, tuple) else (args,))
        return module(*call_args, **({} if kwargs is None else kwargs))
    finally:
        for owner, attr, orig in reversed(saved):
            object.__setattr__(owner, attr, orig)


# Native `fire_func_*` FFI fast-path wrappers (all 8 symbols)
def native_jvp_linear(x: Tensor, v_x: Tensor, w: Tensor, v_w: Tensor | None = None, b: Tensor | None = None, v_b: Tensor | None = None) -> tuple[Tensor, Tensor]:
    op, ot = c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_func_jvp_linear(
        x.handle, v_x.handle, w.handle, 0 if v_w is None else v_w.handle,
        0 if b is None else b.handle, 0 if v_b is None else v_b.handle, byref(op), byref(ot),
    ))
    return (Tensor(int(op.value)), Tensor(int(ot.value)))


def native_vjp_linear(x: Tensor, w: Tensor, b: Tensor | None, cotangent: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    op, gx, gw, gb = c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_func_vjp_linear(
        x.handle, w.handle, 0 if b is None else b.handle, cotangent.handle,
        byref(op), byref(gx), byref(gw), byref(gb),
    ))
    return (Tensor(int(op.value)), Tensor(int(gx.value)), Tensor(int(gw.value)), None if int(gb.value) == 0 else Tensor(int(gb.value)))


def native_grad_linear_mse(x: Tensor, y: Tensor, w: Tensor, b: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor | None]:
    ov, gw, gb = c_uint64(0), c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_func_grad_linear_mse(
        x.handle, y.handle, w.handle, 0 if b is None else b.handle, byref(ov), byref(gw), byref(gb),
    ))
    return (Tensor(int(ov.value)), Tensor(int(gw.value)), None if int(gb.value) == 0 else Tensor(int(gb.value)))


def native_vmap_per_sample_grad_linear_mse(xs: Tensor, ys: Tensor, w: Tensor, b: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
    gw, gb = c_uint64(0), c_uint64(0)
    _ffi.check_status(_ffi.get_lib().fire_func_vmap_per_sample_grad_linear_mse(
        xs.handle, ys.handle, w.handle, 0 if b is None else b.handle, byref(gw), byref(gb),
    ))
    return (Tensor(int(gw.value)), None if int(gb.value) == 0 else Tensor(int(gb.value)))


def native_jacrev_tanh_linear(x: Tensor, w: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_func_jacrev_tanh_linear(x.handle, w.handle))


def native_jacfwd_tanh_linear(x: Tensor, w: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_func_jacfwd_tanh_linear(x.handle, w.handle))


def native_hessian_sin_sq(x: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_func_hessian_sin_sq(x.handle))


def native_ensemble_linear(xs: Tensor, weights: Tensor, biases: Tensor | None = None) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_func_ensemble_linear(xs.handle, weights.handle, 0 if biases is None else biases.handle)
    )
