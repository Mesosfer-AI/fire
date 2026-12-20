"""Native AdamW checkpoint state helpers and CUDA multi-tensor FP32 AdamW dispatch hooks."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from ctypes import byref, c_float, c_uint64
import functools, math
from typing import Any

from . import _ffi
from .tensor import Tensor

def _f32(val: float) -> float: return c_float(float(val)).value
def _is_f32(t: Any, f32_dt: Any) -> bool: return t.dtype == f32_dt or str(t.dtype) in ("f32", "float32", "torch.float32")
def _is_supported_adamw_dtype(t: Any, f32_dt: Any) -> bool: return t.dtype == f32_dt or str(t.dtype) in ("f32", "float32", "torch.float32", "bf16", "bfloat16", "torch.bfloat16", "f16", "float16", "torch.float16")
def _lookup_param_state(saved_state: Mapping[Any, Any], key: Any) -> Any:
    if key in saved_state: return saved_state[key]
    if isinstance(key, int) and not isinstance(key, bool): return saved_state.get(str(key))
    if isinstance(key, str) and key.isdigit(): return saved_state.get(int(key))
    return None

def _parse_step(raw: Any) -> int:
    if isinstance(raw, Tensor):
        if raw.numel != 1: raise _ffi.FireError("AdamW state 'step' tensor must have numel == 1", code="INVALID_ARGUMENT")
        raw = raw.item()
    if isinstance(raw, bool): raise _ffi.FireError("AdamW state 'step' must be an int, not bool", code="INVALID_ARGUMENT")
    if isinstance(raw, int) and raw >= 0: return int(raw)
    if isinstance(raw, float) and math.isfinite(raw) and raw >= 0.0 and raw.is_integer(): return int(raw)
    raise _ffi.FireError(f"AdamW state 'step' must be a non-negative integer, got {raw!r}", code="INVALID_ARGUMENT")

def _prep_moment(raw: Any, param: Tensor, name: str) -> Tensor | None:
    if raw is None: return None
    if not isinstance(raw, Tensor):
        raise _ffi.FireError(f"AdamW state '{name}' must be a Tensor, got {type(raw).__name__}", code="INVALID_ARGUMENT")
    if tuple(raw.shape) != tuple(param.shape):
        raise _ffi.FireError(f"AdamW state '{name}' shape {raw.shape} != param shape {param.shape}", code="SHAPE_MISMATCH")
    out = raw.detach()
    if str(out.device) != str(param.device) or str(out.dtype) != str(param.dtype):
        out = out.to(device=str(param.device), dtype=str(param.dtype))
    return out

def adamw_state_dict(opt: Any) -> dict[str, Any]:
    """Exports PyTorch-compatible AdamW `state` and `param_groups` from native handles."""
    lib, state_map, groups_out, g_idx = _ffi.get_lib(), {}, [], 0
    for handle, group in zip(opt._handles, opt._param_groups):
        n = len(group["params"])
        entry: dict[str, Any] = {k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in group.items() if k != "params"}
        entry["params"] = list(range(g_idx, g_idx + n))
        groups_out.append(entry)
        for local_idx in range(n):
            step_u64, m_h, v_h = c_uint64(0), c_uint64(0), c_uint64(0)
            _ffi.check_status(lib.fire_adamw_get_param_state(handle, local_idx, byref(step_u64), byref(m_h), byref(v_h)))
            step_val, mh, vh = int(step_u64.value), int(m_h.value), int(v_h.value)
            if step_val or mh or vh:
                p_state: dict[str, Any] = {"step": step_val}
                try:
                    if mh: p_state["exp_avg"] = Tensor._from_handle(mh); mh = 0
                    if vh: p_state["exp_avg_sq"] = Tensor._from_handle(vh); vh = 0
                except BaseException:
                    for rem in (mh, vh):
                        if rem:
                            try: lib.fire_tensor_free(rem)
                            except Exception: pass
                    raise
                state_map[g_idx] = p_state
            g_idx += 1
    return {"state": state_map, "param_groups": groups_out}

def adamw_load_state_dict(opt: Any, state_dict: Mapping[str, Any]) -> None:
    """Validates and restores PyTorch-compatible AdamW `state` and `param_groups` into native handles."""
    if not isinstance(state_dict, Mapping) or "state" not in state_dict or "param_groups" not in state_dict:
        raise _ffi.FireError("AdamW.load_state_dict expects a mapping with 'state' and 'param_groups'", code="INVALID_ARGUMENT")
    saved_state = state_dict["state"]
    if not isinstance(saved_state, Mapping):
        raise _ffi.FireError("AdamW.load_state_dict 'state' must be a mapping", code="INVALID_ARGUMENT")
    saved_groups = list(state_dict["param_groups"])
    if len(saved_groups) != len(opt._param_groups):
        raise _ffi.FireError(f"Loaded state dict has {len(saved_groups)} param groups, expected {len(opt._param_groups)}", code="INVALID_ARGUMENT")
    updated_groups: list[dict[str, Any]] = []
    calls: list[tuple[int, int, int, Tensor | None, Tensor | None, float, float, float, float, float]] = []
    for g_idx, (handle, cur_g, saved_g) in enumerate(zip(opt._handles, opt._param_groups, saved_groups)):
        if not isinstance(saved_g, Mapping) or "params" not in saved_g:
            raise _ffi.FireError(f"AdamW state_dict param_groups[{g_idx}] must be a mapping with 'params'", code="INVALID_ARGUMENT")
        saved_ids = list(saved_g["params"])
        if len(saved_ids) != len(cur_g["params"]):
            raise _ffi.FireError(f"AdamW param_groups[{g_idx}] has {len(saved_ids)} params, expected {len(cur_g['params'])}", code="INVALID_ARGUMENT")
        raw_betas = saved_g.get("betas", cur_g["betas"])
        if not isinstance(raw_betas, (list, tuple)) or len(raw_betas) != 2:
            raise _ffi.FireError(f"AdamW param_groups[{g_idx}] 'betas' must be a pair of floats", code="INVALID_ARGUMENT")
        lr, b1, b2 = float(saved_g.get("lr", cur_g["lr"])), float(raw_betas[0]), float(raw_betas[1])
        eps, wd = float(saved_g.get("eps", cur_g["eps"])), float(saved_g.get("weight_decay", cur_g["weight_decay"]))
        if not (math.isfinite(lr) and lr >= 0.0 and math.isfinite(eps) and eps >= 0.0 and math.isfinite(wd) and wd >= 0.0):
            raise _ffi.FireError(f"AdamW param_groups[{g_idx}] invalid lr/eps/weight_decay", code="INVALID_ARGUMENT")
        if not (math.isfinite(b1) and 0.0 <= b1 < 1.0 and math.isfinite(b2) and 0.0 <= b2 < 1.0):
            raise _ffi.FireError(f"AdamW param_groups[{g_idx}] betas must be in [0, 1)", code="INVALID_ARGUMENT")
        ng = {**cur_g, **{k: v for k, v in saved_g.items() if k != "params"}, "lr": lr, "betas": (b1, b2), "eps": eps, "weight_decay": wd}
        for local_idx, (param, pid) in enumerate(zip(cur_g["params"], saved_ids)):
            entry = _lookup_param_state(saved_state, pid)
            if entry is None:
                step_val, m_t, v_t = 0, None, None
            else:
                if not isinstance(entry, Mapping): raise _ffi.FireError(f"AdamW state[{pid!r}] must be a mapping", code="INVALID_ARGUMENT")
                step_val = _parse_step(entry.get("step", 0))
                m_t, v_t = _prep_moment(entry.get("exp_avg"), param, "exp_avg"), _prep_moment(entry.get("exp_avg_sq"), param, "exp_avg_sq")
            calls.append((handle, local_idx, step_val, m_t, v_t, lr, b1, b2, eps, wd))
        updated_groups.append(ng)
    lib = _ffi.get_lib()
    for handle, local_idx, step_val, m_t, v_t, lr, b1, b2, eps, wd in calls:
        _ffi.check_status(lib.fire_adamw_set_param_state(handle, local_idx, step_val, 0 if m_t is None else m_t.handle, 0 if v_t is None else v_t.handle, lr, b1, b2, eps, wd))
    for handle, ng in zip(opt._handles, updated_groups):
        if not ng["params"]: _ffi.check_status(lib.fire_adamw_set_lr(handle, float(ng["lr"])))
    opt._param_groups = updated_groups

def adamw_fp32_coeffs(
    step_v: float, lr_v: float, beta1_v: float, beta2_v: float, eps_v: float, wd_v: float,
) -> tuple[float, float, float, float, float, float]:
    """Computes the 6 IEEE-754 FP32 AdamW kernel coefficients using stdlib `ctypes.c_float`."""
    step, lr, b1, b2, eps, wd = (_f32(x) for x in (step_v, lr_v, beta1_v, beta2_v, eps_v, wd_v))
    decay, w1, w2 = _f32(1.0 - _f32(lr * wd)), _f32(1.0 - b1), _f32(1.0 - b2)
    bias1, bias2 = _f32(1.0 - _f32(b1 ** step)), _f32(1.0 - _f32(b2 ** step))
    return (decay, w1, w2, bias2, eps, _f32(-_f32(lr / bias1)))

def _eligible_cuda_grad(tensors: tuple[Any, ...], scalars: tuple[Any, ...], f32_dt: Any) -> tuple[Any, bool] | None:
    p, grad = tensors[0], tensors[1]
    dev = str(p.device)
    if not ((dev == "cuda" or dev.startswith("cuda:")) and all(_is_supported_adamw_dtype(t, f32_dt) and str(t.device) == dev for t in tensors) and all(_is_f32(t, f32_dt) and t.ndim == 0 and str(t.device) == "cpu" for t in scalars)):
        return None
    pack = not grad.is_contiguous() and grad.shape == p.shape
    if pack and len({t.storage_id for t in tensors}) != len(tensors): return None
    return (grad.contiguous() if pack else grad, pack)

def _clone_scalar(t: Any, val: float) -> Any:
    if hasattr(t, "clone") and hasattr(t, "fill_"):
        cloned = t.clone(); cloned.fill_(val); return cloned
    return t

def install_fused_adamw(opt_module_or_fn: Any = None, *, fire_mod: Any = None) -> Any:
    """Installs single-tensor native CUDA FP32 AdamW hook onto a module or wraps an eager callable."""
    if fire_mod is None and opt_module_or_fn is not None and hasattr(opt_module_or_fn, "_ffi") and not hasattr(opt_module_or_fn, "adamw_step_fused"):
        fire_mod, opt_module_or_fn = opt_module_or_fn, None
    ffi, f32_dt = (fire_mod._ffi if fire_mod is not None else _ffi), (getattr(fire_mod, "float32", "f32") if fire_mod is not None else "f32")
    native = getattr(ffi.get_lib(), "fire_adamw_f32_cuda_step", None)
    if native is None: raise _ffi.FireError("install_fused_adamw requires native fire_adamw_f32_cuda_step", code="BACKEND_UNAVAILABLE")
    target_mod: Any = None
    if opt_module_or_fn is None: from nanochat import optim as target_mod; eager = target_mod.adamw_step_fused
    elif hasattr(opt_module_or_fn, "adamw_step_fused"): target_mod, eager = opt_module_or_fn, opt_module_or_fn.adamw_step_fused
    elif callable(opt_module_or_fn): eager = opt_module_or_fn
    else: raise _ffi.FireError("install_fused_adamw expects a module with adamw_step_fused or a callable", code="INVALID_ARGUMENT")
    counts = {"applied": 0, "skipped": 0, "gradient_packs": 0}
    @functools.wraps(eager)
    def step(p: Any, grad: Any, exp_avg: Any, exp_avg_sq: Any, *scalars: Any) -> Any:
        elig = _eligible_cuda_grad((p, grad, exp_avg, exp_avg_sq), scalars, f32_dt)
        if elig is not None:
            ng, packed = elig
            if packed: counts["gradient_packs"] += 1
            coeffs = adamw_fp32_coeffs(*(float(t.item()) for t in scalars))
            status = ffi.check_nonneg(native(p._handle, ng._handle, exp_avg._handle, exp_avg_sq._handle, *coeffs))
            if status == 1: counts["applied"] += 1; return None
            if status != 0: raise _ffi.FireError(f"Unexpected fused AdamW status {status}", code="BACKEND_ERROR")
        counts["skipped"] += 1
        return eager(p, grad, exp_avg, exp_avg_sq, *scalars)
    if target_mod is not None: target_mod.adamw_step_fused = step; return counts
    step.counts = counts  # type: ignore[attr-defined]
    return step

def install_multi_adamw(
    opt_or_fire: Any = None, opt: Any = None, *, grad_scale_getter: Callable[[], float] | None = None, target_module: Any = None,
) -> dict[str, Any]:
    """Batches eligible CUDA FP32 AdamW updates across optimizer groups into one native FFI launch."""
    if opt is not None: fire_mod, target_opt = opt_or_fire, opt
    elif opt_or_fire is not None: fire_mod, target_opt = None, opt_or_fire
    else: raise _ffi.FireError("install_multi_adamw requires an optimizer instance", code="INVALID_ARGUMENT")
    ffi, f32_dt = (fire_mod._ffi if fire_mod is not None else _ffi), (getattr(fire_mod, "float32", "f32") if fire_mod is not None else "f32")
    empty: dict[str, Any] = {"enabled": False, "param_ids": set(), "batches": 0, "applied": 0, "fallbacks": 0}
    multi = getattr(ffi.get_lib(), "fire_adamw_f32_cuda_multi_step", None)
    if multi is None or not callable(getattr(target_opt, "_compute_adamw", None)): return empty
    adamw_groups = [g for g in target_opt.param_groups if g.get("kind", "adamw") == "adamw"]
    param_ids = {id(p) for g in adamw_groups for p in g["params"] if _is_supported_adamw_dtype(p, f32_dt) and str(p.device).startswith("cuda")}
    eligible_groups = [g for g in adamw_groups if any(id(p) in param_ids for p in g["params"])]
    if not eligible_groups: return empty
    if target_module is None: from nanochat import optim as target_module
    prev_step, orig_compute, last_group = target_module.adamw_step_fused, target_opt._compute_adamw, eligible_groups[-1]
    stats: dict[str, Any] = {"enabled": True, "param_ids": param_ids, "batches": 0, "applied": 0, "fallbacks": 0}
    pending: list[tuple[Any, Any, Any, Any, tuple[Any, ...], tuple[float, ...], Any, tuple[float, ...], float]] = []
    in_compute = 0

    def flush() -> None:
        if not pending: return
        batch = pending[:]; pending.clear(); n = len(batch)
        handles, coeffs = (c_uint64 * (4 * n))(), (c_float * (7 * n))()
        for idx, (p, _g, m, v, _sc, _sv, ng, ic, _gs) in enumerate(batch):
            handles[idx * 4 : idx * 4 + 4] = (p._handle, ng._handle, m._handle, v._handle)
            coeffs[idx * 7 : idx * 7 + 7] = ic
        status = ffi.check_nonneg(multi(handles, coeffs, n))
        if status == 1: stats["batches"] += 1; stats["applied"] += n; return
        if status != 0: raise _ffi.FireError(f"Unexpected multi-AdamW status {status}", code="BACKEND_ERROR")
        for p, g, m, v, sc, sv, _ng, _ic, gs in batch:
            stats["fallbacks"] += 1
            fb_g = g * gs if (gs != 1.0 and _is_supported_adamw_dtype(g, f32_dt)) else g
            prev_step(p, fb_g, m, v, *(_clone_scalar(t, val) for t, val in zip(sc, sv)))
    @functools.wraps(prev_step)
    def step(p: Any, grad: Any, exp_avg: Any, exp_avg_sq: Any, *scalars: Any) -> Any:
        if in_compute > 0 and id(p) in param_ids:
            elig = _eligible_cuda_grad((p, grad, exp_avg, exp_avg_sq), scalars, f32_dt)
            if elig is not None:
                sv = tuple(float(t.item()) for t in scalars)
                gs = float(grad_scale_getter()) if grad_scale_getter is not None else 1.0
                pending.append((p, grad, exp_avg, exp_avg_sq, scalars, sv, elig[0], (*adamw_fp32_coeffs(*sv), gs), gs))
                return None
            stats["fallbacks"] += 1
            if _is_supported_adamw_dtype(grad, f32_dt):
                gs = float(grad_scale_getter()) if grad_scale_getter is not None else 1.0
                if gs != 1.0: grad = grad * gs
        return prev_step(p, grad, exp_avg, exp_avg_sq, *scalars)
    def compute_adamw(*args: Any, **kwargs: Any) -> Any:
        nonlocal in_compute
        group = args[0] if args else kwargs.get("group")
        in_compute += 1; failed = False
        try: return orig_compute(*args, **kwargs)
        except BaseException: failed = True; raise
        finally:
            in_compute -= 1
            if failed: pending.clear()
            elif in_compute == 0 and (group is last_group or group is None or all(group is not g for g in eligible_groups)): flush()
    target_module.adamw_step_fused, target_opt._compute_adamw = step, compute_adamw
    if callable(getattr(target_opt, "step", None)):
        orig_step = target_opt.step
        @functools.wraps(orig_step)
        def wrapped_step(*args: Any, **kwargs: Any) -> Any:
            try: res = orig_step(*args, **kwargs)
            except BaseException: pending.clear(); raise
            if pending: flush()
            return res
        target_opt.step = wrapped_step
    if grad_scale_getter is not None:
        reg = getattr(target_opt, "_fire_deferred_param_ids", None)
        target_opt._fire_deferred_param_ids = (set(reg) if reg is not None else set()) | set(param_ids)
    return stats

__all__ = ["adamw_fp32_coeffs", "adamw_load_state_dict", "adamw_state_dict", "install_fused_adamw", "install_multi_adamw"]
