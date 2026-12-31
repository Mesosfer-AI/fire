"""Native Python NanoChat drop-in compatibility layer for Fire."""
from __future__ import annotations

import collections, copy, functools, math, weakref
from collections.abc import Iterable, Sequence
from typing import Any, Callable

from . import _ffi, _tensor_inplace, compile_ext, factories, memory, nn, nn_attention, ops, types_surface

_UNSET: Any = object()
_FLOAT_DTYPES: frozenset[str] = frozenset({"f32", "f64", "f16", "bf16"})
_LP_FLOAT: frozenset[str] = frozenset({"f16", "bf16"})
_INT_DTYPES: frozenset[str] = frozenset({"i64", "i32", "i16", "i8", "u8", "u16", "u32", "u64"})
_CASTABLE: frozenset[str] = _FLOAT_DTYPES | _INT_DTYPES | frozenset({"bool"})
_TENSOR_CLS: type | None = None

def _tcls() -> type: return _TENSOR_CLS or __import__(f"{__package__}.tensor", fromlist=["Tensor"]).Tensor
def _is_0d_real(x: Any, tcls: type) -> bool: return isinstance(x, tcls) and x.ndim == 0 and str(x.device) != "meta"

def _coerce_ip_tensor(val: Any, sdev: str, sdt: str, tcls: type, *, to_scalar: bool, cast: bool, cross_scalar: bool = False) -> Any:
    if not isinstance(val, tcls): return val
    is0 = _is_0d_real(val, tcls)
    if is0 and (to_scalar or str(val.device) != sdev):
        if to_scalar or cross_scalar:
            return int(val.item()) if (sdt in _INT_DTYPES and str(val.dtype) in _INT_DTYPES) else float(val.item())
        return factories.full((), float(val.item()), dtype=sdt, device=sdev)
    if cast and str(val.device) == sdev and str(val.dtype) != sdt and ((sdt in _FLOAT_DTYPES and str(val.dtype) in _CASTABLE) or (sdt in _INT_DTYPES and str(val.dtype) in _INT_DTYPES)):
        return val.to(dtype=sdt)
    return val

class Optimizer:
    """PyTorch-compatible base optimizer (`torch.optim.Optimizer`) for custom Python optimizers."""
    def __init__(self, params: Iterable[Any], defaults: dict[str, Any]) -> None:
        if isinstance(params, _tcls()): raise TypeError("params argument given to the optimizer should be an iterable of Tensors or dicts, but got Tensor")
        self.defaults, self.state, self.param_groups = dict(defaults), collections.defaultdict(dict), []
        groups = list(params)
        for g in ([] if not groups else (groups if isinstance(groups[0], dict) else [{"params": groups}])):
            self.add_param_group(g)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        tcls = _tcls()
        if not isinstance(param_group, dict): raise TypeError(f"param group must be a dict, got {type(param_group).__name__}")
        group = dict(param_group)
        if "params" not in group: raise ValueError("param group must contain a 'params' key")
        raw = group["params"]; plist = [raw] if isinstance(raw, tcls) else list(raw)
        seen = {id(p) for g in self.param_groups for p in g["params"]}
        for p in plist:
            if not isinstance(p, tcls): raise TypeError(f"optimizer can only optimize Tensors, got {type(p).__name__}")
            if id(p) in seen: raise ValueError("some parameters appear in more than one parameter group")
            seen.add(id(p))
        group["params"] = plist
        for name, default in self.defaults.items(): group.setdefault(name, copy.deepcopy(default))
        self.param_groups.append(group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for g in self.param_groups:
            for p in g["params"]:
                if set_to_none: p.grad = None
                elif p.grad is not None: p.grad.zero_()

    def state_dict(self) -> dict[str, Any]:
        tcls, pids = _tcls(), {}
        groups = [{**{k: copy.deepcopy(v) for k, v in g.items() if k != "params"}, "params": [pids.setdefault(id(p), len(pids)) for p in g["params"]]} for g in self.param_groups]
        state = {pids[id(p)]: {k: (v.detach().clone() if isinstance(v, tcls) else copy.deepcopy(v)) for k, v in st.items()} for p, st in self.state.items() if id(p) in pids}
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        tcls = _tcls()
        if not isinstance(state_dict, dict) or "state" not in state_dict or "param_groups" not in state_dict: raise ValueError("state_dict must be a dict containing 'state' and 'param_groups'")
        saved = list(state_dict["param_groups"])
        if len(saved) != len(self.param_groups): raise ValueError("loaded state dict has a different number of parameter groups")
        id_map: dict[Any, Any] = {}
        for cur_g, sav_g in zip(self.param_groups, saved):
            sav_ids = list(sav_g["params"])
            if len(sav_ids) != len(cur_g["params"]): raise ValueError("loaded state dict param group size mismatch")
            id_map.update(zip(sav_ids, cur_g["params"]))
            cur_g.update({k: copy.deepcopy(v) for k, v in sav_g.items() if k != "params"})
        new_state: dict[Any, dict[str, Any]] = collections.defaultdict(dict)
        for sid, sav_st in state_dict["state"].items():
            p = id_map.get(sid) if sid in id_map else (id_map.get(int(sid)) if isinstance(sid, str) and sid.isdigit() else None)
            if p is not None:
                dev, pdt = str(p.device), str(p.dtype)
                new_state[p] = {k: (v.detach().clone().to(device=dev, dtype=pdt if (str(v.dtype) in _FLOAT_DTYPES and pdt in _FLOAT_DTYPES) else None) if isinstance(v, tcls) else copy.deepcopy(v)) for k, v in sav_st.items()}
        self.state = new_state

    def step(self, closure: Callable[[], Any] | None = None) -> Any: raise NotImplementedError

def _normalize_size(size: tuple[Any, ...], kw: dict[str, Any], name: str) -> tuple[Any, ...]:
    if "shape" in kw and "size" in kw: raise TypeError(f"{name}() got both 'shape' and 'size' keyword arguments")
    for k in ("shape", "size"):
        if k in kw:
            if size: raise TypeError(f"{name}() got multiple values for argument '{k}'")
            raw = kw.pop(k)
            return (raw,) if isinstance(raw, (int, bool)) else tuple(raw)
    return tuple(size[0]) if (len(size) == 1 and isinstance(size[0], Sequence) and not isinstance(size[0], (str, bytes, bytearray))) else size

def _parse_rms_norm_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[int, ...] | None, Any, float]:
    kw = dict(kwargs)
    is_torch = "normalized_shape" in kw or (bool(args) and (isinstance(args[0], (tuple, list)) or (isinstance(args[0], int) and not isinstance(args[0], bool))))
    names = ("normalized_shape", "weight", "eps") if is_torch else ("weight", "eps")
    if len(args) > len(names): raise TypeError(f"rms_norm() takes at most {len(names) + 1} positional arguments ({len(args) + 1} given)")
    bound: dict[str, Any] = {}
    for nm, val in zip(names, args):
        if nm in kw: raise TypeError(f"rms_norm() got multiple values for argument '{nm}'")
        bound[nm] = val
    for nm in names:
        if nm not in bound and nm in kw: bound[nm] = kw.pop(nm)
    if kw: raise TypeError(f"rms_norm() got an unexpected keyword argument '{next(iter(kw))}'")
    raw_ns = bound.get("normalized_shape", _UNSET)
    ns = None if raw_ns is _UNSET else ((int(raw_ns),) if (isinstance(raw_ns, int) and not isinstance(raw_ns, bool)) else tuple(int(d) for d in raw_ns))
    eps_raw = bound.get("eps", None if is_torch else _UNSET)
    return (ns, bound.get("weight", None), 1e-5 if eps_raw is _UNSET else (1e-6 if eps_raw is None else float(eps_raw)))

def _sdpa_dropout_math(q: Any, k: Any, v: Any, attn_mask: Any, dp: float, is_causal: bool, scale: float | None, enable_gqa: bool, window_size: int | None, functional_mod: Any) -> Any:
    hq, hkv = q.shape[1], k.shape[1]
    if enable_gqa and hq != hkv:
        if hkv == 0 or hq % hkv != 0: raise _ffi.FireError(f"sdpa GQA requires Hq ({hq}) divisible by Hkv ({hkv})", code="SHAPE_MISMATCH")
        k, v = k.repeat_interleave(hq // hkv, dim=1), v.repeat_interleave(hq // hkv, dim=1)
    scores = (q @ k.transpose(-2, -1)) * ((q.shape[-1] ** -0.5) if scale is None else float(scale))
    tq, tk, dev = q.shape[2], k.shape[2], str(q.device)
    if is_causal:
        if window_size is not None and int(window_size) < 1: raise _ffi.FireError(f"window_size must be >= 1, got {window_size}", code="INVALID_ARGUMENT")
        with memory.no_grad():
            r, c = factories.arange(tq, dtype="f32", device=dev).unsqueeze(1), factories.arange(tk, dtype="f32", device=dev).unsqueeze(0)
            keep = (c <= r) if window_size is None else (c <= r).logical_and((r - c) < float(window_size))
        scores = scores.masked_fill(keep.logical_not(), float("-inf"))
    elif attn_mask is not None:
        m = attn_mask if str(attn_mask.device) == dev else attn_mask.to(device=dev)
        scores = scores.masked_fill(m.logical_not(), float("-inf")) if str(m.dtype) == "bool" else scores + (m if str(m.dtype) == str(scores.dtype) else m.to(dtype=scores.dtype))
    return functional_mod.dropout(scores.softmax(dim=-1), p=dp, training=True) @ v

_SCALAR_OPS: dict[str, Callable[[Any, Any], Any]] = {
    "__add__": lambda o, s: o + s, "__radd__": lambda o, s: o + s, "__mul__": lambda o, s: o * s, "__rmul__": lambda o, s: o * s,
    "__sub__": lambda o, s: s - o, "__rsub__": lambda o, s: o - s, "__truediv__": lambda o, s: s / o, "__rtruediv__": lambda o, s: o / s,
}

def _make_bin_wrapper(op_name: str, orig_fn: Callable[..., Any], tcls: type) -> Callable[..., Any]:
    is_div, sfn = op_name in ("__truediv__", "__rtruediv__"), _SCALAR_OPS[op_name]
    def _m(self: Any, other: Any) -> Any:
        if not isinstance(other, (tcls, int, float, bool)): return orig_fn(self, other)
        sdt = str(self.dtype)
        if isinstance(other, bool): other = int(other)
        if isinstance(other, (int, float)):
            if sdt == "bool" or sdt in _INT_DTYPES:
                if isinstance(other, float) or is_div: return orig_fn(self.to(dtype="f32"), float(other))
                wdt = "f64" if str(self.device) == "cpu" else "f32"
                return orig_fn(self.to(dtype=wdt), float(other)).to(dtype="i64" if sdt == "bool" else sdt)
            return orig_fn(self, other)
        if isinstance(other, tcls):
            sdev, odev = str(self.device), str(other.device)
            if sdev != odev:
                if _is_0d_real(self, tcls) and (other.ndim > 0 or sdev == "cpu"):
                    if memory.is_grad_enabled() and self.requires_grad: self = self.to(device=odev)
                    else: return sfn(other, int(self.item()) if (sdt in _INT_DTYPES and str(other.dtype) in _INT_DTYPES) else float(self.item()))
                elif _is_0d_real(other, tcls):
                    if memory.is_grad_enabled() and other.requires_grad: other = other.to(device=sdev)
                    else: return _m(self, int(other.item()) if (sdt in _INT_DTYPES and str(other.dtype) in _INT_DTYPES) else float(other.item()))
            odt = str(other.dtype)
            if sdt == "bool" and odt != "bool": self, sdt = self.to(dtype=odt), odt
            elif odt == "bool" and sdt != "bool": other, odt = other.to(dtype=sdt), sdt
            elif sdt != odt and sdt in _FLOAT_DTYPES and odt in _FLOAT_DTYPES:
                if (self.ndim == 0 and other.ndim > 0) or (int(self.numel) == 1 and int(other.numel) > 1 and sdt == "f32" and odt in _LP_FLOAT): self, sdt = self.to(dtype=odt), odt
                elif (other.ndim == 0 and self.ndim > 0) or (int(other.numel) == 1 and int(self.numel) > 1 and odt == "f32" and sdt in _LP_FLOAT): other, odt = other.to(dtype=sdt), sdt
                else:
                    tgt = str(types_surface.promote_types(sdt, odt))
                    if sdt != tgt: self, sdt = self.to(dtype=tgt), tgt
                    if odt != tgt: other, odt = other.to(dtype=tgt), tgt
            elif sdt in _FLOAT_DTYPES and odt in _INT_DTYPES: other, odt = other.to(dtype=sdt), sdt
            elif odt in _FLOAT_DTYPES and sdt in _INT_DTYPES: self, sdt = self.to(dtype=odt), odt
            if sdt in _INT_DTYPES and odt in _INT_DTYPES:
                if is_div: return orig_fn(self.to(dtype="f32"), other.to(dtype="f32"))
                dst = sdt if sdt == odt else str(types_surface.promote_types(sdt, odt))
                wdt = "f64" if str(self.device) == "cpu" else "f32"
                return orig_fn(self.to(dtype=wdt), other.to(dtype=wdt)).to(dtype=dst)
        return orig_fn(self, other)
    return _m

def attach_nanochat_dropin(fire_mod: Any, tensor_cls: Any) -> None:
    """Installs native NanoChat PyTorch drop-in compatibility hooks onto `fire`."""
    global _TENSOR_CLS
    if getattr(fire_mod, "_dropin_nanochat_attached", False): return
    fire_mod._dropin_nanochat_attached, _TENSOR_CLS = True, tensor_cls
    from . import compile as compile_mod, functional, submodules_wave14, tensor as tensor_mod
    from .compile_ext import TracedTensor
    for fn_name in ("zeros", "ones", "empty", "randn", "rand"):
        orig_f = getattr(factories, fn_name)
        wrapped = functools.wraps(orig_f)(lambda *size, _f=orig_f, _n=fn_name, **kw: _f(_normalize_size(size, kw, _n), **kw))
        for m in (factories, tensor_mod, fire_mod): setattr(m, fn_name, wrapped)
        if hasattr(ops, fn_name): setattr(ops, fn_name, wrapped)
    orig_md_getattr = getattr(nn.ModuleDict, "__getattr__", None)
    def _md_getattr(self: Any, name: str) -> Any:
        mods = self.__dict__.get("_modules_map")
        if isinstance(mods, dict) and name in mods: return mods[name]
        if orig_md_getattr is not None: return orig_md_getattr(self, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
    nn.ModuleDict.__getattr__ = _md_getattr  # type: ignore[attr-defined]
    if not hasattr(TracedTensor, "size"): TracedTensor.size = lambda self, dim=None: self._shape if dim is None else self._shape[int(dim)]  # type: ignore[attr-defined]
    if not hasattr(TracedTensor, "rms_norm"): TracedTensor.rms_norm = lambda self, w, eps=1e-5: (self._check_other(w, "rms_norm"), self._wrap(self._graph.rms_norm(self._node_id, w._node_id, float(eps)), self._shape))[1]  # type: ignore[attr-defined]
    orig_rms = ops.rms_norm
    def _compat_rms_norm(x: Any, *args: Any, **kwargs: Any) -> Any:
        ns, w, eff_eps = _parse_rms_norm_args(args, kwargs)
        if ns is not None and (not ns or x.ndim < len(ns) or tuple(x.shape[-len(ns):]) != ns): raise _ffi.FireError(f"rms_norm normalized_shape {ns} does not match input shape {x.shape}", code="SHAPE_MISMATCH")
        if isinstance(x, TracedTensor) or isinstance(w, TracedTensor):
            if not isinstance(x, TracedTensor) or (w is not None and not isinstance(w, TracedTensor)): raise _ffi.FireError("rms_norm tracing requires TracedTensor input and weight", code="INVALID_ARGUMENT")
            if ns is not None and len(ns) != 1: raise _ffi.FireError("rms_norm tracing only supports 1D normalized_shape", code="INVALID_ARGUMENT")
            if w is None:
                if x.ndim < 1 or any(d <= 0 for d in x.shape[:-1]): raise _ffi.FireError("rms_norm tracing without weight requires non-empty leading dims", code="INVALID_ARGUMENT")
                w = x.clamp(1.0, 1.0)
                for _ in range(x.ndim - 1): w = w.select(0, 0)
            return x.rms_norm(w, eps=eff_eps)
        if ns is not None and len(ns) > 1:
            k, flat_n = len(ns), math.prod(ns)
            return orig_rms(x.reshape(*x.shape[:-k], flat_n), None if w is None else w.reshape(flat_n), eps=eff_eps).reshape(x.shape)
        return orig_rms(x, w, eps=eff_eps)
    for m in (functional, ops, fire_mod): setattr(m, "rms_norm", _compat_rms_norm)
    orig_sdpa = ops.scaled_dot_product_attention
    _mask_cache: dict[int, tuple[weakref.ref[Any], tuple[int, int, int, str, str], Any]] = {}
    def _compat_sdpa(q: Any, k: Any, v: Any, attn_mask: Any = None, dropout_p: float = 0.0, is_causal: bool = False, scale: float | None = None, enable_gqa: bool = False, *, window_size: int | None = None) -> Any:
        if isinstance(attn_mask, bool): is_causal, attn_mask = attn_mask, None
        dp = float(dropout_p)
        if math.isnan(dp) or dp < 0.0 or dp > 1.0: raise _ffi.FireError(f"scaled_dot_product_attention: dropout_p must be in [0, 1], got {dropout_p}", code="INVALID_ARGUMENT")
        if attn_mask is not None and (is_causal or window_size is not None): raise _ffi.FireError("Explicit attn_mask should not be set when is_causal=True or window_size is set", code="INVALID_ARGUMENT")
        sq3 = q.ndim == 3 and k.ndim == 3 and v.ndim == 3
        q4, k4, v4 = (q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)) if sq3 else (q, k, v)
        if dp > 0.0: out = _sdpa_dropout_math(q4, k4, v4, attn_mask, dp, bool(is_causal), scale, bool(enable_gqa), window_size, functional)
        elif attn_mask is None: out = orig_sdpa(q4, k4, v4, is_causal=bool(is_causal), enable_gqa=bool(enable_gqa), window_size=window_size, scale=scale)
        else:
            if not isinstance(attn_mask, tensor_cls): raise _ffi.FireError(f"scaled_dot_product_attention: attn_mask must be Tensor, got {type(attn_mask).__name__}", code="INVALID_ARGUMENT")
            q_dev, q_dt = str(q4.device), str(q4.dtype)
            if str(attn_mask.dtype) == "bool":
                mid, key = id(attn_mask), (attn_mask._handle, attn_mask.storage_id, attn_mask.storage_version, q_dev, q_dt)
                if (hit := _mask_cache.get(mid)) is not None and hit[0]() is attn_mask and hit[1] == key: bias = hit[2]
                else:
                    m = attn_mask if str(attn_mask.device) == q_dev else attn_mask.to(device=q_dev)
                    with memory.no_grad(): bias = factories.zeros(m.shape, dtype=q_dt, device=q_dev).masked_fill(m.logical_not(), float("-inf"))
                    r = weakref.ref(attn_mask, lambda ref, k=mid: _mask_cache.pop(k, None) if (_mask_cache.get(k) or (None,))[0] is ref else None)
                    _mask_cache[mid] = (r, key, bias)
            else: bias = attn_mask if (str(attn_mask.device) == q_dev and str(attn_mask.dtype) == q_dt) else attn_mask.to(device=q_dev, dtype=q_dt)
            out = nn_attention.flex_attention(q4, k4, v4, score_mod="bias", bias=bias, scale=scale, enable_gqa=bool(enable_gqa))
        return out.squeeze(0) if sq3 else out
    for m, attr in ((functional, "scaled_dot_product_attention"), (ops, "scaled_dot_product_attention"), (ops, "sdpa"), (fire_mod, "scaled_dot_product_attention"), (fire_mod, "sdpa")): setattr(m, attr, _compat_sdpa)
    class _CompatCompileModule(compile_mod.__class__):  # type: ignore[misc]
        def __call__(self, fn: Callable[..., Any] | None = None, *, fullgraph: bool = False, dynamic: bool | None = None, backend: Any = None, mode: str | None = None, options: dict[str, Any] | None = None, disable: bool = False, device: str | None = None, **kwargs: Any) -> Any:
            _ = (fullgraph, dynamic, backend, mode, options, kwargs)
            def _dec(target: Callable[..., Any]) -> Callable[..., Any]:
                if disable or getattr(target, "_fire_compile_disabled", False): return target
                cache: dict[Any, Any] = {}; eager_keys: set[Any] = set()
                @functools.wraps(target)
                def _wrapped(*args: Any, **call_kw: Any) -> Any:
                    if getattr(submodules_wave14._COMPILER_TLS, "disabled", False) or call_kw or not all(isinstance(a, tensor_cls) for a in args): return target(*args, **call_kw)
                    key = tuple((tuple(a.shape), str(a.dtype), str(a.device)) for a in args)
                    if key in eager_keys: return target(*args)
                    cg = cache.get(key)
                    if cg is None:
                        g = compile_mod.Graph()
                        t_args = [TracedTensor(g, g.input(a.shape, str(a.dtype)), tuple(a.shape), str(a.dtype), str(a.device)) for a in args]
                        try:
                            with compile_ext._tracing_hooks(): out = target(*t_args)
                        except (_ffi.FireError, TypeError, AttributeError, NotImplementedError) as exc:
                            if isinstance(exc, _ffi.FireError) and "same Graph" in str(exc): raise
                            eager_keys.add(key); return target(*args)
                        if isinstance(out, TracedTensor) and out._graph is not g: raise _ffi.FireError("@fire.compile target must return a TracedTensor belonging to the active Graph", code="INVALID_ARGUMENT")
                        if not isinstance(out, TracedTensor): eager_keys.add(key); return target(*args)
                        try: cg = g.compile(out.node_id, device=device if device is not None else (str(args[0].device) if args else "cpu"))
                        except _ffi.FireError: eager_keys.add(key); return target(*args)
                        cache[key] = cg
                    return cg(*args)
                _wrapped.compiled_graphs = cache  # type: ignore[attr-defined]
                return _wrapped
            return _dec if fn is None else _dec(fn)
    compile_mod.__class__ = _CompatCompileModule
    tensor_cls.__hash__, fire_mod.optim.Optimizer = object.__hash__, Optimizer
    if "Optimizer" not in fire_mod.optim.__all__: fire_mod.optim.__all__.append("Optimizer")
    orig_chk = _tensor_inplace._check_scalar
    _tensor_inplace._check_scalar = lambda v, n: float(v.item()) if _is_0d_real(v, tensor_cls) else orig_chk(v, n)  # type: ignore[assignment]
    for bn in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__"):
        setattr(tensor_cls, bn, _make_bin_wrapper(bn, getattr(tensor_cls, bn), tensor_cls))
    def _wrap_ip(op_name: str, orig_fn: Callable[..., Any]) -> Callable[..., Any]:
        def _im(self: Any, other: Any, *args: Any, **kw: Any) -> Any:
            sdev, sdt = str(self.device), str(self.dtype)
            if op_name == "lerp_":
                other = _coerce_ip_tensor(other, sdev, sdt, tensor_cls, to_scalar=False, cast=True)
                if args: args = (_coerce_ip_tensor(args[0], sdev, sdt, tensor_cls, to_scalar=True, cast=True), *args[1:])
                elif "weight" in kw: kw["weight"] = _coerce_ip_tensor(kw["weight"], sdev, sdt, tensor_cls, to_scalar=True, cast=True)
                return orig_fn(self, other, *args, **kw)
            if "alpha" in kw and _is_0d_real(kw["alpha"], tensor_cls): kw["alpha"] = int(kw["alpha"].item()) if (sdt in _INT_DTYPES and str(kw["alpha"].dtype) in _INT_DTYPES) else float(kw["alpha"].item())
            other = _coerce_ip_tensor(other, sdev, sdt, tensor_cls, to_scalar=(sdev == "igpu" and sdt in _INT_DTYPES and kw.get("alpha", 1) != 1), cast=(op_name != "div_" or kw.get("rounding_mode") is None), cross_scalar=True)
            return orig_fn(self, other, *args, **kw)
        return _im
    for ip in ("add_", "sub_", "mul_", "div_", "lerp_"): setattr(tensor_cls, ip, _wrap_ip(ip, getattr(tensor_cls, ip)))
    for dunder, ip in (("__iadd__", "add_"), ("__isub__", "sub_"), ("__imul__", "mul_"), ("__itruediv__", "div_")):
        fn = getattr(tensor_cls, ip)
        setattr(tensor_cls, dunder, lambda self, other, _f=fn: NotImplemented if (isinstance(other, bool) or not isinstance(other, (tensor_cls, int, float))) else _f(self, other))
    orig_and, orig_or, orig_inv = tensor_cls.__and__, tensor_cls.__or__, tensor_cls.__invert__
    tensor_cls.__and__ = lambda self, other: self.logical_and(other) if (str(self.dtype) == "bool" and isinstance(other, tensor_cls) and str(other.dtype) == "bool") else orig_and(self, other)
    tensor_cls.__or__ = lambda self, other: self.logical_or(other) if (str(self.dtype) == "bool" and isinstance(other, tensor_cls) and str(other.dtype) == "bool") else orig_or(self, other)
    tensor_cls.__invert__ = lambda self: self.logical_not() if str(self.dtype) == "bool" else orig_inv(self)
__all__ = ["Optimizer", "attach_nanochat_dropin"]
