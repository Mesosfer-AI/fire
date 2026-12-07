"""Wave 12 `Parameter`, `Buffer`, `fire.nn.utils` vector/fusion/norm-removal/skip_init, and 6 Lazy modules."""

from __future__ import annotations

from ctypes import POINTER, byref, c_double, c_int32, c_int64, c_size_t, c_uint64
import inspect
import math
import sys
from types import ModuleType
from typing import Any, Iterable, Mapping, Sequence

from . import _ffi, memory, ops
from .nn import Linear, Module
from .nn_lazy_pad import _LazyBase
from .tensor import Tensor, empty, tensor
from .types_surface import normalize_device, normalize_dtype

_DIFF_DTYPES: frozenset[str] = frozenset({"f32", "f64", "f16", "bf16", "f8e4m3fn", "f8e5m2", "c64", "c128"})
_SIGS_READY = False

def _lib() -> Any:
    global _SIGS_READY
    lib = _ffi.get_lib()
    if not _SIGS_READY:
        U, I, I64, Z, D, PU = c_uint64, c_int32, c_int64, c_size_t, c_double, POINTER(c_uint64)
        for name, args, res in (
            ("fire_nn_parameters_to_vector", [PU, Z], U), ("fire_nn_vector_to_parameters", [U, PU, Z], I),
            ("fire_nn_fuse_conv_bn_weights", [U, U, U, U, D, U, U, I, PU, PU], I),
            ("fire_nn_fuse_linear_bn_weights", [U, U, U, U, D, U, U, PU, PU], I),
            ("fire_nn_remove_weight_norm_tensor", [U, U, I64], U),
            ("fire_nn_remove_spectral_norm_tensor", [U, U, U, D], U),
        ):
            fn = getattr(lib, name)
            if fn.argtypes is None: fn.argtypes, fn.restype = args, res
        _SIGS_READY = True
    return lib

def _check_t(t: Any, name: str, op: str) -> Tensor:
    if not isinstance(t, Tensor): raise _ffi.FireError(f"{op}: '{name}' must be a Tensor, got {type(t).__name__}", code="INVALID_ARGUMENT")
    return t

def _opt_h(t: Tensor | None, name: str, op: str) -> int: return 0 if t is None else _check_t(t, name, op).handle

def _detach_owned_handle(src: Tensor, requires_grad: bool) -> int:
    lib = _ffi.get_lib()
    h = _ffi.check_handle(lib.fire_tensor_detach(src.handle))
    if requires_grad:
        try: _ffi.check_status(lib.fire_tensor_set_requires_grad(h, 1))
        except BaseException:
            try: lib.fire_tensor_free(h)
            except Exception: pass
            raise
    return h

def _swap_data(obj: Tensor, value: Any, req: bool, cls_name: str) -> None:
    new_h, old_h = _detach_owned_handle(_check_t(value, "data", cls_name), req), obj._handle
    obj._handle = new_h
    if old_h:
        try: _ffi.get_lib().fire_tensor_free(old_h)
        except Exception: pass

def _param_from_owned_handle(handle: int) -> Parameter:
    p = Parameter.__new__(Parameter)
    p._handle = int(handle)
    return p


class Parameter(Tensor):
    """A `Tensor` subclass automatically registered as a `Module` parameter (`torch.nn.Parameter`)."""
    __slots__ = ()

    def __init__(self, data: Tensor | None = None, requires_grad: bool | None = None) -> None:
        src = empty([0], dtype="f32") if data is None else _check_t(data, "data", "Parameter")
        req = (src.dtype in _DIFF_DTYPES) if requires_grad is None else bool(requires_grad)
        self._handle = _detach_owned_handle(src, req)

    @property
    def data(self) -> Tensor: return self.detach()
    @data.setter
    def data(self, value: Tensor) -> None: _swap_data(self, value, self.requires_grad, "Parameter")
    def __repr__(self) -> str: return f"Parameter containing:\n{super().__repr__()}"


class Buffer(Tensor):
    """A `Tensor` subclass automatically registered as a `Module` buffer (`torch.nn.Buffer`)."""
    __slots__ = ("persistent",)

    def __init__(self, data: Tensor | None = None, *, persistent: bool = True) -> None:
        src = empty([0], dtype="f32") if data is None else _check_t(data, "data", "Buffer")
        self._handle = _detach_owned_handle(src, False)
        self.persistent: bool = bool(persistent)

    @property
    def data(self) -> Tensor: return self.detach()
    @data.setter
    def data(self, value: Tensor) -> None: _swap_data(self, value, False, "Buffer")
    def __repr__(self) -> str: return f"Buffer(persistent={self.persistent}) containing:\n{super().__repr__()}"


# `nn.utils`: parameter vectors, Conv/Linear-BN fusion, weight/spectral norm removal, skip_init

def parameters_to_vector(parameters: Iterable[Tensor]) -> Tensor:
    """Flattens and concatenates `parameters` into a 1D vector (`torch.nn.utils.parameters_to_vector`)."""
    arr, count = _ffi.handle_array([_check_t(p, "parameters", "parameters_to_vector").handle for p in parameters])
    return Tensor._from_handle(_lib().fire_nn_parameters_to_vector(arr, count))

def vector_to_parameters(vec: Tensor, parameters: Iterable[Tensor]) -> None:
    """Copies slices of 1D `vec` into `parameters` in place (`torch.nn.utils.vector_to_parameters`)."""
    v = _check_t(vec, "vec", "vector_to_parameters")
    arr, count = _ffi.handle_array([_check_t(p, "parameters", "vector_to_parameters").handle for p in parameters])
    _ffi.check_status(_lib().fire_nn_vector_to_parameters(v.handle, arr, count))

def _fuse_bn_ffi(fn_name: str, w: Tensor, b: Tensor | None, rm: Tensor, rv: Tensor, eps: float, bn_w: Tensor | None, bn_b: Tensor | None, transpose: bool | None) -> tuple[Parameter, Parameter]:
    op, out_w, out_b = fn_name.replace("fire_nn_", ""), c_uint64(0), c_uint64(0)
    args: list[Any] = [_check_t(w, "weight", op).handle, _opt_h(b, "bias", op), _check_t(rm, "bn_rm", op).handle, _check_t(rv, "bn_rv", op).handle, float(eps), _opt_h(bn_w, "bn_w", op), _opt_h(bn_b, "bn_b", op)]
    if transpose is not None: args.append(int(bool(transpose)))
    args.extend((byref(out_w), byref(out_b)))
    _ffi.check_status(getattr(_lib(), fn_name)(*args))
    pw, pb = _ffi.wrap_handles_safe([int(out_w.value), int(out_b.value)], _param_from_owned_handle)
    return (pw, pb)

def fuse_conv_bn_weights(conv_w: Tensor, conv_b: Tensor | None, bn_rm: Tensor, bn_rv: Tensor, bn_eps: float, bn_w: Tensor | None = None, bn_b: Tensor | None = None, transpose: bool = False) -> tuple[Parameter, Parameter]:
    """Fuses Conv/ConvTranspose weights with BatchNorm stats (`torch.nn.utils.fusion.fuse_conv_bn_weights`)."""
    return _fuse_bn_ffi("fire_nn_fuse_conv_bn_weights", conv_w, conv_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b, transpose)

def fuse_linear_bn_weights(lin_w: Tensor, lin_b: Tensor | None, bn_rm: Tensor, bn_rv: Tensor, bn_eps: float, bn_w: Tensor | None = None, bn_b: Tensor | None = None) -> tuple[Parameter, Parameter]:
    """Fuses Linear weights with BatchNorm stats (`torch.nn.utils.fusion.fuse_linear_bn_weights`)."""
    return _fuse_bn_ffi("fire_nn_fuse_linear_bn_weights", lin_w, lin_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b, None)

def _fuse_eval(src: Module, bn: Module, op: str, transpose: bool | None) -> Module:
    if isinstance(src, _LazyBase) and src._inner is not None:
        src = src._inner
    if isinstance(bn, _LazyBase) and bn._inner is not None:
        bn = bn._inner
    if src.training or bn.training:
        raise _ffi.FireError(f"{op}: fusion is only supported in eval mode", code="INVALID_ARGUMENT")
    if getattr(bn, "running_mean", None) is None or getattr(bn, "running_var", None) is None:
        raise _ffi.FireError(f"{op}: BatchNorm must track running stats", code="INVALID_ARGUMENT")
    fn = "fire_nn_fuse_conv_bn_weights" if transpose is not None else "fire_nn_fuse_linear_bn_weights"
    fw, fb = _fuse_bn_ffi(
        fn, src.weight, getattr(src, "bias", None), bn.running_mean, bn.running_var,
        float(bn.eps), getattr(bn, "weight", None), getattr(bn, "bias", None), transpose,
    )
    skip = {
        "weight", "bias", "_param_names", "_buffers_set", "_non_persistent_buffers_set",
        "_forward_pre_hooks", "_forward_hooks", "_full_backward_hooks",
        "_pruned_attrs", "_prune_hooks",
    }
    fused = src.__class__.__new__(src.__class__)
    for k, v in getattr(src, "__dict__", {}).items():
        if k not in skip and not isinstance(v, Tensor):
            object.__setattr__(fused, k, v)
    fused._training = False
    fused.register_parameter("weight", fw)
    fused.register_parameter("bias", fb)
    return fused

def fuse_conv_bn_eval(conv: Module, bn: Module, transpose: bool = False) -> Module:
    """Fuses eval-mode Conv/ConvTranspose + BatchNorm into a new Conv module copy."""
    from .nn_vision import ConvTranspose1d, ConvTranspose2d, ConvTranspose3d
    eff_conv = conv._inner if (isinstance(conv, _LazyBase) and conv._inner is not None) else conv
    is_tr = bool(transpose) or isinstance(eff_conv, (ConvTranspose1d, ConvTranspose2d, ConvTranspose3d))
    return _fuse_eval(eff_conv, bn, "fuse_conv_bn_eval", is_tr)

def fuse_linear_bn_eval(linear: Module, bn: Module) -> Module:
    """Fuses eval-mode Linear + BatchNorm1d into a new Linear module copy."""
    return _fuse_eval(linear, bn, "fuse_linear_bn_eval", None)

def remove_weight_norm_tensor(weight_g: Tensor, weight_v: Tensor, dim: int = 0) -> Tensor:
    """Materializes weight-normalized `(weight_g, weight_v)` along `dim` into a `Tensor`."""
    return Tensor._from_handle(_lib().fire_nn_remove_weight_norm_tensor(_check_t(weight_g, "weight_g", "remove_weight_norm_tensor").handle, _check_t(weight_v, "weight_v", "remove_weight_norm_tensor").handle, int(dim)))

def remove_spectral_norm_tensor(weight: Tensor, u: Tensor, v: Tensor, eps: float = 1e-12) -> Tensor:
    """Materializes spectral-normalized `weight / (u^T W v)` into a `Tensor`."""
    op = "remove_spectral_norm_tensor"
    return Tensor._from_handle(_lib().fire_nn_remove_spectral_norm_tensor(_check_t(weight, "weight", op).handle, _check_t(u, "u", op).handle, _check_t(v, "v", op).handle, float(eps)))

def _cleanup_norm_attrs(module: Module, attrs: Sequence[str], hook_store: str, name: str, w_param: Parameter) -> Module:
    hooks = module.__dict__.get(hook_store)
    if isinstance(hooks, dict) and name in hooks:
        hooks.pop(name).remove()
    for store in ("_param_names", "_buffers_set", "_non_persistent_buffers_set"):
        s = module.__dict__.get(store)
        if s is not None:
            for attr in attrs:
                s.discard(attr)
    for attr in attrs:
        if hasattr(module, attr):
            delattr(module, attr)
    module.register_parameter(name, w_param)
    return module

def _linear_from_removed(w_param: Parameter, module: Module) -> Linear:
    b = getattr(module, "bias", None)
    b_p = Parameter(b.detach().clone(), requires_grad=b.requires_grad) if isinstance(b, Tensor) else None
    out = Linear.from_tensors(w_param, b_p)
    out._training = module.training
    return out

def remove_weight_norm(module: Module, name: str = "weight") -> Module:
    """Removes weight normalization reparameterization (`torch.nn.utils.remove_weight_norm`)."""
    from .nn_norm_pad import WeightNormLinear
    if isinstance(module, WeightNormLinear):
        if name != "weight":
            raise _ffi.FireError(f"weight_norm of '{name}' not found in WeightNormLinear", code="INVALID_ARGUMENT")
        w_param = _param_from_owned_handle(
            _ffi.check_handle(_lib().fire_nn_remove_weight_norm_tensor(module.weight_g.handle, module.weight_v.handle, int(module.dim)))
        )
        return _linear_from_removed(w_param, module)
    g_a, v_a = f"{name}_g", f"{name}_v"
    g, v = getattr(module, g_a, None), getattr(module, v_a, None)
    if not (isinstance(g, Tensor) and isinstance(v, Tensor)):
        raise _ffi.FireError(f"weight_norm of '{name}' not found in {type(module).__name__}", code="INVALID_ARGUMENT")
    dim = int(getattr(module, "_weight_norm_dims", {}).get(name, getattr(module, "dim", 0)))
    w_param = _param_from_owned_handle(
        _ffi.check_handle(_lib().fire_nn_remove_weight_norm_tensor(g.handle, v.handle, dim))
    )
    return _cleanup_norm_attrs(module, (g_a, v_a), "_weight_norm_hooks", name, w_param)

def remove_spectral_norm(module: Module, name: str = "weight") -> Module:
    """Removes spectral normalization reparameterization (`torch.nn.utils.remove_spectral_norm`)."""
    from .nn_norm_pad import SpectralNormLinear
    if isinstance(module, SpectralNormLinear):
        if name != "weight":
            raise _ffi.FireError(f"spectral_norm of '{name}' not found in SpectralNormLinear", code="INVALID_ARGUMENT")
        w_param = _param_from_owned_handle(
            _ffi.check_handle(_lib().fire_nn_remove_spectral_norm_tensor(module.weight_orig.handle, module.weight_u.handle, module.weight_v.handle, float(module.eps)))
        )
        return _linear_from_removed(w_param, module)
    o_a, u_a, v_a = f"{name}_orig", f"{name}_u", f"{name}_v"
    w_o, u, v = getattr(module, o_a, None), getattr(module, u_a, None), getattr(module, v_a, None)
    if not (isinstance(w_o, Tensor) and isinstance(u, Tensor) and isinstance(v, Tensor)):
        raise _ffi.FireError(f"spectral_norm of '{name}' not found in {type(module).__name__}", code="INVALID_ARGUMENT")
    eps = float(getattr(module, "_spectral_norm_eps", {}).get(name, getattr(module, "eps", 1e-12)))
    w_param = _param_from_owned_handle(
        _ffi.check_handle(_lib().fire_nn_remove_spectral_norm_tensor(w_o.handle, u.handle, v.handle, eps))
    )
    return _cleanup_norm_attrs(module, (o_a, u_a, v_a), "_spectral_norm_hooks", name, w_param)

def _rebind_empty(val: Tensor, device: str, dtype: str | None, is_buf: bool) -> Tensor:
    fresh = empty(val.shape, dtype=val.dtype if dtype is None else dtype, device=device)
    if isinstance(val, Parameter): return Parameter(fresh, requires_grad=val.requires_grad)
    if isinstance(val, Buffer): return Buffer(fresh, persistent=val.persistent)
    return fresh.requires_grad_(True) if (val.requires_grad and not is_buf) else fresh

def _materialize_empty_tree(mod: Module, device: str, dtype: str | None) -> None:
    bufs = mod._buffer_names()
    for name, val in list(getattr(mod, "__dict__", {}).items()):
        if not name.startswith("_") and isinstance(val, Tensor): setattr(mod, name, _rebind_empty(val, device, dtype, name in bufs))
    if hasattr(mod, "_params_list"): mod._params_list = [_rebind_empty(p, device, dtype, False) for p in mod._params_list]
    if hasattr(mod, "_params_map"): mod._params_map = {k: _rebind_empty(p, device, dtype, False) for k, p in mod._params_map.items()}
    for _, child in mod._iter_children(): _materialize_empty_tree(child, device, dtype)

def skip_init(module_cls: type[Module], *args: Any, **kwargs: Any) -> Module:
    """Instantiates `module_cls` skipping parameter initialization (`torch.nn.utils.skip_init`)."""
    if not (isinstance(module_cls, type) and issubclass(module_cls, Module)):
        raise _ffi.FireError("skip_init expects a Module subclass", code="INVALID_ARGUMENT")
    params = inspect.signature(module_cls.__init__).parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if "device" not in params and not has_varkw:
        raise _ffi.FireError(f"Module {module_cls.__name__} must accept a 'device' arg for skip_init", code="INVALID_ARGUMENT")
    raw_dev = kwargs.pop("device", None)
    final_dev = (
        _ffi.CODE_TO_DEVICE[_ffi.check_nonneg(_ffi.get_lib().fire_get_default_device())]
        if raw_dev is None
        else str(normalize_device(raw_dev))
    )
    raw_dt = kwargs.pop("dtype", None) if ("dtype" not in params and not has_varkw) else None
    final_dt = None if raw_dt is None else str(normalize_dtype(raw_dt))
    with memory.no_grad():
        mod = module_cls(*args, device="meta", **kwargs)
        if final_dev.strip().lower() != "meta" or final_dt is not None:
            _materialize_empty_tree(mod, final_dev, final_dt)
    return mod


# Re-export 6 Lazy Modules and `Module` surface upgrade from `_nn_lazy_ext`
from ._nn_lazy_ext import (  # noqa: E402
    LazyConvTranspose1d,
    LazyConvTranspose2d,
    LazyConvTranspose3d,
    LazyInstanceNorm1d,
    LazyInstanceNorm2d,
    LazyInstanceNorm3d,
    _LazyDimBase,
    _install_nn_surface,
)


def _mk_sub(full_name: str, items: Mapping[str, Any], *, is_pkg: bool = False) -> ModuleType:
    mod = sys.modules.get(full_name) or ModuleType(full_name)
    if is_pkg: mod.__path__ = []  # type: ignore[attr-defined]
    for k, v in items.items(): setattr(mod, k, v)
    mod.__all__ = list(items.keys())  # type: ignore[attr-defined]
    sys.modules[full_name] = mod
    return mod

def get_total_norm(
    tensors: Tensor | Iterable[Tensor],
    norm_type: float | str = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
) -> Tensor:
    """Computes total `L_p` norm across `tensors` as a 0-D `Tensor` (`torch.nn.utils.get_total_norm`)."""
    _ = foreach
    ts = [tensors] if isinstance(tensors, Tensor) else list(tensors)
    if isinstance(norm_type, str):
        key = norm_type.strip().lower()
        if key in ("inf", "+inf"): nt = float("inf")
        elif key == "-inf": nt = float("-inf")
        else: raise _ffi.FireError(f"get_total_norm: invalid norm_type '{norm_type}'", code="INVALID_ARGUMENT")
    else:
        nt = float(norm_type)
    if not ts:
        return tensor(0.0, dtype="f32")
    for t in ts:
        _check_t(t, "tensors", "get_total_norm")
    dev = ts[0].device
    calc_dt = "f64" if any(t.dtype in ("f64", "c128") for t in ts) else "f32"
    with memory.no_grad():
        norms: list[Tensor] = []
        for t in ts:
            if t.numel() == 0:
                norms.append(tensor(float("inf") if nt == float("-inf") else 0.0, dtype=calc_dt, device=dev))
            else:
                flat = t.detach().abs().reshape(-1) if t.dtype in ("c64", "c128") else t.detach().reshape(-1)
                n_i = ops.vector_norm(flat.to(dtype=calc_dt), ord=nt)
                norms.append(n_i.to(device=dev, dtype=calc_dt))
        if len(norms) == 1:
            total_norm = norms[0]
        else:
            stacked = ops.stack(norms, dim=0)
            total_norm = stacked.sum() if nt == 0.0 else ops.vector_norm(stacked, ord=nt)
        if error_if_nonfinite and total_norm.device != "meta":
            val = float(total_norm.item())
            if math.isnan(val) or math.isinf(val):
                raise _ffi.FireError(
                    f"The total norm of order {nt} for gradients is non-finite, so it cannot be clipped.",
                    code="INVALID_ARGUMENT",
                )
    return total_norm


def clip_grads_with_norm_(
    parameters: Tensor | Iterable[Tensor],
    max_norm: float,
    total_norm: Tensor | float,
    foreach: bool | None = None,
) -> None:
    """Scales gradients of `parameters` in place given precomputed `total_norm` (`torch.nn.utils.clip_grads_with_norm_`)."""
    _ = foreach
    ps = [parameters] if isinstance(parameters, Tensor) else list(parameters)
    grads = [p.grad for p in ps if isinstance(p, Tensor) and p.grad is not None]
    if not grads:
        return None
    mn = float(max_norm)
    with memory.no_grad():
        tn = total_norm if isinstance(total_norm, Tensor) else tensor(float(total_norm), dtype="f32", device=grads[0].device)
        clip_coef = tensor(mn, dtype=tn.dtype, device=tn.device) / (tn + 1e-6)
        clip_clamped = ops.clamp(clip_coef, max=1.0)
        for g in grads:
            if g.dtype in ("c64", "c128") and clip_clamped.device != "meta":
                g.mul_(float(clip_clamped.item()))
            else:
                g.mul_(clip_clamped.to(device=g.device, dtype=g.dtype))
    return None


def _build_nn_utils() -> tuple[ModuleType, ModuleType]:
    from . import nn_norm_pad, nn_parametrize, nn_rnn_prune, optim, optim_ext
    g = globals()
    fusion_names = ("fuse_conv_bn_weights", "fuse_conv_bn_eval", "fuse_linear_bn_weights", "fuse_linear_bn_eval")
    local_names = (
        "parameters_to_vector", "vector_to_parameters", *fusion_names,
        "remove_weight_norm", "remove_spectral_norm", "remove_weight_norm_tensor", "remove_spectral_norm_tensor",
        "skip_init", "get_total_norm", "clip_grads_with_norm_",
    )
    fusion = _mk_sub("fire.nn.utils.fusion", {k: g[k] for k in fusion_names})
    rnn_m = _mk_sub("fire.nn.utils.rnn", {k: getattr(nn_rnn_prune, k) for k in ("PackedSequence", "pad_sequence", "pack_padded_sequence", "pad_packed_sequence", "rnn_forward_packed", "lstm_forward_packed", "gru_forward_packed")})
    prune_m = _mk_sub("fire.nn.utils.prune", {k: getattr(nn_rnn_prune, k) for k in ("PruningState", "l1_unstructured", "ln_structured", "random_unstructured", "remove", "remove_prune")})
    sys.modules["fire.nn.utils.parametrize"] = nn_parametrize
    items: dict[str, Any] = {
        **{k: g[k] for k in local_names},
        **{k: getattr(nn_rnn_prune, k) for k in ("PackedSequence", "pad_sequence", "pack_padded_sequence", "pad_packed_sequence")},
        "clip_grad_norm_": optim.clip_grad_norm_, "clip_grad_value_": optim_ext.clip_grad_value_,
        "weight_norm": nn_norm_pad.weight_norm, "spectral_norm": nn_norm_pad.spectral_norm,
        "fusion": fusion, "rnn": rnn_m, "prune": prune_m, "parametrize": nn_parametrize,
    }
    return (_mk_sub("fire.nn.utils", items, is_pkg=True), fusion)

nn_utils, nn_utils_fusion = _build_nn_utils()
__all__ = [
    "Parameter", "Buffer", "parameters_to_vector", "vector_to_parameters",
    "fuse_conv_bn_weights", "fuse_conv_bn_eval", "fuse_linear_bn_weights", "fuse_linear_bn_eval",
    "remove_weight_norm", "remove_spectral_norm", "remove_weight_norm_tensor", "remove_spectral_norm_tensor",
    "skip_init", "get_total_norm", "clip_grads_with_norm_",
    "LazyConvTranspose1d", "LazyConvTranspose2d", "LazyConvTranspose3d",
    "LazyInstanceNorm1d", "LazyInstanceNorm2d", "LazyInstanceNorm3d", "nn_utils", "nn_utils_fusion", "_install_nn_surface",
]
