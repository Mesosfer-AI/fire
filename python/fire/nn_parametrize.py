"""PyTorch-compatible `fire.nn.utils.parametrize` dynamic tensor parametrization subsystem."""

from __future__ import annotations

from contextlib import contextmanager
import sys
import threading
from typing import Any, Iterator, Sequence

from . import _ffi, memory
from .nn import Module, ModuleDict, ModuleList
from .tensor import Tensor

_CACHE_TLS = threading.local()


def _cache_depth() -> int: return int(getattr(_CACHE_TLS, "depth", 0))


def _cache_dict() -> dict[tuple[int, str], tuple[Module, Tensor]]:
    d = getattr(_CACHE_TLS, "cache", None)
    if d is None:
        d = {}
        _CACHE_TLS.cache = d
    return d

def _invalidate_cache(module: Module, tensor_name: str) -> None:
    if _cache_depth() > 0: _cache_dict().pop((id(module), tensor_name), None)

@contextmanager
def cached() -> Iterator[None]:
    """Context manager caching computed parametrized tensors during forward to avoid recomputation."""
    depth = _cache_depth()
    _CACHE_TLS.depth = depth + 1
    if depth == 0: _CACHE_TLS.cache = {}
    try:
        yield
    finally:
        _CACHE_TLS.depth = max(0, _cache_depth() - 1)
        if _CACHE_TLS.depth == 0: _CACHE_TLS.cache = {}


class _ParametrizationsDict(ModuleDict):
    """`ModuleDict` supporting both `parametrizations['weight']` and `parametrizations.weight` access."""

    def __getattr__(self, name: str) -> Any:
        m = self.__dict__.get("_modules_map")
        if m is not None and name in m:
            return m[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


class ParametrizationList(ModuleList):
    """Sequential container of parametrizations applied to `original` (`torch.nn.utils.parametrize.ParametrizationList`)."""

    def __init__(
        self, modules: Sequence[Module], original: Tensor | Sequence[Tensor], unsafe: bool = False,
        *, _is_buffer: bool | None = None, _persistent: bool = True,
    ) -> None:
        super().__init__(modules)
        self.unsafe, self._orig_is_buffer, self._orig_persistent = bool(unsafe), _is_buffer, bool(_persistent)
        if isinstance(original, Tensor):
            self.is_tensor, self.ntensors = True, 1
            self._register_orig("original", original, _is_buffer, _persistent)
        else:
            orig_list = list(original)
            if not orig_list or not all(isinstance(t, Tensor) for t in orig_list):
                raise _ffi.FireError("ParametrizationList original must be a Tensor or non-empty sequence of Tensors", code="INVALID_ARGUMENT")
            self.is_tensor, self.ntensors = False, len(orig_list)
            for i, t in enumerate(orig_list):
                self._register_orig(f"original{i}", t, _is_buffer, _persistent)

    def _register_orig(self, name: str, t: Tensor, is_buf: bool | None, persistent: bool) -> None:
        from .nn_utils_ext import Buffer, Parameter
        use_buf = (isinstance(t, Buffer) or (not isinstance(t, Parameter) and not t.requires_grad)) if is_buf is None else bool(is_buf)
        if use_buf: self.register_buffer(name, t, persistent=persistent)
        else: self.register_parameter(name, t)

    def _orig_tensors(self) -> list[Tensor]:
        return [getattr(self, "original")] if self.is_tensor else [getattr(self, f"original{i}") for i in range(self.ntensors)]

    def set_original_(self, value: Tensor | Sequence[Tensor]) -> None:
        """Copies `value` into the stored `original` tensor(s) under `no_grad`."""
        with memory.no_grad():
            if self.is_tensor:
                if not isinstance(value, Tensor): raise _ffi.FireError("Expected a single Tensor for original", code="INVALID_ARGUMENT")
                getattr(self, "original").copy_(value)
            else:
                vals = list(value)
                if len(vals) != self.ntensors: raise _ffi.FireError(f"Expected {self.ntensors} tensors for original, got {len(vals)}", code="INVALID_ARGUMENT")
                for i, v in enumerate(vals): getattr(self, f"original{i}").copy_(v)

    def right_inverse(self, value: Tensor) -> None:
        """Propagates `value` backwards through each parametrization's `right_inverse` and updates `original`."""
        with memory.no_grad():
            cur: Any = value
            for idx in range(len(self) - 1, -1, -1):
                mod = self[idx]
                if hasattr(mod, "right_inverse"): cur = mod.right_inverse(cur)
                elif idx == 0 and not self.is_tensor:
                    raise _ffi.FireError(f"Parametrization {type(mod).__name__} requires right_inverse for multi-tensor originals", code="INVALID_ARGUMENT")
            self.set_original_(cur)

    def forward(self) -> Tensor:
        if len(self) == 0:
            if not self.is_tensor: raise _ffi.FireError("Empty ParametrizationList with multiple originals cannot evaluate", code="INVALID_ARGUMENT")
            return getattr(self, "original")
        x = self[0](*self._orig_tensors())
        for i in range(1, len(self)): x = self[i](x)
        return x

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        return Module.named_parameters(self, prefix=prefix) + ModuleList.named_parameters(self, prefix=prefix)
    def named_buffers(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        return Module.named_buffers(self, prefix=prefix) + ModuleList.named_buffers(self, prefix=prefix)


def _eval_parametrized(module: Module, tensor_name: str, plist: ParametrizationList) -> Tensor:
    if _cache_depth() > 0:
        cache, key = _cache_dict(), (id(module), tensor_name)
        entry = cache.get(key)
        if entry is not None and entry[0] is module:
            return entry[1]
        val = plist()
        cache[key] = (module, val)
        return val
    return plist()


def _make_property(tensor_name: str) -> property:
    def _getter(self: Module) -> Tensor:
        return _eval_parametrized(self, tensor_name, self.parametrizations[tensor_name])

    def _setter(self: Module, value: Tensor) -> None:
        _invalidate_cache(self, tensor_name)
        self.parametrizations[tensor_name].right_inverse(value)

    return property(_getter, _setter)


def _ensure_parametrized_class(module: Module) -> type[Module]:
    cls = module.__class__
    if getattr(cls, "_is_fire_parametrized_cls", False):
        return cls
    orig_cls = cls

    def _p_setattr(self: Module, name: str, value: Any) -> None:
        p_dict = self.__dict__.get("parametrizations")
        if isinstance(p_dict, ModuleDict) and name in p_dict._modules_map:
            _invalidate_cache(self, name)
            p_dict[name].right_inverse(value)
            return
        orig_cls.__setattr__(self, name, value)

    sub_cls = type(
        f"Parametrized{orig_cls.__name__}", (orig_cls,),
        {"_is_fire_parametrized_cls": True, "_parametrize_orig_cls": orig_cls, "__setattr__": _p_setattr},
    )
    module.__class__ = sub_cls
    return sub_cls


def _validate_out(out: Any, ref: Tensor, unsafe: bool) -> None:
    if not isinstance(out, Tensor):
        raise _ffi.FireError(f"Parametrization forward must return a Tensor, got {type(out).__name__}", code="INVALID_ARGUMENT")
    if not unsafe:
        if out.shape != ref.shape:
            raise _ffi.FireError(f"Parametrization changed shape {ref.shape} -> {out.shape}; pass unsafe=True", code="SHAPE_MISMATCH")
        if out.dtype != ref.dtype:
            raise _ffi.FireError(f"Parametrization changed dtype {ref.dtype} -> {out.dtype}; pass unsafe=True", code="DTYPE_MISMATCH")


def _wrap_orig_tensor(t: Tensor, req_grad: bool, is_p: bool, is_b: bool, is_pers: bool) -> Tensor:
    from .nn_utils_ext import Buffer, Parameter
    if is_p: return Parameter(t, requires_grad=req_grad)
    if is_b: return Buffer(t, persistent=is_pers)
    return t.detach().requires_grad_(True) if req_grad else t.detach()


def is_parametrized(module: Module, tensor_name: str | None = None) -> bool:
    """Returns True if `module` (or its specific `tensor_name`) currently has active parametrizations."""
    p_dict = getattr(module, "__dict__", {}).get("parametrizations")
    if not isinstance(p_dict, ModuleDict):
        return False
    return (len(p_dict) > 0) if tensor_name is None else (tensor_name in p_dict._modules_map)


def register_parametrization(
    module: Module, tensor_name: str, parametrization: Module, *, unsafe: bool = False
) -> Module:
    """Registers `parametrization` on `module.<tensor_name>`, supporting stacking multiple parametrizations."""
    from .nn_utils_ext import Buffer, Parameter

    if not isinstance(module, Module) or not isinstance(parametrization, Module):
        raise _ffi.FireError("register_parametrization expects Module instances", code="INVALID_ARGUMENT")
    if not isinstance(tensor_name, str) or not tensor_name or "." in tensor_name:
        raise _ffi.FireError(f"Invalid tensor_name '{tensor_name}'", code="INVALID_ARGUMENT")

    if is_parametrized(module, tensor_name):
        plist: ParametrizationList = module.parametrizations[tensor_name]
        with memory.no_grad():
            curr = getattr(module, tensor_name)
            _validate_out(parametrization(curr), curr, unsafe)
        plist.append(parametrization)
        if hasattr(parametrization, "right_inverse"):
            try:
                plist.right_inverse(curr)
            except BaseException:
                plist._modules_list.pop()
                raise
        _invalidate_cache(module, tensor_name)
        return module

    if tensor_name not in module.__dict__ or not isinstance(module.__dict__[tensor_name], Tensor):
        raise _ffi.FireError(f"Module {type(module).__name__} has no Tensor parameter/buffer '{tensor_name}'", code="INVALID_ARGUMENT")
    orig_t: Tensor = module.__dict__[tensor_name]
    is_buf = tensor_name in module._buffer_names() or isinstance(orig_t, Buffer)
    is_pers = tensor_name not in getattr(module, "_non_persistent_buffers_set", set()) and (orig_t.persistent if isinstance(orig_t, Buffer) else True)
    req_grad = bool(orig_t.requires_grad) and not is_buf
    is_p_cls, is_b_cls = isinstance(orig_t, Parameter), isinstance(orig_t, Buffer)

    with memory.no_grad():
        if hasattr(parametrization, "right_inverse"):
            inv = parametrization.right_inverse(orig_t)
            if isinstance(inv, Tensor):
                init_orig: Tensor | list[Tensor] = _wrap_orig_tensor(inv, req_grad, is_p_cls, is_b_cls, is_pers)
                probe = parametrization(init_orig)
            elif isinstance(inv, (tuple, list)) and inv and all(isinstance(t, Tensor) for t in inv):
                init_orig = [_wrap_orig_tensor(t, req_grad, is_p_cls, is_b_cls, is_pers) for t in inv]
                probe = parametrization(*init_orig)
            else:
                raise _ffi.FireError("right_inverse must return a Tensor or sequence of Tensors", code="INVALID_ARGUMENT")
        else:
            init_orig, probe = orig_t, parametrization(orig_t)
        _validate_out(probe, orig_t, unsafe)

    plist = ParametrizationList([parametrization], init_orig, unsafe=unsafe, _is_buffer=is_buf, _persistent=is_pers)
    plist._orig_requires_grad, plist._orig_is_param_cls, plist._orig_is_buf_cls = req_grad, is_p_cls, is_b_cls  # type: ignore[attr-defined]

    del module.__dict__[tensor_name]
    for store in ("_param_names", "_buffers_set", "_non_persistent_buffers_set"):
        s = module.__dict__.get(store)
        if s is not None:
            s.discard(tensor_name)

    p_dict = module.__dict__.get("parametrizations")
    if not isinstance(p_dict, ModuleDict):
        p_dict = _ParametrizationsDict()
        object.__setattr__(module, "parametrizations", p_dict)
    p_dict[tensor_name] = plist

    setattr(_ensure_parametrized_class(module), tensor_name, _make_property(tensor_name))
    _invalidate_cache(module, tensor_name)
    return module


def remove_parametrizations(module: Module, tensor_name: str, leave_parametrized: bool = True) -> Module:
    """Removes all parametrizations on `module.<tensor_name>`, optionally baking the parametrized value."""
    if not is_parametrized(module, tensor_name):
        raise _ffi.FireError(f"Module {type(module).__name__} has no parametrization on '{tensor_name}'", code="INVALID_ARGUMENT")
    p_dict: ModuleDict = module.parametrizations
    plist: ParametrizationList = p_dict[tensor_name]
    is_buf = bool(getattr(plist, "_orig_is_buffer", False))
    is_pers = bool(getattr(plist, "_orig_persistent", True))
    req_grad = bool(getattr(plist, "_orig_requires_grad", False))
    is_p_cls, is_b_cls = bool(getattr(plist, "_orig_is_param_cls", False)), bool(getattr(plist, "_orig_is_buf_cls", False))

    with memory.no_grad():
        if leave_parametrized:
            restored = getattr(module, tensor_name).detach().clone()
        else:
            if not plist.is_tensor:
                raise _ffi.FireError("leave_parametrized=False unsupported for multi-tensor originals", code="INVALID_ARGUMENT")
            restored = getattr(plist, "original").detach().clone()

    _invalidate_cache(module, tensor_name)
    del p_dict._modules_map[tensor_name]
    if hasattr(type(module), tensor_name): delattr(type(module), tensor_name)
    if len(p_dict) == 0:
        orig_cls = getattr(type(module), "_parametrize_orig_cls", None)
        if orig_cls is not None: module.__class__ = orig_cls
        module.__dict__.pop("parametrizations", None)

    val = _wrap_orig_tensor(restored, req_grad, is_p_cls, is_b_cls, is_pers)
    if is_buf: module.register_buffer(tensor_name, val, persistent=is_pers)
    else: module.register_parameter(tensor_name, val)
    return module


def transfer_parametrizations_and_params(
    from_module: Module, to_module: Module, tensor_name: str | None = None
) -> Module:
    """Transfers parametrizations and original tensors from `from_module` to `to_module` (matching PyTorch)."""
    if not isinstance(from_module, Module) or not isinstance(to_module, Module):
        raise _ffi.FireError("transfer_parametrizations_and_params expects Module instances", code="INVALID_ARGUMENT")
    if not is_parametrized(from_module):
        return to_module
    from_pdict: ModuleDict = from_module.parametrizations
    names = list(from_pdict.keys()) if tensor_name is None else [tensor_name]
    for name in names:
        src_plist: ParametrizationList = from_pdict[name]
        is_buf = bool(getattr(src_plist, "_orig_is_buffer", False))
        is_pers = bool(getattr(src_plist, "_orig_persistent", True))
        req_grad = bool(getattr(src_plist, "_orig_requires_grad", True))
        is_p_cls = bool(getattr(src_plist, "_orig_is_param_cls", False))
        is_b_cls = bool(getattr(src_plist, "_orig_is_buf_cls", False))
        if not hasattr(to_module, name):
            with memory.no_grad():
                init_val = getattr(from_module, name).detach().clone()
            wrapped = _wrap_orig_tensor(init_val, req_grad, is_p_cls, is_b_cls, is_pers)
            if is_buf: to_module.register_buffer(name, wrapped, persistent=is_pers)
            else: to_module.register_parameter(name, wrapped)
        for param_mod in src_plist:
            register_parametrization(to_module, name, param_mod, unsafe=src_plist.unsafe)
        dst_plist: ParametrizationList = to_module.parametrizations[name]
        orig_names = ["original"] if src_plist.is_tensor else [f"original{i}" for i in range(src_plist.ntensors)]
        for orig_name in orig_names:
            orig_t = getattr(src_plist, orig_name)
            if is_buf: dst_plist.register_buffer(orig_name, orig_t, persistent=is_pers)
            else: dst_plist.register_parameter(orig_name, orig_t)
        _invalidate_cache(to_module, name)
    return to_module


__all__ = [
    "ParametrizationList", "register_parametrization", "remove_parametrizations",
    "transfer_parametrizations_and_params", "is_parametrized", "cached",
]
sys.modules["fire.nn.utils.parametrize"] = sys.modules[__name__]
