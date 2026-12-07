"""Internal Wave 12 lazy modules (`LazyConvTranspose1d..3d`, `LazyInstanceNorm1d..3d`) and `Module` surface upgrades."""

from __future__ import annotations

import importlib
import math
import sys
from typing import Any, Mapping

from . import _ffi, memory
from .nn import Module
from .nn_lazy_pad import _LazyBase
from .tensor import Tensor
from .types_surface import device as _FireDevice, dtype as _FireDtype, normalize_device, normalize_dtype

_SURFACE_INSTALLED: bool = False
_LAZY_DIM_ATTRS: tuple[str, ...] = ("_in_features", "_in_channels", "_num_features")


class _LazyDimBase(_LazyBase):
    _valid_ranks: tuple[int, ...] = ()
    _ch_axis: int = -2
    _target_cls: tuple[str, str] = ("", "")
    _dim_attr: str = "_in_channels"

    def _expected_keys(self) -> tuple[str, ...]: return ()
    def _build_inner(self, dim: int, dev: str) -> Module: raise NotImplementedError

    def _init_inner(self, dim: int, ref: Tensor | None) -> Module:
        d = int(dim)
        dev = self._device if self._device is not None else ("cpu" if ref is None else str(ref.device))
        inner = self._build_inner(d, dev)
        if ref is not None:
            out = self._finalize_inner(inner, ref)
        else:
            inner.train(self.training)
            if self._dtype is not None:
                inner.to(dtype=self._dtype)
            self._inner = inner
            out = inner
        setattr(self, self._dim_attr, d)
        return out

    def materialize(self, dim: int) -> None:
        cur = getattr(self, self._dim_attr)
        if self._inner is None:
            self._init_inner(int(dim), None)
        elif cur != int(dim):
            raise _ffi.FireError(
                f"{type(self).__name__} already materialized with {self._dim_attr[1:]}={cur}",
                code="SHAPE_MISMATCH",
            )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim not in self._valid_ranks:
            raise _ffi.FireError(
                f"{type(self).__name__} expects rank in {self._valid_ranks}, got shape {x.shape}",
                code="SHAPE_MISMATCH",
            )
        if self._inner is None:
            self._init_inner(int(x.shape[self._ch_axis]), x)
        assert self._inner is not None
        if len(self._valid_ranks) == 2 and x.ndim == min(self._valid_ranks):
            return self._inner(x.unsqueeze(0)).squeeze(0)
        return self._inner(x)


class _LazyConvTransposeBase(_LazyDimBase):
    _weight_rank: int = 0
    _dim_attr: str = "_in_channels"

    def __init__(
        self, out_channels: int, kernel_size: Any, stride: Any = 1, padding: Any = 0,
        output_padding: Any = 0, groups: int = 1, bias: bool = True, dilation: Any = 1,
        *, seed: int = 0, device: str | None = None, dtype: str | None = None,
    ) -> None:
        if int(out_channels) <= 0 or int(groups) <= 0 or int(out_channels) % int(groups) != 0:
            raise _ffi.FireError(
                f"{type(self).__name__}: out_channels ({out_channels}) must be > 0 and divisible by groups ({groups})",
                code="INVALID_ARGUMENT",
            )
        super().__init__(device=device, dtype=dtype)
        self.out_channels, self.kernel_size, self.stride, self.padding = int(out_channels), kernel_size, stride, padding
        self.output_padding, self.groups, self.has_bias, self.dilation = output_padding, int(groups), bool(bias), dilation
        self._seed: int = int(seed)
        self._in_channels: int | None = None

    @property
    def in_channels(self) -> int | None: return self._in_channels
    def _expected_keys(self) -> tuple[str, ...]: return ("weight", "bias") if self.has_bias else ("weight",)

    def _build_inner(self, dim: int, dev: str) -> Module:
        cls = getattr(importlib.import_module(f".{self._target_cls[0]}", __package__), self._target_cls[1])
        return cls(
            dim, self.out_channels, self.kernel_size, stride=self.stride, padding=self.padding,
            output_padding=self.output_padding, groups=self.groups, bias=self.has_bias,
            dilation=self.dilation, seed=self._seed, device=dev,
        )

    def _materialize_from_state(self, state: Mapping[str, Tensor], prefix: str = "") -> None:
        w = state.get(f"{prefix}weight")
        if w is not None and w.ndim == self._weight_rank and w.shape[0] > 0:
            self._init_inner(int(w.shape[0]), w)


class LazyConvTranspose1d(_LazyConvTransposeBase):
    """1D transposed convolution inferring `in_channels` lazily (`torch.nn.LazyConvTranspose1d`)."""
    _valid_ranks, _weight_rank, _ch_axis, _target_cls = (2, 3), 3, -2, ("nn_vision", "ConvTranspose1d")


class LazyConvTranspose2d(_LazyConvTransposeBase):
    """2D transposed convolution inferring `in_channels` lazily (`torch.nn.LazyConvTranspose2d`)."""
    _valid_ranks, _weight_rank, _ch_axis, _target_cls = (3, 4), 4, -3, ("nn_vision", "ConvTranspose2d")


class LazyConvTranspose3d(_LazyConvTransposeBase):
    """3D transposed convolution inferring `in_channels` lazily (`torch.nn.LazyConvTranspose3d`)."""
    _valid_ranks, _weight_rank, _ch_axis, _target_cls = (4, 5), 5, -4, ("nn_vision", "ConvTranspose3d")


class _LazyInstanceNormBase(_LazyDimBase):
    _dim_attr: str = "_num_features"

    def __init__(
        self, eps: float = 1e-5, momentum: float = 0.1, affine: bool = True,
        track_running_stats: bool = True, *, device: str | None = None, dtype: str | None = None,
    ) -> None:
        if not math.isfinite(eps) or eps < 0.0:
            raise _ffi.FireError(f"{type(self).__name__} eps must be finite and >= 0, got {eps}", code="INVALID_ARGUMENT")
        if not math.isfinite(momentum) or momentum < 0.0 or momentum > 1.0:
            raise _ffi.FireError(
                f"{type(self).__name__} momentum must be in [0, 1], got {momentum}", code="INVALID_ARGUMENT"
            )
        super().__init__(device=device, dtype=dtype)
        self.eps, self.momentum = float(eps), float(momentum)
        self.affine, self.track_running_stats = bool(affine), bool(track_running_stats)
        self._num_features: int | None = None

    @property
    def num_features(self) -> int | None: return self._num_features

    def _expected_keys(self) -> tuple[str, ...]:
        return (("weight", "bias") if self.affine else ()) + (
            ("running_mean", "running_var") if self.track_running_stats else ()
        )

    def _build_inner(self, dim: int, dev: str) -> Module:
        cls = getattr(importlib.import_module(f".{self._target_cls[0]}", __package__), self._target_cls[1])
        return cls(
            dim, eps=self.eps, momentum=self.momentum, affine=self.affine,
            track_running_stats=self.track_running_stats, device=dev,
        )

    def _materialize_from_state(self, state: Mapping[str, Tensor], prefix: str = "") -> None:
        for k in self._expected_keys():
            t = state.get(f"{prefix}{k}")
            if t is not None and t.ndim == 1 and t.shape[0] > 0:
                self._init_inner(int(t.shape[0]), t)
                return


class LazyInstanceNorm1d(_LazyInstanceNormBase):
    """1D InstanceNorm inferring `num_features` lazily (`torch.nn.LazyInstanceNorm1d`)."""
    _valid_ranks, _ch_axis, _target_cls = (2, 3), -2, ("nn_norm_pad", "InstanceNorm1d")


class LazyInstanceNorm2d(_LazyInstanceNormBase):
    """2D InstanceNorm inferring `num_features` lazily (`torch.nn.LazyInstanceNorm2d`)."""
    _valid_ranks, _ch_axis, _target_cls = (3, 4), -3, ("nn_norm_pad", "InstanceNorm2d")


class LazyInstanceNorm3d(_LazyInstanceNormBase):
    """3D InstanceNorm inferring `num_features` lazily (`torch.nn.LazyInstanceNorm3d`)."""
    _valid_ranks, _ch_axis, _target_cls = (4, 5), -4, ("nn_adv_layers", "InstanceNorm3d")


def _collect_non_persistent(mod: Module, prefix: str, out: set[str]) -> None:
    inner = getattr(mod, "_inner", None)
    if isinstance(inner, Module):
        _collect_non_persistent(inner, prefix, out)
    for name in getattr(mod, "_non_persistent_buffers_set", ()):
        out.add(f"{prefix}.{name}" if prefix else name)
    for cname, child in mod._iter_children():
        _collect_non_persistent(child, f"{prefix}.{cname}" if prefix else cname, out)


def _lazy_expected_keys(mod: _LazyBase) -> tuple[str, ...]:
    if hasattr(mod, "_expected_keys"):
        return tuple(mod._expected_keys())
    if hasattr(mod, "has_bias"):
        return ("weight", "bias") if mod.has_bias else ("weight",)
    if hasattr(mod, "affine") and hasattr(mod, "track_running_stats"):
        return (("weight", "bias") if mod.affine else ()) + (
            ("running_mean", "running_var") if mod.track_running_stats else ()
        )
    return ()


def _lazy_mat_keys(mod: _LazyBase) -> tuple[str, ...]:
    return ("weight",) if hasattr(mod, "has_bias") else _lazy_expected_keys(mod)


def _collect_uninit_lazy(
    mod: Module, prefix: str, expected: list[str], mat_keys: list[tuple[str, str]] | None = None
) -> None:
    if isinstance(mod, _LazyBase) and mod._inner is None:
        for k in _lazy_expected_keys(mod):
            expected.append(f"{prefix}.{k}" if prefix else k)
        if mat_keys is not None:
            for k in _lazy_mat_keys(mod):
                mat_keys.append((f"{prefix}.{k}" if prefix else k, type(mod).__name__))
        return
    for cname, child in mod._iter_children():
        _collect_uninit_lazy(child, f"{prefix}.{cname}" if prefix else cname, expected, mat_keys)


def _collect_uninit_lazy_keys(mod: Module, prefix: str, out: list[str]) -> None:
    _collect_uninit_lazy(mod, prefix, out, None)


def _snapshot_uninit_lazy(mod: Module, out: list[tuple[_LazyBase, dict[str, Any]]]) -> None:
    if isinstance(mod, _LazyBase) and mod._inner is None:
        attrs: dict[str, Any] = {"_inner": None}
        dim_attr = getattr(mod, "_dim_attr", None)
        names = (dim_attr, *_LAZY_DIM_ATTRS) if isinstance(dim_attr, str) and dim_attr else _LAZY_DIM_ATTRS
        for attr in names:
            if attr in mod.__dict__:
                attrs[attr] = mod.__dict__[attr]
        out.append((mod, attrs))
        return
    for _, child in mod._iter_children():
        _snapshot_uninit_lazy(child, out)


def _restore_lazy_snapshot(snap: list[tuple[_LazyBase, dict[str, Any]]]) -> None:
    for mod, attrs in snap:
        for k, v in attrs.items():
            object.__setattr__(mod, k, v)


def _resolve_to_pair(args: tuple[Any, ...], device: Any, dtype: Any) -> tuple[Any, Any]:
    if len(args) > 2:
        raise _ffi.FireError(f"to() takes at most 2 positional arguments, got {len(args)}", code="INVALID_ARGUMENT")
    if len(args) == 2:
        if device is not None:
            raise _ffi.FireError("Duplicate device argument in to()", code="INVALID_ARGUMENT")
        if dtype is not None:
            raise _ffi.FireError("Duplicate dtype argument in to()", code="INVALID_ARGUMENT")
        return (args[0], args[1])
    return (device, dtype)


def _classify_single_to_arg(a0: Any, target_dev: Any, target_dt: Any) -> tuple[Any, Any]:
    if isinstance(a0, Tensor):
        if target_dev is not None or target_dt is not None:
            raise _ffi.FireError("Cannot combine tensor argument with device/dtype in to()", code="INVALID_ARGUMENT")
        return (a0.device, a0.dtype)
    is_dt = (
        isinstance(a0, _FireDtype)
        or (isinstance(a0, type) and a0 in (float, int, bool, complex))
        or (type(a0).__module__ == "torch" and type(a0).__name__ == "dtype")
    )
    is_dev = (
        isinstance(a0, _FireDevice)
        or (isinstance(a0, int) and not isinstance(a0, bool))
        or isinstance(getattr(a0, "type", None), str)
    )
    if not is_dt and not is_dev:
        key = str(a0).strip().lower()
        is_dt = key in _ffi.DTYPE_TO_CODE or key.startswith(("fire.", "torch."))
    if is_dt:
        if target_dt is not None:
            raise _ffi.FireError("Duplicate dtype argument in to()", code="INVALID_ARGUMENT")
        return (target_dev, a0)
    if target_dev is not None:
        raise _ffi.FireError("Duplicate device argument in to()", code="INVALID_ARGUMENT")
    return (a0, target_dt)


def _install_nn_surface(module_cls: type[Module]) -> None:
    """Upgrades `Module` with `Parameter`/`Buffer` registration, non-persistent buffers, and lazy state loading."""
    global _SURFACE_INSTALLED
    if _SURFACE_INSTALLED:
        return
    _SURFACE_INSTALLED = True
    from .nn_utils_ext import Buffer, Parameter

    orig_setattr, orig_load_sd = module_cls.__setattr__, module_cls.load_state_dict

    def _setattr(self: Module, name: str, value: Any) -> None:
        if not name.startswith("_") and hasattr(self, "__dict__"):
            if isinstance(value, Parameter):
                if "_non_persistent_buffers_set" in self.__dict__:
                    self.__dict__["_non_persistent_buffers_set"].discard(name)
                self.register_parameter(name, value)
                return
            if isinstance(value, Buffer):
                self.register_buffer(name, value, persistent=value.persistent)
                return
        orig_setattr(self, name, value)

    def _register_buffer(self: Module, name: str, value: Tensor | None, persistent: bool = True) -> None:
        if "_param_names" in self.__dict__:
            self.__dict__["_param_names"].discard(name)
        self.__dict__.setdefault("_buffers_set", set()).add(name)
        if not persistent:
            self.__dict__.setdefault("_non_persistent_buffers_set", set()).add(name)
        elif "_non_persistent_buffers_set" in self.__dict__:
            self.__dict__["_non_persistent_buffers_set"].discard(name)
        object.__setattr__(self, name, value)

    def _state_dict(self: Module) -> dict[str, Tensor]:
        non_p: set[str] = set()
        _collect_non_persistent(self, "", non_p)
        state: dict[str, Tensor] = {k: v for k, v in self.named_parameters()}
        for k, v in self.named_buffers():
            if k not in non_p:
                state[k] = v
        return state

    def _load_state_dict(self: Module, state: Mapping[str, Tensor], strict: bool = True) -> dict[str, list[str]]:
        snap: list[tuple[_LazyBase, dict[str, Any]]] = []
        _snapshot_uninit_lazy(self, snap)
        try:
            self._materialize_lazy_tree(state)
            uninit: list[str] = []
            mat_keys: list[tuple[str, str]] = []
            _collect_uninit_lazy(self, "", uninit, mat_keys)
            for k, cls_name in mat_keys:
                if k in state:
                    sh = getattr(state[k], "shape", None)
                    raise _ffi.FireError(
                        f"load_state_dict shape mismatch for '{k}': invalid shape {sh} for {cls_name}",
                        code="SHAPE_MISMATCH",
                    )
            if uninit:
                current = self.state_dict()
                missing = [k for k in current if k not in state] + [k for k in uninit if k not in state]
                unexpected = [k for k in state if k not in current and k not in uninit]
                if strict and (missing or unexpected):
                    raise _ffi.FireError(
                        f"load_state_dict(strict=True) failed: missing={missing}, unexpected={unexpected}",
                        code="INVALID_ARGUMENT",
                    )
                for k in uninit:
                    if k in state:
                        raise _ffi.FireError(
                            f"load_state_dict cannot load '{k}' for uninitialized lazy module",
                            code="SHAPE_MISMATCH",
                        )
            res = orig_load_sd(self, state, strict=strict)
            for k in uninit:
                if k not in state and k not in res["missing_keys"]:
                    res["missing_keys"].append(k)
            return res
        except BaseException:
            _restore_lazy_snapshot(snap)
            raise

    def _to(self: Module, *args: Any, device: Any = None, dtype: Any = None) -> Module:
        dev_arg, dt_arg = _resolve_to_pair(args, device, dtype)
        fwd_args: tuple[Any, ...] = () if len(args) == 2 else args
        buf_names, pruned = self._buffer_names(), getattr(self, "_pruned_attrs", ())
        with memory.no_grad():
            for name, val in list(getattr(self, "__dict__", {}).items()):
                if not name.startswith("_") and name not in pruned and isinstance(val, Tensor):
                    moved = val.detach().to(*fwd_args, device=dev_arg, dtype=dt_arg)
                    if isinstance(val, Parameter):
                        setattr(self, name, Parameter(moved, requires_grad=val.requires_grad))
                    elif isinstance(val, Buffer):
                        setattr(self, name, Buffer(moved, persistent=val.persistent))
                    else:
                        setattr(
                            self, name,
                            moved.requires_grad_(True) if (val.requires_grad and name not in buf_names) else moved,
                        )
            for _, child in self._iter_children():
                child.to(*fwd_args, device=dev_arg, dtype=dt_arg)
        for name in pruned:
            orig, mask = getattr(self, f"{name}_orig", None), getattr(self, f"{name}_mask", None)
            if isinstance(orig, Tensor) and isinstance(mask, Tensor):
                object.__setattr__(self, name, orig * mask.detach())
        return self

    def _lazy_to(self: _LazyBase, *args: Any, device: Any = None, dtype: Any = None) -> _LazyBase:
        target_dev, target_dt = _resolve_to_pair(args, device, dtype)
        if len(args) == 1 and args[0] is not None:
            target_dev, target_dt = _classify_single_to_arg(args[0], target_dev, target_dt)
        new_dev = None if target_dev is None else str(normalize_device(target_dev))
        new_dt = None if target_dt is None else str(normalize_dtype(target_dt))
        if self._inner is not None:
            fwd_args: tuple[Any, ...] = () if len(args) == 2 else args
            dev_kw, dt_kw = (args[0], args[1]) if len(args) == 2 else (device, dtype)
            self._inner.to(*fwd_args, device=dev_kw, dtype=dt_kw)
        if new_dev is not None:
            self._device = new_dev
        if new_dt is not None:
            self._dtype = new_dt
        return self

    module_cls.__setattr__ = _setattr  # type: ignore[method-assign]
    module_cls.register_buffer = _register_buffer  # type: ignore[method-assign]
    module_cls.state_dict = _state_dict  # type: ignore[method-assign]
    module_cls.load_state_dict = _load_state_dict  # type: ignore[method-assign]
    module_cls.to = _to  # type: ignore[method-assign]
    _LazyBase.load_state_dict = _load_state_dict  # type: ignore[method-assign]
    _LazyBase.to = _lazy_to  # type: ignore[method-assign]
    nn_mod = sys.modules.get(module_cls.__module__)
    if nn_mod is not None and not hasattr(nn_mod, "__path__"):
        nn_mod.__path__ = []  # type: ignore[attr-defined]


__all__ = [
    "_LazyDimBase", "_LazyConvTransposeBase",
    "LazyConvTranspose1d", "LazyConvTranspose2d", "LazyConvTranspose3d",
    "_LazyInstanceNormBase", "LazyInstanceNorm1d", "LazyInstanceNorm2d", "LazyInstanceNorm3d",
    "_collect_non_persistent", "_collect_uninit_lazy_keys", "_install_nn_surface",
]
