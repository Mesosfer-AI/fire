"""Native Rust optimizers (`AdamW`, `AdamW8bit`, `SGD`, `Muon`), clipping, and LR schedulers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from ctypes import byref, c_double
import math
from typing import Any, Iterable, Sequence

from . import _ffi
from ._muon_cuda import install_multi_muon
from ._optim_cuda import adamw_load_state_dict, adamw_state_dict, install_fused_adamw, install_multi_adamw
from .tensor import Tensor


def _normalize_param_groups(
    params: Iterable[Tensor] | Sequence[dict[str, Any]],
    defaults: dict[str, Any],
) -> list[dict[str, Any]]:
    items = list(params)
    if not items:
        return [{**defaults, "params": []}]
    if isinstance(items[0], dict):
        groups: list[dict[str, Any]] = []
        for raw in items:
            if not isinstance(raw, dict) or "params" not in raw:
                raise _ffi.FireError("Each param group must be a dict containing 'params'", code="INVALID_ARGUMENT")
            g = dict(defaults)
            g.update(raw)
            g["params"] = list(raw["params"])
            groups.append(g)
        return groups
    return [{**defaults, "params": items}]


class _GroupedOptimizer:
    """Shared base managing per-group native optimizer handles and parameter lifetimes."""

    _free_fn: str = ""
    _step_fn: str = ""
    _zero_fn: str = ""
    _set_lr_fn: str = ""
    _MOMENTUM_KIND: int | None = None

    def __init__(self, groups: list[dict[str, Any]], handles: list[int]) -> None:
        self._param_groups = groups
        self._handles = handles
        self._handle = handles[0] if handles else 0
        self._params = [p for g in groups for p in g["params"]]

    def __del__(self) -> None:
        handles = getattr(self, "_handles", None)
        if handles:
            self._handles = []
            self._handle = 0
            try:
                fn = getattr(_ffi.get_lib(), self._free_fn)
                for h in handles:
                    if h:
                        fn(h)
            except Exception:
                pass

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self._param_groups

    @property
    def params(self) -> list[Tensor]:
        return list(self._params)

    @property
    def lr(self) -> float:
        return float(self._param_groups[0]["lr"]) if self._param_groups else 0.0

    def set_lr(self, lr: float, group_idx: int | None = None) -> None:
        val = float(lr)
        fn = getattr(_ffi.get_lib(), self._set_lr_fn)
        indices = range(len(self._handles)) if group_idx is None else [int(group_idx)]
        for i in indices:
            self._param_groups[i]["lr"] = val
            _ffi.check_status(fn(self._handles[i], val))

    def set_momentum(self, value: float, group_idx: int = 0) -> None:
        idx = int(group_idx)
        if idx < 0 or idx >= len(self._handles):
            raise _ffi.FireError(f"Invalid param group index {idx}", code="INVALID_ARGUMENT")
        val = float(value)
        if self._MOMENTUM_KIND is not None:
            _ffi.check_status(_ffi.get_lib().fire_optim_set_momentum(self._MOMENTUM_KIND, self._handles[idx], val))
        g = self._param_groups[idx]
        if "momentum" in g:
            g["momentum"] = val
        elif "betas" in g:
            g["betas"] = (val, *g["betas"][1:])

    def step(self) -> None:
        fn = getattr(_ffi.get_lib(), self._step_fn)
        for h in self._handles:
            _ffi.check_status(fn(h))

    def zero_grad(self) -> None:
        fn = getattr(_ffi.get_lib(), self._zero_fn)
        for h in self._handles:
            _ffi.check_status(fn(h))


class AdamW(_GroupedOptimizer):
    """Decoupled AdamW optimizer with parameter-group support matching `torch.optim.AdamW`."""

    _free_fn = "fire_adamw_free"
    _step_fn = "fire_adamw_step"
    _zero_fn = "fire_adamw_zero_grad"
    _set_lr_fn = "fire_adamw_set_lr"
    _MOMENTUM_KIND = 1

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = {"lr": float(lr), "betas": (float(betas[0]), float(betas[1])), "eps": float(eps), "weight_decay": float(weight_decay)}
        groups = _normalize_param_groups(params, defaults)
        handles: list[int] = []
        try:
            for g in groups:
                arr, count = _ffi.handle_array([p.handle for p in g["params"]])
                b1, b2 = g["betas"]
                h = _ffi.check_handle(
                    _ffi.get_lib().fire_adamw_new(arr, count, float(g["lr"]), float(b1), float(b2), float(g["eps"]), float(g["weight_decay"]))
                )
                handles.append(h)
        except Exception:
            for h in handles:
                _ffi.get_lib().fire_adamw_free(h)
            raise
        super().__init__(groups, handles)

    @property
    def state_bytes(self) -> int:
        lib = _ffi.get_lib()
        return sum(_ffi.check_nonneg(lib.fire_adamw_state_bytes(h)) for h in self._handles)

    def step(self, closure: Callable[[], Any] | None = None, *, grad_scale: float = 1.0) -> Any:
        loss = None
        if closure is not None:
            from .autograd_ext import enable_grad
            with enable_grad():
                loss = closure()
        gs = float(grad_scale)
        if not math.isfinite(gs):
            raise _ffi.FireError(f"AdamW.step grad_scale must be finite, got {grad_scale!r}", code="INVALID_ARGUMENT")
        lib = _ffi.get_lib()
        if gs != 1.0:
            for h in self._handles:
                _ffi.check_status(lib.fire_adamw_step_scaled(h, gs))
        else:
            for h in self._handles:
                _ffi.check_status(lib.fire_adamw_step(h))
        return loss

    def state_dict(self) -> dict[str, Any]:
        return adamw_state_dict(self)

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        adamw_load_state_dict(self, state_dict)


class AdamW8bit:
    """Block-wise 8-bit quantized AdamW optimizer (~4x lower optimizer state memory)."""

    __slots__ = ("_handle", "_params")
    _MOMENTUM_KIND = 2

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self._params = list(params)
        arr, count = _ffi.handle_array([p.handle for p in self._params])
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_adamw8bit_new(
                arr, count, float(lr), float(betas[0]), float(betas[1]), float(eps), float(weight_decay)
            )
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_adamw8bit_free(h)
            except Exception:
                pass

    def step(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_adamw8bit_step(self._handle))

    def zero_grad(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_adamw8bit_zero_grad(self._handle))

    def set_momentum(self, value: float, group_idx: int = 0) -> None:
        if int(group_idx) != 0:
            raise _ffi.FireError(f"Invalid param group index {group_idx}", code="INVALID_ARGUMENT")
        _ffi.check_status(_ffi.get_lib().fire_optim_set_momentum(self._MOMENTUM_KIND, self._handle, float(value)))

    @property
    def state_bytes(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_adamw8bit_state_bytes(self._handle))


class SGD(_GroupedOptimizer):
    """Stochastic Gradient Descent with momentum, Nesterov acceleration, weight decay, and param groups."""

    _free_fn = "fire_sgd_free"
    _step_fn = "fire_sgd_step"
    _zero_fn = "fire_sgd_zero_grad"
    _set_lr_fn = "fire_sgd_set_lr"
    _MOMENTUM_KIND = 0

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        defaults = {"lr": float(lr), "momentum": float(momentum), "weight_decay": float(weight_decay), "nesterov": bool(nesterov)}
        groups = _normalize_param_groups(params, defaults)
        handles: list[int] = []
        try:
            for g in groups:
                arr, count = _ffi.handle_array([p.handle for p in g["params"]])
                h = _ffi.check_handle(
                    _ffi.get_lib().fire_sgd_new_ext(
                        arr, count, float(g["lr"]), float(g["momentum"]), float(g["weight_decay"]), int(bool(g["nesterov"]))
                    )
                )
                handles.append(h)
        except Exception:
            for h in handles:
                _ffi.get_lib().fire_sgd_free(h)
            raise
        super().__init__(groups, handles)


class Muon(_GroupedOptimizer):
    """Momentum Orthogonalized by Newton-Schulz (Muon) optimizer matching `torch.optim.Muon`."""

    _free_fn = "fire_muon_free"
    _step_fn = "fire_muon_step"
    _zero_fn = "fire_muon_zero_grad"
    _set_lr_fn = "fire_muon_set_lr"
    _MOMENTUM_KIND = 3

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 0.02,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        adjust_lr_fn: str = "original",
    ) -> None:
        adj_key = str(adjust_lr_fn).strip().lower()
        if adj_key not in _ffi.ADJUST_LR_TO_CODE:
            raise _ffi.FireError(f"Unknown Muon adjust_lr_fn '{adjust_lr_fn}'", code="INVALID_ARGUMENT")
        defaults = {
            "lr": float(lr), "weight_decay": float(weight_decay), "momentum": float(momentum),
            "nesterov": bool(nesterov), "ns_steps": int(ns_steps), "eps": float(eps), "adjust_lr_fn": adj_key,
        }
        groups = _normalize_param_groups(params, defaults)
        handles: list[int] = []
        try:
            for g in groups:
                code = _ffi.ADJUST_LR_TO_CODE.get(str(g["adjust_lr_fn"]).strip().lower())
                if code is None:
                    raise _ffi.FireError(f"Unknown Muon adjust_lr_fn '{g['adjust_lr_fn']}'", code="INVALID_ARGUMENT")
                arr, count = _ffi.handle_array([p.handle for p in g["params"]])
                h = _ffi.check_handle(
                    _ffi.get_lib().fire_muon_new(
                        arr, count, float(g["lr"]), float(g["weight_decay"]), float(g["momentum"]),
                        int(bool(g["nesterov"])), int(g["ns_steps"]), float(g["eps"]), code,
                    )
                )
                handles.append(h)
        except Exception:
            for h in handles:
                _ffi.get_lib().fire_muon_free(h)
            raise
        super().__init__(groups, handles)

    @property
    def state_bytes(self) -> int:
        lib = _ffi.get_lib()
        return sum(_ffi.check_nonneg(lib.fire_muon_state_bytes(h)) for h in self._handles)


def clip_grad_norm_(parameters: Iterable[Tensor], max_norm: float, norm_type: float | str = 2.0) -> float:
    """Clips global gradient norm in-place across `parameters`, returning pre-clip total norm."""
    params = list(parameters)
    nt = float("inf") if isinstance(norm_type, str) and norm_type.strip().lower() == "inf" else float(norm_type)
    arr, count = _ffi.handle_array([p.handle for p in params])
    out_norm = c_double(0.0)
    _ffi.check_status(_ffi.get_lib().fire_clip_grad_norm_ext(arr, count, float(max_norm), nt, byref(out_norm)))
    return float(out_norm.value)


def clip_grad_value_(parameters: Iterable[Tensor], clip_value: float) -> None:
    """Clips gradients elementwise to `[-clip_value, +clip_value]` in-place."""
    params = list(parameters)
    arr, count = _ffi.handle_array([p.handle for p in params])
    _ffi.check_status(_ffi.get_lib().fire_clip_grad_value(arr, count, float(clip_value)))


class _LRScheduler:
    """Base learning rate scheduler matching PyTorch's `step()` / `get_last_lr()` protocol."""

    def __init__(self, optimizer: _GroupedOptimizer) -> None:
        self.optimizer = optimizer
        for g in optimizer.param_groups:
            g.setdefault("initial_lr", float(g["lr"]))
        self.base_lrs = [float(g["initial_lr"]) for g in optimizer.param_groups]
        self.last_epoch = 0
        self._last_lr = list(self.base_lrs)

    def get_lr(self) -> list[float]:
        raise NotImplementedError

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    def step(self) -> None:
        self.last_epoch += 1
        lrs = self.get_lr()
        for idx, lr in enumerate(lrs):
            self.optimizer.set_lr(lr, group_idx=idx)
        self._last_lr = list(lrs)


class LinearLR(_LRScheduler):
    """Linearly interpolates learning rate factor from `start_factor` to `end_factor` over `total_iters`."""

    def __init__(
        self,
        optimizer: _GroupedOptimizer,
        start_factor: float = 1.0 / 3.0,
        end_factor: float = 1.0,
        total_iters: int = 5,
    ) -> None:
        if total_iters < 1:
            raise _ffi.FireError("LinearLR total_iters must be >= 1", code="INVALID_ARGUMENT")
        self.start_factor = float(start_factor)
        self.end_factor = float(end_factor)
        self.total_iters = int(total_iters)
        super().__init__(optimizer)
        init_lrs = [float(g["lr"]) * self.start_factor for g in self.optimizer.param_groups]
        for idx, lr in enumerate(init_lrs):
            self.optimizer.set_lr(lr, group_idx=idx)
        self._last_lr = init_lrs

    def get_lr(self) -> list[float]:
        if self.last_epoch == 0:
            return [float(g["lr"]) * self.start_factor for g in self.optimizer.param_groups]
        if self.last_epoch > self.total_iters:
            return [float(g["lr"]) for g in self.optimizer.param_groups]
        prev = self.start_factor + (self.end_factor - self.start_factor) * ((self.last_epoch - 1) / self.total_iters)
        cur = self.start_factor + (self.end_factor - self.start_factor) * (self.last_epoch / self.total_iters)
        if prev == 0.0:
            return [base * cur for base in self.base_lrs]
        ratio = cur / prev
        return [float(g["lr"]) * ratio for g in self.optimizer.param_groups]


class CosineAnnealingLR(_LRScheduler):
    """Cosine annealing LR decay down to `eta_min` over `T_max` steps."""

    def __init__(self, optimizer: _GroupedOptimizer, T_max: int, eta_min: float = 0.0) -> None:
        if T_max < 1:
            raise _ffi.FireError("CosineAnnealingLR T_max must be >= 1", code="INVALID_ARGUMENT")
        self.T_max = int(T_max)
        self.eta_min = float(eta_min)
        super().__init__(optimizer)
        self._last_lr = [float(g["lr"]) for g in self.optimizer.param_groups]

    def get_lr(self) -> list[float]:
        if self.last_epoch == 0:
            return [float(g["lr"]) for g in self.optimizer.param_groups]
        if self.last_epoch == 1:
            c = 0.5 * (1.0 + math.cos(math.pi / self.T_max))
            return [self.eta_min + (float(g["lr"]) - self.eta_min) * c for g in self.optimizer.param_groups]
        if (self.last_epoch - 1 - self.T_max) % (2 * self.T_max) == 0:
            c = 0.5 * (1.0 - math.cos(math.pi / self.T_max))
            return [float(g["lr"]) + (base - self.eta_min) * c for base, g in zip(self.base_lrs, self.optimizer.param_groups)]
        num = 1.0 + math.cos(math.pi * self.last_epoch / self.T_max)
        den = 1.0 + math.cos(math.pi * (self.last_epoch - 1) / self.T_max)
        ratio = num / den
        return [self.eta_min + (float(g["lr"]) - self.eta_min) * ratio for g in self.optimizer.param_groups]


class StepLR(_LRScheduler):
    """Decays learning rate by `gamma` every `step_size` steps."""

    def __init__(self, optimizer: _GroupedOptimizer, step_size: int, gamma: float = 0.1) -> None:
        if step_size < 1:
            raise _ffi.FireError("StepLR step_size must be >= 1", code="INVALID_ARGUMENT")
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        super().__init__(optimizer)
        self._last_lr = [float(g["lr"]) for g in self.optimizer.param_groups]

    def get_lr(self) -> list[float]:
        if self.last_epoch == 0 or self.last_epoch % self.step_size != 0:
            return [float(g["lr"]) for g in self.optimizer.param_groups]
        return [float(g["lr"]) * self.gamma for g in self.optimizer.param_groups]


__all__ = [
    "AdamW", "AdamW8bit", "SGD", "Muon",
    "clip_grad_norm_", "clip_grad_value_",
    "LinearLR", "CosineAnnealingLR", "StepLR",
    "install_fused_adamw", "install_multi_adamw", "install_multi_muon",
]
