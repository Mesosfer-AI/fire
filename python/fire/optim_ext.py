"""Native Rust Wave 8 optimizers (`Adam`, `RMSprop`, `Adagrad`, `Adadelta`, `NAdam`, `RAdam`,
`Adafactor`), SWA/EMA `AveragedModel`, `LBFGS`, and `clip_grad_value_`."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from . import _ffi
from ._lbfgs import LBFGS
from .nn import Module
from .optim import _GroupedOptimizer, _normalize_param_groups
from .tensor import Tensor


def clip_grad_value_(parameters: Iterable[Tensor], clip_value: float) -> None:
    """Clips gradients of `parameters` elementwise to `[-clip_value, +clip_value]` in-place."""
    params = list(parameters)
    arr, count = _ffi.handle_array([p.handle for p in params])
    _ffi.check_status(_ffi.get_lib().fire_clip_grad_value_(arr, count, float(clip_value)))


def _build_group_handles(groups: list[dict[str, Any]], ctor: Any, free_fn: Any) -> list[int]:
    handles: list[int] = []
    try:
        for g in groups:
            arr, count = _ffi.handle_array([p.handle for p in g["params"]])
            handles.append(_ffi.check_handle(ctor(arr, count, g)))
    except Exception:
        for h in handles:
            free_fn(h)
        raise
    return handles


class Adam(_GroupedOptimizer):
    """Adaptive moment estimation (`Adam`) matching `torch.optim.Adam`."""

    _free_fn = "fire_adam_free"
    _step_fn = "fire_adam_step"
    _zero_fn = "fire_adam_zero_grad"
    _set_lr_fn = "fire_adam_set_lr"
    _MOMENTUM_KIND = 4

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
    ) -> None:
        defaults = {
            "lr": float(lr), "betas": (float(betas[0]), float(betas[1])), "eps": float(eps),
            "weight_decay": float(weight_decay), "amsgrad": bool(amsgrad), "maximize": bool(maximize),
        }
        groups = _normalize_param_groups(params, defaults)
        lib = _ffi.get_lib()
        handles = _build_group_handles(
            groups,
            lambda arr, cnt, g: lib.fire_adam_new(
                arr, cnt, float(g["lr"]), float(g["betas"][0]), float(g["betas"][1]),
                float(g["eps"]), float(g["weight_decay"]), int(bool(g["amsgrad"])), int(bool(g["maximize"])),
            ),
            lib.fire_adam_free,
        )
        super().__init__(groups, handles)


class RMSprop(_GroupedOptimizer):
    """RMSprop optimizer matching `torch.optim.RMSprop`."""

    _free_fn = "fire_rmsprop_free"
    _step_fn = "fire_rmsprop_step"
    _zero_fn = "fire_rmsprop_zero_grad"
    _set_lr_fn = "fire_rmsprop_set_lr"
    _MOMENTUM_KIND = 5

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ) -> None:
        defaults = {
            "lr": float(lr), "alpha": float(alpha), "eps": float(eps),
            "weight_decay": float(weight_decay), "momentum": float(momentum), "centered": bool(centered),
        }
        groups = _normalize_param_groups(params, defaults)
        lib = _ffi.get_lib()
        handles = _build_group_handles(
            groups,
            lambda arr, cnt, g: lib.fire_rmsprop_new(
                arr, cnt, float(g["lr"]), float(g["alpha"]), float(g["eps"]),
                float(g["weight_decay"]), float(g["momentum"]), int(bool(g["centered"])),
            ),
            lib.fire_rmsprop_free,
        )
        super().__init__(groups, handles)


class Adagrad(_GroupedOptimizer):
    """Adagrad optimizer matching `torch.optim.Adagrad`."""

    _free_fn = "fire_adagrad_free"
    _step_fn = "fire_adagrad_step"
    _zero_fn = "fire_adagrad_zero_grad"
    _set_lr_fn = "fire_adagrad_set_lr"

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-2,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        initial_accumulator_value: float = 0.0,
        eps: float = 1e-10,
    ) -> None:
        defaults = {
            "lr": float(lr), "lr_decay": float(lr_decay), "weight_decay": float(weight_decay),
            "initial_accumulator_value": float(initial_accumulator_value), "eps": float(eps),
        }
        groups = _normalize_param_groups(params, defaults)
        lib = _ffi.get_lib()
        handles = _build_group_handles(
            groups,
            lambda arr, cnt, g: lib.fire_adagrad_new(
                arr, cnt, float(g["lr"]), float(g["lr_decay"]), float(g["weight_decay"]),
                float(g["initial_accumulator_value"]), float(g["eps"]),
            ),
            lib.fire_adagrad_free,
        )
        super().__init__(groups, handles)


class Adadelta(_GroupedOptimizer):
    """Adadelta optimizer matching `torch.optim.Adadelta`."""

    _free_fn = "fire_adadelta_free"
    _step_fn = "fire_adadelta_step"
    _zero_fn = "fire_adadelta_zero_grad"
    _set_lr_fn = "fire_adadelta_set_lr"

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1.0,
        rho: float = 0.9,
        eps: float = 1e-6,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = {"lr": float(lr), "rho": float(rho), "eps": float(eps), "weight_decay": float(weight_decay)}
        groups = _normalize_param_groups(params, defaults)
        lib = _ffi.get_lib()
        handles = _build_group_handles(
            groups,
            lambda arr, cnt, g: lib.fire_adadelta_new(
                arr, cnt, float(g["lr"]), float(g["rho"]), float(g["eps"]), float(g["weight_decay"]),
            ),
            lib.fire_adadelta_free,
        )
        super().__init__(groups, handles)


class NAdam(_GroupedOptimizer):
    """Nesterov-accelerated Adam (`NAdam`) matching `torch.optim.NAdam`."""

    _free_fn = "fire_nadam_free"
    _step_fn = "fire_nadam_step"
    _zero_fn = "fire_nadam_zero_grad"
    _set_lr_fn = "fire_nadam_set_lr"
    _MOMENTUM_KIND = 6

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 2e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum_decay: float = 4e-3,
        decoupled_weight_decay: bool = False,
    ) -> None:
        defaults = {
            "lr": float(lr), "betas": (float(betas[0]), float(betas[1])), "eps": float(eps),
            "weight_decay": float(weight_decay), "momentum_decay": float(momentum_decay),
            "decoupled_weight_decay": bool(decoupled_weight_decay),
        }
        groups = _normalize_param_groups(params, defaults)
        lib = _ffi.get_lib()
        handles = _build_group_handles(
            groups,
            lambda arr, cnt, g: lib.fire_nadam_new(
                arr, cnt, float(g["lr"]), float(g["betas"][0]), float(g["betas"][1]),
                float(g["eps"]), float(g["weight_decay"]), float(g["momentum_decay"]),
                int(bool(g["decoupled_weight_decay"])),
            ),
            lib.fire_nadam_free,
        )
        super().__init__(groups, handles)


class RAdam(_GroupedOptimizer):
    """Rectified Adam (`RAdam`) matching `torch.optim.RAdam`."""

    _free_fn = "fire_radam_free"
    _step_fn = "fire_radam_step"
    _zero_fn = "fire_radam_zero_grad"
    _set_lr_fn = "fire_radam_set_lr"
    _MOMENTUM_KIND = 7

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decoupled_weight_decay: bool = False,
    ) -> None:
        defaults = {
            "lr": float(lr), "betas": (float(betas[0]), float(betas[1])), "eps": float(eps),
            "weight_decay": float(weight_decay), "decoupled_weight_decay": bool(decoupled_weight_decay),
        }
        groups = _normalize_param_groups(params, defaults)
        lib = _ffi.get_lib()
        handles = _build_group_handles(
            groups,
            lambda arr, cnt, g: lib.fire_radam_new(
                arr, cnt, float(g["lr"]), float(g["betas"][0]), float(g["betas"][1]),
                float(g["eps"]), float(g["weight_decay"]), int(bool(g["decoupled_weight_decay"])),
            ),
            lib.fire_radam_free,
        )
        super().__init__(groups, handles)


class Adafactor(_GroupedOptimizer):
    """Memory-efficient Adafactor optimizer matching `torch.optim.Adafactor`."""

    _free_fn = "fire_adafactor_free"
    _step_fn = "fire_adafactor_step"
    _zero_fn = "fire_adafactor_zero_grad"
    _set_lr_fn = "fire_adafactor_set_lr"

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-2,
        beta2_decay: float = -0.8,
        eps: tuple[float, float] = (1e-30, 1e-3),
        d: float = 1.0,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = {
            "lr": float(lr), "beta2_decay": float(beta2_decay),
            "eps": (float(eps[0]), float(eps[1])), "d": float(d), "weight_decay": float(weight_decay),
        }
        groups = _normalize_param_groups(params, defaults)
        lib = _ffi.get_lib()
        handles = _build_group_handles(
            groups,
            lambda arr, cnt, g: lib.fire_adafactor_new(
                arr, cnt, float(g["lr"]), float(g["beta2_decay"]),
                float(g["eps"][0]), float(g["eps"][1]), float(g["d"]), float(g["weight_decay"]),
            ),
            lib.fire_adafactor_free,
        )
        super().__init__(groups, handles)


class AveragedModel:
    """SWA / EMA parameter averager backed by native `fire_averaged_model_*` handles."""

    __slots__ = ("_handle", "_num_params", "_is_ema", "_decay")

    def __init__(
        self,
        model_or_params: Module | Iterable[Tensor],
        *,
        decay: float | None = None,
    ) -> None:
        params = model_or_params.parameters() if isinstance(model_or_params, Module) else list(model_or_params)
        self._num_params = len(params)
        self._is_ema = decay is not None
        self._decay = 0.0 if decay is None else float(decay)
        arr, count = _ffi.handle_array([p.handle for p in params])
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_averaged_model_new(arr, count, int(self._is_ema), self._decay)
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_averaged_model_free(h)
            except Exception:
                pass

    def update_parameters(self, model_or_params: Module | Iterable[Tensor]) -> None:
        params = model_or_params.parameters() if isinstance(model_or_params, Module) else list(model_or_params)
        arr, count = _ffi.handle_array([p.handle for p in params])
        _ffi.check_status(_ffi.get_lib().fire_averaged_model_update(self._handle, arr, count))

    def copy_to(self, model_or_params: Module | Iterable[Tensor]) -> None:
        params = model_or_params.parameters() if isinstance(model_or_params, Module) else list(model_or_params)
        arr, count = _ffi.handle_array([p.handle for p in params])
        _ffi.check_status(_ffi.get_lib().fire_averaged_model_copy_to(self._handle, arr, count))

    def averaged_parameters(self) -> list[Tensor]:
        lib = _ffi.get_lib()
        return [Tensor._from_handle(lib.fire_averaged_model_get_param(self._handle, i)) for i in range(self._num_params)]


__all__ = [
    "Adam", "RMSprop", "Adagrad", "Adadelta", "NAdam", "RAdam", "Adafactor",
    "AveragedModel", "LBFGS", "clip_grad_value_",
]
