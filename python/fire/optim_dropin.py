"""Wave 11 native Rust optimizers (`Adamax`, `ASGD`, `Rprop`, `SparseAdam`) matching PyTorch 2.14.1."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from . import _ffi
from .optim import _GroupedOptimizer, _normalize_param_groups
from .optim_ext import _build_group_handles
from .tensor import Tensor


class _DropinOptimizer(_GroupedOptimizer):
    """Shared base adding `state_dict()` / `load_state_dict()` to Wave 11 native optimizers."""

    def __init__(self, groups: list[dict[str, Any]], handles: list[int]) -> None:
        super().__init__(groups, handles)
        self._state: dict[Any, Any] = {}

    def _new_group_handle(self, arr: Any, cnt: int, g: dict[str, Any]) -> int:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        groups_out: list[dict[str, Any]] = []
        offset = 0
        for g in self._param_groups:
            n = len(g["params"])
            entry: dict[str, Any] = {
                k: (tuple(v) if isinstance(v, (list, tuple)) else v)
                for k, v in g.items() if k != "params"
            }
            entry["params"] = list(range(offset, offset + n))
            groups_out.append(entry)
            offset += n
        return {"state": dict(self._state), "param_groups": groups_out}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not isinstance(state_dict, dict) or "param_groups" not in state_dict:
            raise _ffi.FireError("load_state_dict expects a dict containing 'param_groups'", code="INVALID_ARGUMENT")
        saved_groups = list(state_dict["param_groups"])
        if len(saved_groups) != len(self._param_groups):
            raise _ffi.FireError(
                f"loaded state dict has {len(saved_groups)} param groups, expected {len(self._param_groups)}",
                code="INVALID_ARGUMENT",
            )
        updated: list[dict[str, Any]] = []
        rebuild_idxs: list[int] = []
        for idx, (cur_g, saved_g) in enumerate(zip(self._param_groups, saved_groups)):
            if not isinstance(saved_g, dict):
                raise _ffi.FireError(f"param_groups[{idx}] must be a dict", code="INVALID_ARGUMENT")
            if "params" in saved_g and len(saved_g["params"]) != len(cur_g["params"]):
                raise _ffi.FireError(
                    f"loaded state dict param_groups[{idx}] has {len(saved_g['params'])} params, expected {len(cur_g['params'])}",
                    code="INVALID_ARGUMENT",
                )
            ng = dict(cur_g)
            non_lr_changed = False
            for k, v in saved_g.items():
                if k == "params":
                    continue
                nv = tuple(float(x) for x in v) if isinstance(cur_g.get(k), tuple) else (
                    bool(v) if isinstance(cur_g.get(k), bool) else (float(v) if isinstance(cur_g.get(k), float) else v)
                )
                if k not in ("lr", "initial_lr") and ng.get(k) != nv:
                    non_lr_changed = True
                ng[k] = nv
            updated.append(ng)
            if non_lr_changed:
                rebuild_idxs.append(idx)
        free_fn = getattr(_ffi.get_lib(), self._free_fn)
        new_handles: dict[int, int] = {}
        try:
            for idx in rebuild_idxs:
                g = updated[idx]
                arr, cnt = _ffi.handle_array([p.handle for p in g["params"]])
                new_handles[idx] = _ffi.check_handle(self._new_group_handle(arr, cnt, g))
        except Exception:
            for h in new_handles.values():
                free_fn(h)
            raise
        for idx, new_h in new_handles.items():
            old_h = self._handles[idx]
            self._handles[idx] = new_h
            if old_h:
                free_fn(old_h)
        self._handle = self._handles[0] if self._handles else 0
        self._param_groups = updated
        for idx, g in enumerate(self._param_groups):
            if idx not in new_handles and "lr" in g:
                self.set_lr(float(g["lr"]), group_idx=idx)
        if "state" in state_dict and isinstance(state_dict["state"], dict):
            self._state = dict(state_dict["state"])


class Adamax(_DropinOptimizer):
    """Infinity-norm Adam variant (`Adamax`) matching `torch.optim.Adamax`."""

    _free_fn = "fire_adamax_free"
    _step_fn = "fire_adamax_step"
    _zero_fn = "fire_adamax_zero_grad"
    _set_lr_fn = "fire_adamax_set_lr"
    _MOMENTUM_KIND = 8

    def _new_group_handle(self, arr: Any, cnt: int, g: dict[str, Any]) -> int:
        return _ffi.get_lib().fire_adamax_new(
            arr, cnt, float(g["lr"]), float(g["betas"][0]), float(g["betas"][1]),
            float(g["eps"]), float(g["weight_decay"]), int(bool(g["maximize"])),
        )

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 2e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        maximize: bool = False,
    ) -> None:
        defaults = {
            "lr": float(lr), "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps), "weight_decay": float(weight_decay), "maximize": bool(maximize),
        }
        groups = _normalize_param_groups(params, defaults)
        handles = _build_group_handles(groups, self._new_group_handle, _ffi.get_lib().fire_adamax_free)
        super().__init__(groups, handles)


class ASGD(_DropinOptimizer):
    """Averaged Stochastic Gradient Descent (`ASGD`) matching `torch.optim.ASGD`."""

    _free_fn = "fire_asgd_free"
    _step_fn = "fire_asgd_step"
    _zero_fn = "fire_asgd_zero_grad"
    _set_lr_fn = "fire_asgd_set_lr"

    def _new_group_handle(self, arr: Any, cnt: int, g: dict[str, Any]) -> int:
        return _ffi.get_lib().fire_asgd_new(
            arr, cnt, float(g["lr"]), float(g["lambd"]), float(g["alpha"]),
            float(g["t0"]), float(g["weight_decay"]), int(bool(g["maximize"])),
        )

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-2,
        lambd: float = 1e-4,
        alpha: float = 0.75,
        t0: float = 1e6,
        weight_decay: float = 0.0,
        *,
        maximize: bool = False,
    ) -> None:
        defaults = {
            "lr": float(lr), "lambd": float(lambd), "alpha": float(alpha),
            "t0": float(t0), "weight_decay": float(weight_decay), "maximize": bool(maximize),
        }
        groups = _normalize_param_groups(params, defaults)
        handles = _build_group_handles(groups, self._new_group_handle, _ffi.get_lib().fire_asgd_free)
        super().__init__(groups, handles)


class Rprop(_DropinOptimizer):
    """Resilient Backpropagation (`Rprop`) matching `torch.optim.Rprop`."""

    _free_fn = "fire_rprop_free"
    _step_fn = "fire_rprop_step"
    _zero_fn = "fire_rprop_zero_grad"
    _set_lr_fn = "fire_rprop_set_lr"

    def _new_group_handle(self, arr: Any, cnt: int, g: dict[str, Any]) -> int:
        return _ffi.get_lib().fire_rprop_new(
            arr, cnt, float(g["lr"]), float(g["etas"][0]), float(g["etas"][1]),
            float(g["step_sizes"][0]), float(g["step_sizes"][1]), int(bool(g["maximize"])),
        )

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-2,
        etas: tuple[float, float] = (0.5, 1.2),
        step_sizes: tuple[float, float] = (1e-6, 50.0),
        *,
        maximize: bool = False,
    ) -> None:
        defaults = {
            "lr": float(lr), "etas": (float(etas[0]), float(etas[1])),
            "step_sizes": (float(step_sizes[0]), float(step_sizes[1])), "maximize": bool(maximize),
        }
        groups = _normalize_param_groups(params, defaults)
        handles = _build_group_handles(groups, self._new_group_handle, _ffi.get_lib().fire_rprop_free)
        super().__init__(groups, handles)


class SparseAdam(_DropinOptimizer):
    """Row/slice-sparse Adam (`SparseAdam`) matching `torch.optim.SparseAdam`."""

    _free_fn = "fire_sparse_adam_free"
    _step_fn = "fire_sparse_adam_step"
    _zero_fn = "fire_sparse_adam_zero_grad"
    _set_lr_fn = "fire_sparse_adam_set_lr"
    _MOMENTUM_KIND = 9

    def _new_group_handle(self, arr: Any, cnt: int, g: dict[str, Any]) -> int:
        return _ffi.get_lib().fire_sparse_adam_new(
            arr, cnt, float(g["lr"]), float(g["betas"][0]), float(g["betas"][1]), float(g["eps"]),
        )

    def __init__(
        self,
        params: Iterable[Tensor] | Sequence[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        defaults = {"lr": float(lr), "betas": (float(betas[0]), float(betas[1])), "eps": float(eps)}
        groups = _normalize_param_groups(params, defaults)
        handles = _build_group_handles(groups, self._new_group_handle, _ffi.get_lib().fire_sparse_adam_free)
        super().__init__(groups, handles)


__all__ = ["Adamax", "ASGD", "Rprop", "SparseAdam"]
