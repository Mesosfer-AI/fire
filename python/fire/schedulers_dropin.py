"""Wave 11 learning rate schedulers matching PyTorch 2.14.1 `torch.optim.lr_scheduler`."""

from __future__ import annotations

import bisect
import math
from typing import Any, Callable, Iterable, Sequence

from . import _ffi
from .optim import _LRScheduler


def _broadcast_floats(val: float | Sequence[float], n_groups: int, name: str) -> list[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return [float(val)] * n_groups
    seq = [float(v) for v in val]
    if len(seq) != n_groups:
        raise _ffi.FireError(f"Expected {n_groups} values for '{name}' (matching param_groups), got {len(seq)}", code="INVALID_ARGUMENT")
    return seq


def _apply_lrs(optimizer: Any, lrs: Sequence[float]) -> list[float]:
    out = [float(v) for v in lrs]
    for idx, lr in enumerate(out):
        optimizer.set_lr(lr, group_idx=idx)
    return out


def _reset_scheduler_local_zero(sched: Any, base_lrs: Sequence[float] | None = None) -> list[float]:
    """Resets a child scheduler to local epoch 0 (preserving explicit `CyclicLR.base_lrs`)."""
    if base_lrs is not None and not isinstance(sched, CyclicLR):
        if hasattr(sched, "base_lrs"):
            sched.base_lrs = [float(v) for v in base_lrs]
        _apply_lrs(sched.optimizer, base_lrs)
    if hasattr(sched, "last_epoch"):
        sched.last_epoch = 0
    if hasattr(sched, "T_cur") and hasattr(sched, "T_0"):
        sched.T_i, sched.T_cur = sched.T_0, 0.0
    if hasattr(sched, "_cur_lrs") and hasattr(sched, "base_lrs"):
        sched._cur_lrs = list(sched.base_lrs)
    if isinstance(sched, CyclicLR):
        sched._apply_momentum()
    if hasattr(sched, "get_lr"):
        lrs = [float(v) for v in sched.get_lr()]
    elif hasattr(sched, "base_lrs"):
        lrs = list(sched.base_lrs)
    else:
        lrs = [float(g["lr"]) for g in sched.optimizer.param_groups]
    if hasattr(sched, "_last_lr"):
        sched._last_lr = list(lrs)
    return lrs


class ConstantLR(_LRScheduler):
    """Multiplies LR by `factor` while `last_epoch < total_iters`, then restores via `1 / factor`."""

    def __init__(self, optimizer: Any, factor: float = 1.0 / 3.0, total_iters: int = 5) -> None:
        fac, ti = float(factor), int(total_iters)
        if not math.isfinite(fac) or fac < 0.0 or fac > 1.0:
            raise _ffi.FireError(f"ConstantLR factor must be in [0, 1], got {factor}", code="INVALID_ARGUMENT")
        if ti < 0:
            raise _ffi.FireError(f"ConstantLR total_iters must be >= 0, got {total_iters}", code="INVALID_ARGUMENT")
        self.factor, self.total_iters = fac, ti
        super().__init__(optimizer)
        self._last_lr = _apply_lrs(self.optimizer, self.get_lr())

    def get_lr(self) -> list[float]:
        if self.last_epoch == 0:
            scale = self.factor if self.total_iters > 0 else 1.0
            return [float(g["lr"]) * scale for g in self.optimizer.param_groups]
        if self.last_epoch == self.total_iters and self.total_iters > 0:
            if self.factor == 0.0:
                return list(self.base_lrs)
            inv = 1.0 / self.factor
            return [float(g["lr"]) * inv for g in self.optimizer.param_groups]
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        return {"base_lrs": list(self.base_lrs), "factor": self.factor, "total_iters": self.total_iters, "last_epoch": self.last_epoch, "_last_lr": list(self._last_lr)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "base_lrs" in state: self.base_lrs = [float(v) for v in state["base_lrs"]]
        self.factor = float(state.get("factor", self.factor))
        self.total_iters = int(state.get("total_iters", self.total_iters))
        self.last_epoch = int(state.get("last_epoch", self.last_epoch))
        if "_last_lr" in state:
            self._last_lr = _apply_lrs(self.optimizer, [float(v) for v in state["_last_lr"]])
        else:
            scale = self.factor if self.last_epoch < self.total_iters else 1.0
            self._last_lr = _apply_lrs(self.optimizer, [b * scale for b in self.base_lrs])


class MultiplicativeLR(_LRScheduler):
    """Multiplies current LR by `lr_lambda(last_epoch)` on each `step()`."""

    def __init__(self, optimizer: Any, lr_lambda: Callable[[int], float] | Sequence[Callable[[int], float]]) -> None:
        n_groups = len(optimizer.param_groups)
        if callable(lr_lambda):
            self.lr_lambdas: list[Callable[[int], float]] = [lr_lambda] * n_groups
        else:
            fns = list(lr_lambda)
            if len(fns) != n_groups:
                raise _ffi.FireError(f"Expected {n_groups} lr_lambda callables, got {len(fns)}", code="INVALID_ARGUMENT")
            self.lr_lambdas = fns
        super().__init__(optimizer)
        self._cur_lrs = [float(g["lr"]) for g in self.optimizer.param_groups]
        self._last_lr = list(self._cur_lrs)

    def get_lr(self) -> list[float]:
        return list(self._cur_lrs)

    def step(self) -> None:
        self.last_epoch += 1
        self._cur_lrs = [float(g["lr"]) * float(fn(self.last_epoch)) for g, fn in zip(self.optimizer.param_groups, self.lr_lambdas)]
        self._last_lr = _apply_lrs(self.optimizer, self._cur_lrs)

    def state_dict(self) -> dict[str, Any]:
        return {"base_lrs": list(self.base_lrs), "_cur_lrs": list(self._cur_lrs), "last_epoch": self.last_epoch, "_last_lr": list(self._last_lr)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "base_lrs" in state: self.base_lrs = [float(v) for v in state["base_lrs"]]
        if "_cur_lrs" in state: self._cur_lrs = [float(v) for v in state["_cur_lrs"]]
        elif "_last_lr" in state: self._cur_lrs = [float(v) for v in state["_last_lr"]]
        self.last_epoch = int(state.get("last_epoch", self.last_epoch))
        self._last_lr = _apply_lrs(self.optimizer, self._cur_lrs)


class CosineAnnealingWarmRestarts(_LRScheduler):
    """SGDR cosine annealing with warm restarts matching `torch.optim.lr_scheduler.CosineAnnealingWarmRestarts`."""

    def __init__(self, optimizer: Any, T_0: int, T_mult: int = 1, eta_min: float = 0.0) -> None:
        t0, tm, em = int(T_0), int(T_mult), float(eta_min)
        if t0 <= 0 or tm < 1 or not math.isfinite(em) or em < 0.0:
            raise _ffi.FireError("CosineAnnealingWarmRestarts requires T_0>=1, T_mult>=1, eta_min>=0", code="INVALID_ARGUMENT")
        self.T_0, self.T_i, self.T_mult, self.eta_min, self.T_cur = t0, t0, tm, em, 0.0
        super().__init__(optimizer)
        self._last_lr = _apply_lrs(self.optimizer, self.get_lr())

    def get_lr(self) -> list[float]:
        cos_term = 0.5 * (1.0 + math.cos(math.pi * self.T_cur / self.T_i))
        return [self.eta_min + (base - self.eta_min) * cos_term for base in self.base_lrs]

    def step(self, epoch: float | None = None) -> None:
        if epoch is None:
            self.last_epoch += 1
            self.T_cur += 1.0
            if self.T_cur >= self.T_i:
                self.T_cur -= self.T_i
                self.T_i *= self.T_mult
        else:
            ep = float(epoch)
            if not math.isfinite(ep) or ep < 0.0:
                raise _ffi.FireError(f"CosineAnnealingWarmRestarts epoch must be finite and >= 0, got {epoch}", code="INVALID_ARGUMENT")
            t0_f = float(self.T_0)
            if ep >= t0_f:
                if self.T_mult == 1:
                    self.T_i = self.T_0
                    self.T_cur = ep % t0_f
                else:
                    tm = float(self.T_mult)
                    n = max(0, int(math.floor(math.log((ep / t0_f) * (tm - 1.0) + 1.0, tm))))
                    tm_pow = tm ** n
                    t_cur = ep - t0_f * (tm_pow - 1.0) / (tm - 1.0)
                    t_i = max(1, int(round(t0_f * tm_pow)))
                    while t_cur >= t_i:
                        t_cur -= t_i
                        t_i *= self.T_mult
                    self.T_cur = max(0.0, t_cur)
                    self.T_i = t_i
            else:
                self.T_i = self.T_0
                self.T_cur = ep
            self.last_epoch = int(math.floor(ep))
        self._last_lr = _apply_lrs(self.optimizer, self.get_lr())

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_lrs": list(self.base_lrs), "T_0": self.T_0, "T_i": self.T_i, "T_mult": self.T_mult,
            "eta_min": self.eta_min, "T_cur": self.T_cur, "last_epoch": self.last_epoch, "_last_lr": list(self._last_lr),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "base_lrs" in state: self.base_lrs = [float(v) for v in state["base_lrs"]]
        self.T_0, self.T_i = int(state.get("T_0", self.T_0)), int(state.get("T_i", self.T_i))
        self.T_mult, self.eta_min = int(state.get("T_mult", self.T_mult)), float(state.get("eta_min", self.eta_min))
        self.T_cur, self.last_epoch = float(state.get("T_cur", self.T_cur)), int(state.get("last_epoch", self.last_epoch))
        self._last_lr = _apply_lrs(self.optimizer, self.get_lr())


class CyclicLR(_LRScheduler):
    """Cyclical learning rate policy (`triangular`, `triangular2`, `exp_range`) matching `torch.optim.lr_scheduler.CyclicLR`."""

    def __init__(
        self,
        optimizer: Any,
        base_lr: float | Sequence[float],
        max_lr: float | Sequence[float],
        step_size_up: int = 2000,
        step_size_down: int | None = None,
        mode: str = "triangular",
        gamma: float = 1.0,
        scale_fn: Callable[[float], float] | None = None,
        scale_mode: str = "cycle",
        cycle_momentum: bool = False,
        base_momentum: float = 0.8,
        max_momentum: float = 0.9,
    ) -> None:
        up = int(step_size_up)
        down = up if step_size_down is None else int(step_size_down)
        if up <= 0 or down <= 0:
            raise _ffi.FireError("CyclicLR step_size_up and step_size_down must be > 0", code="INVALID_ARGUMENT")
        m = mode.strip().lower()
        if scale_fn is None and m not in ("triangular", "triangular2", "exp_range"):
            raise _ffi.FireError(f"CyclicLR unsupported mode '{mode}'", code="INVALID_ARGUMENT")
        sm = scale_mode.strip().lower()
        if sm not in ("cycle", "iterations"):
            raise _ffi.FireError(f"CyclicLR unsupported scale_mode '{scale_mode}'", code="INVALID_ARGUMENT")
        g = float(gamma)
        if not math.isfinite(g) or g < 0.0:
            raise _ffi.FireError(f"CyclicLR gamma must be finite and >= 0, got {gamma}", code="INVALID_ARGUMENT")

        n_groups = len(optimizer.param_groups)
        base_lrs = _broadcast_floats(base_lr, n_groups, "base_lr")
        max_lrs = _broadcast_floats(max_lr, n_groups, "max_lr")
        self.step_size_up = up
        self.step_size_down = down
        self.total_size = float(up + down)
        self.step_ratio = float(up) / self.total_size
        self.mode = m
        self.gamma = g
        self.scale_fn = scale_fn
        self.scale_mode = "iterations" if (scale_fn is None and m == "exp_range") else sm
        self.cycle_momentum = bool(cycle_momentum)
        self.use_beta1 = False
        if self.cycle_momentum:
            groups = optimizer.param_groups
            if not groups or not (all("momentum" in g for g in groups) or all("betas" in g for g in groups)):
                raise _ffi.FireError("CyclicLR optimizer must support momentum or beta1 when cycle_momentum=True", code="INVALID_ARGUMENT")
            self.use_beta1 = all("betas" in g for g in groups)
        self.base_momentums = _broadcast_floats(base_momentum, n_groups, "base_momentum")
        self.max_momentums = _broadcast_floats(max_momentum, n_groups, "max_momentum")
        self.max_lrs = max_lrs
        _apply_lrs(optimizer, base_lrs)
        super().__init__(optimizer)
        self.base_lrs = base_lrs
        self._last_lr = _apply_lrs(self.optimizer, self.get_lr())
        self._apply_momentum()

    def _mode_scale(self, cycle: float, iters: int) -> float:
        if self.scale_fn is not None:
            return float(self.scale_fn(cycle if self.scale_mode == "cycle" else float(iters)))
        if self.mode == "triangular": return 1.0
        if self.mode == "triangular2": return 1.0 / (2.0 ** (cycle - 1.0))
        return self.gamma ** iters

    def _scale_factor(self) -> float:
        iters = self.last_epoch
        cycle = math.floor(1.0 + iters / self.total_size)
        x = 1.0 + iters / self.total_size - cycle
        raw = (x / self.step_ratio) if x <= self.step_ratio else ((x - 1.0) / (self.step_ratio - 1.0))
        return max(0.0, raw) * self._mode_scale(cycle, iters)

    def _apply_momentum(self) -> None:
        if not self.cycle_momentum: return
        sf, set_mom = self._scale_factor(), getattr(self.optimizer, "set_momentum", None)
        for idx, (g, bm, mxm) in enumerate(zip(self.optimizer.param_groups, self.base_momentums, self.max_momentums)):
            mom = mxm - (mxm - bm) * sf
            if set_mom is not None: set_mom(mom, group_idx=idx)
            elif self.use_beta1: g["betas"] = (mom, *g["betas"][1:])
            else: g["momentum"] = mom

    def get_lr(self) -> list[float]:
        sf = self._scale_factor()
        return [b + (mx - b) * sf for b, mx in zip(self.base_lrs, self.max_lrs)]

    def step(self) -> None:
        super().step()
        self._apply_momentum()

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_lrs": list(self.base_lrs), "max_lrs": list(self.max_lrs), "step_size_up": self.step_size_up,
            "step_size_down": self.step_size_down, "mode": self.mode, "gamma": self.gamma,
            "scale_mode": self.scale_mode, "cycle_momentum": self.cycle_momentum, "use_beta1": self.use_beta1,
            "base_momentums": list(self.base_momentums), "max_momentums": list(self.max_momentums),
            "last_epoch": self.last_epoch, "_last_lr": list(self._last_lr),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "base_lrs" in state: self.base_lrs = [float(v) for v in state["base_lrs"]]
        if "max_lrs" in state: self.max_lrs = [float(v) for v in state["max_lrs"]]
        self.step_size_up, self.step_size_down = int(state.get("step_size_up", self.step_size_up)), int(state.get("step_size_down", self.step_size_down))
        self.total_size = float(self.step_size_up + self.step_size_down)
        self.step_ratio = float(self.step_size_up) / self.total_size
        self.mode, self.gamma = str(state.get("mode", self.mode)), float(state.get("gamma", self.gamma))
        self.scale_mode = str(state.get("scale_mode", self.scale_mode))
        if "cycle_momentum" in state: self.cycle_momentum = bool(state["cycle_momentum"])
        if "use_beta1" in state: self.use_beta1 = bool(state["use_beta1"])
        if "base_momentums" in state: self.base_momentums = [float(v) for v in state["base_momentums"]]
        if "max_momentums" in state: self.max_momentums = [float(v) for v in state["max_momentums"]]
        self.last_epoch = int(state.get("last_epoch", self.last_epoch))
        self._last_lr = _apply_lrs(self.optimizer, self.get_lr())
        self._apply_momentum()


class ChainedScheduler(_LRScheduler):
    """Multiplicatively chains a sequence of schedulers matching `torch.optim.lr_scheduler.ChainedScheduler`."""

    def __init__(self, schedulers: Sequence[Any], optimizer: Any | None = None) -> None:
        scheds = list(schedulers)
        if not scheds:
            raise _ffi.FireError("ChainedScheduler requires at least one scheduler", code="INVALID_ARGUMENT")
        opt = optimizer if optimizer is not None else scheds[0].optimizer
        for s in scheds:
            if not hasattr(s, "optimizer") or s.optimizer is not opt:
                raise _ffi.FireError(
                    "ChainedScheduler expects all schedulers to share the same optimizer", code="INVALID_ARGUMENT"
                )
        self._schedulers = scheds
        self.optimizer = opt
        self.base_lrs = [float(g.get("initial_lr", g["lr"])) for g in opt.param_groups]
        self.last_epoch = 0
        self._last_lr = [float(g["lr"]) for g in opt.param_groups]

    def get_lr(self) -> list[float]:
        return list(self._last_lr)

    def step(self) -> None:
        self.last_epoch += 1
        for s in self._schedulers:
            s.step()
        self._last_lr = [float(g["lr"]) for g in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_lrs": list(self.base_lrs),
            "last_epoch": self.last_epoch,
            "_last_lr": list(self._last_lr),
            "_schedulers": [s.state_dict() if hasattr(s, "state_dict") else {"last_epoch": s.last_epoch} for s in self._schedulers],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "base_lrs" in state:
            self.base_lrs = [float(v) for v in state["base_lrs"]]
        self.last_epoch = int(state.get("last_epoch", self.last_epoch))
        for s, sub in zip(self._schedulers, state.get("_schedulers", ())):
            if hasattr(s, "load_state_dict"):
                s.load_state_dict(sub)
            elif "last_epoch" in sub:
                s.last_epoch = int(sub["last_epoch"])
        if "_last_lr" in state:
            self._last_lr = _apply_lrs(self.optimizer, [float(v) for v in state["_last_lr"]])
        else:
            self._last_lr = [float(g["lr"]) for g in self.optimizer.param_groups]


class SequentialLR(_LRScheduler):
    """Activates child schedulers sequentially across strictly increasing `milestones`."""

    def __init__(self, optimizer: Any, schedulers: Sequence[Any], milestones: Iterable[int]) -> None:
        scheds, ms = list(schedulers), [int(m) for m in milestones]
        if not scheds:
            raise _ffi.FireError("SequentialLR requires at least one scheduler", code="INVALID_ARGUMENT")
        if len(ms) != len(scheds) - 1:
            raise _ffi.FireError(f"SequentialLR expects len(milestones) == len(schedulers) - 1, got {len(ms)} and {len(scheds)}", code="INVALID_ARGUMENT")
        for a, b in zip(ms, ms[1:]):
            if a >= b:
                raise _ffi.FireError(f"SequentialLR milestones must be strictly increasing, got {ms}", code="INVALID_ARGUMENT")
        for s in scheds:
            if not hasattr(s, "optimizer") or s.optimizer is not optimizer:
                raise _ffi.FireError("SequentialLR expects all schedulers to share the same optimizer", code="INVALID_ARGUMENT")

        self.optimizer = optimizer
        self._schedulers = scheds
        self._milestones = ms
        self.base_lrs = [float(g.get("initial_lr", g["lr"])) for g in optimizer.param_groups]
        self.last_epoch = 0
        for s in self._schedulers:
            _reset_scheduler_local_zero(s, self.base_lrs)
        active = bisect.bisect_right(self._milestones, 0)
        init_lrs = _reset_scheduler_local_zero(self._schedulers[active], self.base_lrs)
        self._last_lr = _apply_lrs(self.optimizer, init_lrs)

    def get_lr(self) -> list[float]:
        active = bisect.bisect_right(self._milestones, self.last_epoch)
        return list(self._schedulers[active].get_last_lr())

    def step(self) -> None:
        self.last_epoch += 1
        idx = bisect.bisect_right(self._milestones, self.last_epoch)
        at_milestone = idx > 0 and self._milestones[idx - 1] == self.last_epoch
        sched = self._schedulers[idx]
        if at_milestone:
            lrs = _reset_scheduler_local_zero(sched, self.base_lrs)
            self._last_lr = _apply_lrs(self.optimizer, lrs)
        else:
            sched.step()
            self._last_lr = list(sched.get_last_lr())

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_lrs": list(self.base_lrs),
            "_milestones": list(self._milestones),
            "last_epoch": self.last_epoch,
            "_last_lr": list(self._last_lr),
            "_schedulers": [s.state_dict() if hasattr(s, "state_dict") else {"last_epoch": s.last_epoch} for s in self._schedulers],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "base_lrs" in state:
            self.base_lrs = [float(v) for v in state["base_lrs"]]
        if "_milestones" in state:
            self._milestones = [int(m) for m in state["_milestones"]]
        self.last_epoch = int(state.get("last_epoch", self.last_epoch))
        for s, sub in zip(self._schedulers, state.get("_schedulers", ())):
            if hasattr(s, "load_state_dict"):
                s.load_state_dict(sub)
            elif "last_epoch" in sub:
                s.last_epoch = int(sub["last_epoch"])
        active = bisect.bisect_right(self._milestones, self.last_epoch)
        self._last_lr = _apply_lrs(self.optimizer, self._schedulers[active].get_last_lr())


__all__ = ["ConstantLR", "MultiplicativeLR", "CosineAnnealingWarmRestarts", "CyclicLR", "ChainedScheduler", "SequentialLR"]
