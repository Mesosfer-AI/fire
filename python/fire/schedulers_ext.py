"""Extended learning rate schedulers matching PyTorch 2.14.1 `torch.optim.lr_scheduler`."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Callable, Iterable, Sequence

from . import _ffi
from .optim import _LRScheduler


def _broadcast_group_floats(val: float | Sequence[float], n_groups: int, name: str) -> list[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return [float(val)] * n_groups
    seq = [float(v) for v in val]
    if len(seq) != n_groups:
        raise _ffi.FireError(
            f"Expected {n_groups} values for '{name}' (matching param_groups), got {len(seq)}",
            code="INVALID_ARGUMENT",
        )
    return seq


class OneCycleLR(_LRScheduler):
    """1-cycle LR policy supporting 2-phase and 3-phase cosine or linear annealing."""

    def __init__(
        self,
        optimizer: Any,
        max_lr: float | Sequence[float],
        total_steps: int | None = None,
        epochs: int | None = None,
        steps_per_epoch: int | None = None,
        pct_start: float = 0.3,
        anneal_strategy: str = "cos",
        div_factor: float = 25.0,
        final_div_factor: float = 1e4,
        three_phase: bool = False,
    ) -> None:
        if total_steps is None:
            if epochs is None or steps_per_epoch is None:
                raise _ffi.FireError(
                    "OneCycleLR requires total_steps or both epochs and steps_per_epoch",
                    code="INVALID_ARGUMENT",
                )
            total_steps = int(epochs) * int(steps_per_epoch)
        total = int(total_steps)
        if total <= 0:
            raise _ffi.FireError(f"OneCycleLR total_steps must be > 0, got {total}", code="INVALID_ARGUMENT")
        pct = float(pct_start)
        if not math.isfinite(pct) or pct < 0.0 or pct > 1.0:
            raise _ffi.FireError(f"OneCycleLR pct_start must be in [0, 1], got {pct_start}", code="INVALID_ARGUMENT")
        div_f = float(div_factor)
        if not math.isfinite(div_f) or div_f <= 0.0:
            raise _ffi.FireError(f"OneCycleLR div_factor must be > 0, got {div_factor}", code="INVALID_ARGUMENT")
        final_div = float(final_div_factor)
        if not math.isfinite(final_div) or final_div <= 0.0:
            raise _ffi.FireError(
                f"OneCycleLR final_div_factor must be > 0, got {final_div_factor}", code="INVALID_ARGUMENT"
            )
        strat = anneal_strategy.strip().lower()
        if strat not in ("cos", "linear"):
            raise _ffi.FireError(
                f"OneCycleLR anneal_strategy must be 'cos' or 'linear', got '{anneal_strategy}'",
                code="INVALID_ARGUMENT",
            )

        n_groups = len(optimizer.param_groups)
        max_lrs = _broadcast_group_floats(max_lr, n_groups, "max_lr")
        for m in max_lrs:
            if not math.isfinite(m) or m < 0.0:
                raise _ffi.FireError(f"OneCycleLR invalid max_lr: {m}", code="INVALID_ARGUMENT")

        self.total_steps = total
        self.pct_start = pct
        self.anneal_strategy = strat
        self.div_factor = div_f
        self.final_div_factor = final_div
        self.three_phase = bool(three_phase)
        self.max_lrs = max_lrs
        self.initial_lrs = [m / div_f for m in max_lrs]
        self.min_lrs = [init / final_div for init in self.initial_lrs]

        total_f = float(total)
        end_up = pct * total_f - 1.0
        self._group_phases: list[list[tuple[float, float, float]]] = []
        for init_lr, mx_lr, mn_lr in zip(self.initial_lrs, self.max_lrs, self.min_lrs):
            if self.three_phase:
                self._group_phases.append([
                    (end_up, init_lr, mx_lr),
                    (2.0 * pct * total_f - 2.0, mx_lr, init_lr),
                    (total_f - 1.0, init_lr, mn_lr),
                ])
            else:
                self._group_phases.append([
                    (end_up, init_lr, mx_lr),
                    (total_f - 1.0, mx_lr, mn_lr),
                ])

        super().__init__(optimizer)
        init_lrs = self.get_lr()
        for idx, lr in enumerate(init_lrs):
            self.optimizer.set_lr(lr, group_idx=idx)
        self._last_lr = init_lrs

    def _anneal(self, start: float, end: float, pct: float) -> float:
        if self.anneal_strategy == "cos":
            return end + (start - end) / 2.0 * (math.cos(math.pi * pct) + 1.0)
        return (end - start) * pct + start

    def _lr_for_group(self, group_idx: int, step: int) -> float:
        if step > self.total_steps:
            return self.min_lrs[group_idx]
        step_f = float(step)
        start_step = 0.0
        phases = self._group_phases[group_idx]
        last_idx = len(phases) - 1
        for i, (end_step, start_lr, end_lr) in enumerate(phases):
            if step_f <= end_step or i == last_idx:
                span = end_step - start_step
                pct = 1.0 if span <= 0.0 else min(1.0, max(0.0, (step_f - start_step) / span))
                return self._anneal(start_lr, end_lr, pct)
            start_step = end_step
        return self.min_lrs[group_idx]

    def get_lr(self) -> list[float]:
        return [self._lr_for_group(i, self.last_epoch) for i in range(len(self.max_lrs))]


class ReduceLROnPlateau:
    """Metric-driven LR decay matching `torch.optim.lr_scheduler.ReduceLROnPlateau`."""

    def __init__(
        self,
        optimizer: Any,
        mode: str = "min",
        factor: float = 0.1,
        patience: int = 10,
        threshold: float = 1e-4,
        threshold_mode: str = "rel",
        cooldown: int = 0,
        min_lr: float | Sequence[float] = 0.0,
        eps: float = 1e-8,
    ) -> None:
        m = mode.strip().lower()
        if m not in ("min", "max"):
            raise _ffi.FireError(f"ReduceLROnPlateau mode must be 'min' or 'max', got '{mode}'", code="INVALID_ARGUMENT")
        tm = threshold_mode.strip().lower()
        if tm not in ("rel", "abs"):
            raise _ffi.FireError(
                f"ReduceLROnPlateau threshold_mode must be 'rel' or 'abs', got '{threshold_mode}'",
                code="INVALID_ARGUMENT",
            )
        fac = float(factor)
        if not math.isfinite(fac) or fac < 0.0 or fac >= 1.0:
            raise _ffi.FireError(f"ReduceLROnPlateau factor must be in [0, 1), got {factor}", code="INVALID_ARGUMENT")
        thr = float(threshold)
        if not math.isfinite(thr) or thr < 0.0:
            raise _ffi.FireError(f"ReduceLROnPlateau invalid threshold: {threshold}", code="INVALID_ARGUMENT")
        ep = float(eps)
        if not math.isfinite(ep) or ep < 0.0:
            raise _ffi.FireError(f"ReduceLROnPlateau invalid eps: {eps}", code="INVALID_ARGUMENT")
        pat = int(patience)
        cd = int(cooldown)
        if pat < 0 or cd < 0:
            raise _ffi.FireError("ReduceLROnPlateau patience and cooldown must be >= 0", code="INVALID_ARGUMENT")

        n_groups = len(optimizer.param_groups)
        min_lrs = _broadcast_group_floats(min_lr, n_groups, "min_lr")
        for v in min_lrs:
            if not math.isfinite(v) or v < 0.0:
                raise _ffi.FireError(f"ReduceLROnPlateau invalid min_lr: {v}", code="INVALID_ARGUMENT")

        self.optimizer = optimizer
        self.mode = m
        self.factor = fac
        self.patience = pat
        self.threshold = thr
        self.threshold_mode = tm
        self.cooldown = cd
        self.min_lrs = min_lrs
        self.eps = ep
        self.best = math.inf if m == "min" else -math.inf
        self.cooldown_counter = 0
        self.num_bad_epochs = 0
        self.last_epoch = 0
        self._last_lr = [float(g["lr"]) for g in optimizer.param_groups]

    def _is_better(self, current: float, best: float) -> bool:
        if self.mode == "min" and self.threshold_mode == "rel":
            rel_eps = 1.0 - self.threshold
            return math.isfinite(current) if (math.isinf(best) and best > 0 and rel_eps <= 0.0) else current < best * rel_eps
        if self.mode == "min":
            return current < best - self.threshold
        if self.threshold_mode == "rel":
            return current > best * (1.0 + self.threshold)
        return current > best + self.threshold

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    @property
    def in_cooldown(self) -> bool:
        return self.cooldown_counter > 0

    def step(self, metrics: Any) -> None:
        current = float(metrics.item() if hasattr(metrics, "item") else metrics)
        self.last_epoch += 1
        if self._is_better(current, self.best):
            self.best = current
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.num_bad_epochs = 0

        if self.num_bad_epochs > self.patience:
            for idx, g in enumerate(self.optimizer.param_groups):
                old_lr = float(g["lr"])
                new_lr = max(old_lr * self.factor, self.min_lrs[idx])
                if old_lr - new_lr > self.eps:
                    self.optimizer.set_lr(new_lr, group_idx=idx)
            self.cooldown_counter = self.cooldown
            self.num_bad_epochs = 0

        self._last_lr = [float(g["lr"]) for g in self.optimizer.param_groups]


class ExponentialLR(_LRScheduler):
    """Decays each param group LR by `gamma` every epoch: `base_lr * gamma ** last_epoch`."""

    def __init__(self, optimizer: Any, gamma: float) -> None:
        self.gamma = float(gamma)
        super().__init__(optimizer)
        self._last_lr = [float(g["lr"]) for g in self.optimizer.param_groups]

    def get_lr(self) -> list[float]:
        if self.last_epoch == 0:
            return [float(g["lr"]) for g in self.optimizer.param_groups]
        return [float(g["lr"]) * self.gamma for g in self.optimizer.param_groups]


class PolynomialLR(_LRScheduler):
    """Decays LR via `(1 - min(step, total_iters) / total_iters) ** power`."""

    def __init__(self, optimizer: Any, total_iters: int = 5, power: float = 1.0) -> None:
        ti = int(total_iters)
        if ti < 0:
            raise _ffi.FireError(f"PolynomialLR total_iters must be >= 0, got {total_iters}", code="INVALID_ARGUMENT")
        self.total_iters = ti
        self.power = float(power)
        super().__init__(optimizer)
        self._last_lr = [float(g["lr"]) for g in self.optimizer.param_groups]

    def get_lr(self) -> list[float]:
        if self.last_epoch == 0 or self.last_epoch > self.total_iters:
            return [float(g["lr"]) for g in self.optimizer.param_groups]
        decay = (
            (1.0 - self.last_epoch / self.total_iters)
            / (1.0 - (self.last_epoch - 1) / self.total_iters)
        ) ** self.power
        return [float(g["lr"]) * decay for g in self.optimizer.param_groups]


class MultiStepLR(_LRScheduler):
    """Decays LR by `gamma` each time `last_epoch` reaches a milestone in `milestones`."""

    def __init__(self, optimizer: Any, milestones: Iterable[int], gamma: float = 0.1) -> None:
        ms = [int(m) for m in milestones]
        self._milestone_counts = Counter(ms)
        self.milestones = sorted(ms)
        self.gamma = float(gamma)
        super().__init__(optimizer)
        init_lrs = self.get_lr()
        if 0 in self._milestone_counts:
            for idx, lr in enumerate(init_lrs):
                self.optimizer.set_lr(lr, group_idx=idx)
        self._last_lr = init_lrs

    def get_lr(self) -> list[float]:
        if self.last_epoch not in self._milestone_counts:
            return [float(g["lr"]) for g in self.optimizer.param_groups]
        factor = self.gamma ** self._milestone_counts[self.last_epoch]
        return [float(g["lr"]) * factor for g in self.optimizer.param_groups]


class LambdaLR(_LRScheduler):
    """Scales each param group's initial LR by user-supplied `lr_lambda(last_epoch)`."""

    def __init__(
        self,
        optimizer: Any,
        lr_lambda: Callable[[int], float] | Sequence[Callable[[int], float]],
    ) -> None:
        n_groups = len(optimizer.param_groups)
        if callable(lr_lambda):
            self.lr_lambdas: list[Callable[[int], float]] = [lr_lambda] * n_groups
        else:
            fns = list(lr_lambda)
            if len(fns) != n_groups:
                raise _ffi.FireError(
                    f"Expected {n_groups} lr_lambda callables, got {len(fns)}", code="INVALID_ARGUMENT"
                )
            self.lr_lambdas = fns
        super().__init__(optimizer)
        init_lrs = self.get_lr()
        for idx, lr in enumerate(init_lrs):
            self.optimizer.set_lr(lr, group_idx=idx)
        self._last_lr = init_lrs

    def get_lr(self) -> list[float]:
        return [base * float(fn(self.last_epoch)) for base, fn in zip(self.base_lrs, self.lr_lambdas)]


__all__ = [
    "OneCycleLR",
    "ReduceLROnPlateau",
    "ExponentialLR",
    "PolynomialLR",
    "MultiStepLR",
    "LambdaLR",
]
