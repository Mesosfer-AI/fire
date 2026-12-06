"""PyTorch-exact `LBFGS` optimizer with Strong Wolfe line search over Fire `Tensor`s."""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Callable, Iterable

from . import _ffi, memory, ops
from .tensor import Tensor, zeros


def _cubic_interpolate(
    x1: float, f1: float, g1: float, x2: float, f2: float, g2: float, bounds: tuple[float, float] | None = None
) -> float:
    xmin_b, xmax_b = bounds if bounds is not None else ((x1, x2) if x1 <= x2 else (x2, x1))
    if x1 == x2:
        return 0.5 * (xmin_b + xmax_b)
    d1 = g1 + g2 - 3.0 * (f1 - f2) / (x1 - x2)
    d2_sq = d1 * d1 - g1 * g2
    if d2_sq >= 0.0:
        d2 = math.sqrt(d2_sq)
        if x1 <= x2:
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2.0 * d2))
        else:
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2.0 * d2))
        if math.isnan(min_pos):
            return 0.5 * (xmin_b + xmax_b)
        lo, hi = (xmin_b, xmax_b) if xmin_b <= xmax_b else (xmax_b, xmin_b)
        return max(lo, min(hi, min_pos))
    return 0.5 * (xmin_b + xmax_b)


def _dot(a: Tensor, b: Tensor) -> float:
    with memory.no_grad():
        return float((a * b).sum().item())


def _abs_max(v: Tensor) -> float:
    with memory.no_grad():
        return float(v.vector_norm(float("inf")).item())


def _abs_sum(v: Tensor) -> float:
    with memory.no_grad():
        return float(v.vector_norm(1.0).item())


def _strong_wolfe(
    obj_func: Callable[[list[Tensor], float, Tensor], tuple[float, Tensor]],
    x_init: list[Tensor],
    t_init: float,
    d: Tensor,
    f: float,
    g: Tensor,
    gtd: float,
    c1: float = 1e-4,
    c2: float = 0.9,
    tolerance_change: float = 1e-9,
    max_ls: int = 25,
) -> tuple[float, Tensor, float, int]:
    d_norm = _abs_max(d)
    with memory.no_grad():
        g = g.clone()
    t = t_init
    f_new, g_new = obj_func(x_init, t, d)
    ls_evals = 1
    gtd_new = _dot(g_new, d)

    t_prev, f_prev, g_prev, gtd_prev = 0.0, f, g, gtd
    bracket = [0.0, t]
    bracket_f = [f, f_new]
    with memory.no_grad():
        bracket_g = [g, g_new.clone()]
    bracket_gtd = [gtd, gtd_new]

    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        if f_new > (f + c1 * t * gtd) or (ls_iter > 1 and f_new >= f_prev):
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            with memory.no_grad():
                bracket_g = [g_prev, g_new.clone()]
            bracket_gtd = [gtd_prev, gtd_new]
            break
        if abs(gtd_new) <= -c2 * gtd:
            return (f_new, g_new, t, ls_evals)
        if gtd_new >= 0.0:
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            with memory.no_grad():
                bracket_g = [g_prev, g_new.clone()]
            bracket_gtd = [gtd_prev, gtd_new]
            break
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10.0
        tmp = t
        t = _cubic_interpolate(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds=(min_step, max_step))
        t_prev, f_prev, g_prev, gtd_prev = tmp, f_new, g_new, gtd_new
        f_new, g_new = obj_func(x_init, t, d)
        ls_evals += 1
        gtd_new = _dot(g_new, d)
        ls_iter += 1
        if ls_iter == max_ls:
            bracket = [0.0, t]
            bracket_f = [f, f_new]
            with memory.no_grad():
                bracket_g = [g, g_new.clone()]
            bracket_gtd = [gtd, gtd_new]

    insuf_progress = False
    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
    while not done and ls_iter < max_ls:
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break
        t = _cubic_interpolate(
            bracket[0], bracket_f[0], bracket_gtd[0], bracket[1], bracket_f[1], bracket_gtd[1]
        )
        eps = 0.1 * (max(bracket) - min(bracket))
        if min(max(bracket) - t, t - min(bracket)) < eps:
            if insuf_progress or t >= max(bracket) or t <= min(bracket):
                t = max(bracket) - eps if abs(t - max(bracket)) < abs(t - min(bracket)) else min(bracket) + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False

        f_new, g_new = obj_func(x_init, t, d)
        ls_evals += 1
        gtd_new = _dot(g_new, d)
        ls_iter += 1

        if f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low_pos]:
            bracket[high_pos] = t
            bracket_f[high_pos] = f_new
            with memory.no_grad():
                bracket_g[high_pos] = g_new.clone()
            bracket_gtd[high_pos] = gtd_new
            low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
        else:
            if abs(gtd_new) <= -c2 * gtd:
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0.0:
                bracket[high_pos] = bracket[low_pos]
                bracket_f[high_pos] = bracket_f[low_pos]
                bracket_g[high_pos] = bracket_g[low_pos]
                bracket_gtd[high_pos] = bracket_gtd[low_pos]
            bracket[low_pos] = t
            bracket_f[low_pos] = f_new
            with memory.no_grad():
                bracket_g[low_pos] = g_new.clone()
            bracket_gtd[low_pos] = gtd_new

    return (bracket_f[low_pos], bracket_g[low_pos], bracket[low_pos], ls_evals)


class LBFGS:
    """Quasi-Newton L-BFGS optimizer with Strong Wolfe line search matching `torch.optim.LBFGS`."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1.0,
        max_iter: int = 20,
        max_eval: int | None = None,
        tolerance_grad: float = 1e-7,
        tolerance_change: float = 1e-9,
        history_size: int = 100,
        line_search_fn: str | None = None,
    ) -> None:
        if line_search_fn is not None and line_search_fn != "strong_wolfe":
            raise _ffi.FireError(f"Unsupported LBFGS line_search_fn '{line_search_fn}'", code="INVALID_ARGUMENT")
        self._params = list(params)
        self._param_groups = [{
            "params": self._params, "lr": float(lr), "max_iter": int(max_iter),
            "max_eval": int(max_iter * 5 // 4) if max_eval is None else int(max_eval),
            "tolerance_grad": float(tolerance_grad), "tolerance_change": float(tolerance_change),
            "history_size": int(history_size), "line_search_fn": line_search_fn,
        }]
        self._state: dict[str, Any] = {
            "func_evals": 0, "n_iter": 0, "d": None, "t": 0.0, "h_diag": 1.0,
            "prev_flat_grad": None, "prev_loss": None,
            "old_dirs": deque(), "old_stps": deque(), "ro": deque(),
        }

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self._param_groups

    @property
    def params(self) -> list[Tensor]:
        return list(self._params)

    @property
    def lr(self) -> float:
        return float(self._param_groups[0]["lr"])

    def set_lr(self, lr: float, group_idx: int | None = None) -> None:
        _ = group_idx
        self._param_groups[0]["lr"] = float(lr)

    def zero_grad(self) -> None:
        for p in self._params:
            p.zero_grad()

    def _gather_flat_grad(self) -> Tensor:
        views: list[Tensor] = []
        with memory.no_grad():
            for p in self._params:
                g = p.grad
                if g is None:
                    views.append(zeros([p.numel], dtype=p.dtype, device=p.device))
                else:
                    views.append(g.detach().contiguous().reshape(-1))
            return ops.cat(views, dim=0)

    def _add_grad(self, step_size: float, update: Tensor) -> None:
        offset = 0
        with memory.no_grad():
            for p in self._params:
                n = p.numel
                p.add_(update.narrow(0, offset, n).reshape(*p.shape), alpha=step_size)
                offset += n

    def _clone_params(self) -> list[Tensor]:
        with memory.no_grad():
            return [p.detach().clone() for p in self._params]

    def _set_params(self, src: list[Tensor]) -> None:
        with memory.no_grad():
            for p, s in zip(self._params, src):
                p.copy_(s)

    def step(self, closure: Callable[[], Any]) -> Any:
        group = self._param_groups[0]
        lr = float(group["lr"])
        max_iter, max_eval = int(group["max_iter"]), int(group["max_eval"])
        tol_grad, tol_change = float(group["tolerance_grad"]), float(group["tolerance_change"])
        history_size = int(group["history_size"])
        line_search_fn = group["line_search_fn"]
        st = self._state

        orig_loss = closure()
        loss = float(orig_loss.item() if isinstance(orig_loss, Tensor) else orig_loss)
        current_evals = 1
        st["func_evals"] += 1

        flat_grad = self._gather_flat_grad()
        opt_cond = _abs_max(flat_grad) <= tol_grad
        if opt_cond:
            return orig_loss

        d, t, prev_flat_grad, prev_loss = st["d"], st["t"], st["prev_flat_grad"], st["prev_loss"]
        old_dirs, old_stps, ro = st["old_dirs"], st["old_stps"], st["ro"]
        h_diag = st["h_diag"]
        n_iter = 0

        while n_iter < max_iter:
            n_iter += 1
            st["n_iter"] += 1

            if st["n_iter"] == 1:
                with memory.no_grad():
                    d = -flat_grad
                h_diag = 1.0
                old_dirs.clear()
                old_stps.clear()
                ro.clear()
            else:
                with memory.no_grad():
                    y = flat_grad - prev_flat_grad
                    s = d * t
                ys = _dot(y, s)
                if ys > 1e-10:
                    if history_size > 0:
                        if len(old_dirs) == history_size:
                            old_dirs.popleft()
                            old_stps.popleft()
                            ro.popleft()
                        old_dirs.append(y)
                        old_stps.append(s)
                        ro.append(1.0 / ys)
                    h_diag = ys / _dot(y, y)

                num_old = len(old_dirs)
                with memory.no_grad():
                    q = -flat_grad
                    al = [0.0] * num_old
                    for i in range(num_old - 1, -1, -1):
                        al[i] = _dot(old_stps[i], q) * ro[i]
                        q = q - old_dirs[i] * al[i]
                    r = q * h_diag
                    for i in range(num_old):
                        be = _dot(old_dirs[i], r) * ro[i]
                        r = r + old_stps[i] * (al[i] - be)
                    d = r

            with memory.no_grad():
                prev_flat_grad = flat_grad.clone()
            prev_loss = loss

            if st["n_iter"] == 1:
                t = min(1.0, 1.0 / _abs_sum(flat_grad)) * lr if _abs_sum(flat_grad) > 0.0 else lr
            else:
                t = lr

            gtd = _dot(flat_grad, d)
            if gtd > -tol_change:
                break

            ls_evals = 0
            if line_search_fn == "strong_wolfe":
                x_init = self._clone_params()

                def _obj(x0: list[Tensor], step: float, direction: Tensor) -> tuple[float, Tensor]:
                    self._set_params(x0)
                    self._add_grad(step, direction)
                    l_val = closure()
                    lv = float(l_val.item() if isinstance(l_val, Tensor) else l_val)
                    return (lv, self._gather_flat_grad())

                loss, flat_grad, t, ls_evals = _strong_wolfe(
                    _obj,
                    x_init,
                    t,
                    d,
                    loss,
                    flat_grad,
                    gtd,
                    tolerance_change=tol_change,
                    max_ls=max(0, max_eval - current_evals),
                )
                self._set_params(x_init)
                self._add_grad(t, d)
                opt_cond = _abs_max(flat_grad) <= tol_grad
            else:
                self._add_grad(t, d)
                if n_iter != max_iter:
                    l_val = closure()
                    loss = float(l_val.item() if isinstance(l_val, Tensor) else l_val)
                    flat_grad = self._gather_flat_grad()
                    opt_cond = _abs_max(flat_grad) <= tol_grad
                    ls_evals = 1

            current_evals += ls_evals
            st["func_evals"] += ls_evals
            if (
                n_iter == max_iter
                or current_evals >= max_eval
                or opt_cond
                or _abs_max(d) * abs(t) <= tol_change
                or abs(loss - prev_loss) < tol_change
            ):
                break

        st.update({"d": d, "t": t, "h_diag": h_diag, "prev_flat_grad": prev_flat_grad, "prev_loss": prev_loss})
        return orig_loss


__all__ = ["LBFGS"]
