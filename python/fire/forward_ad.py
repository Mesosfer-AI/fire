"""PyTorch-compatible forward-mode AD context and dual tensor API (`fire.autograd.forward_ad`)."""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass
import functools
import itertools
import threading
from typing import Any, Callable

from . import _ffi
from ._func_dual import DualTensor
from .tensor import Tensor

UnpackedDualTensor = namedtuple("UnpackedDualTensor", ["primal", "tangent"])

_GEN = itertools.count(1)
_TLS = threading.local()


@dataclass(frozen=True, slots=True)
class _LevelEntry:
    level: int
    gen: int


def _level_stack() -> list[_LevelEntry]:
    stack: list[_LevelEntry] | None = getattr(_TLS, "levels", None)
    if stack is None:
        stack = []
        _TLS.levels = stack
    return stack


def _is_live_level(level: int, gen: int | None) -> bool:
    return any(e.level == level and e.gen == gen for e in _level_stack())


def _validate_level_arg(level: Any) -> int:
    if isinstance(level, bool) or not isinstance(level, int):
        raise ValueError(f"Dual level must be an integer, got {type(level).__name__}")
    return int(level)


def enter_dual_level() -> int:
    """Enters a new thread-local forward-mode AD dual level and returns its integer ID."""
    stack = _level_stack()
    new_level = (stack[-1].level + 1) if stack else 0
    stack.append(_LevelEntry(new_level, next(_GEN)))
    return new_level


def exit_dual_level(*, level: int | None = None) -> None:
    """Exits the top-most forward-mode AD dual level, enforcing strict LIFO ordering."""
    stack = _level_stack()
    if not stack:
        raise RuntimeError("Trying to exit a forward AD level when no dual level is active")
    top = stack[-1].level
    target = top if level is None else _validate_level_arg(level)
    if target != top:
        raise RuntimeError(
            f"Trying to exit a forward AD level ({target}) that was not the last one created ({top}). "
            "This is not supported."
        )
    stack.pop()


def make_dual(tensor: Tensor, tangent: Tensor, *, level: int | None = None) -> DualTensor:
    """Associates `primal` tensor with `tangent` inside an active forward-mode AD dual level."""
    stack = _level_stack()
    if not stack:
        raise RuntimeError("Trying to create a dual tensor outside of any dual level")
    if level is None:
        entry = stack[-1]
    else:
        target = _validate_level_arg(level)
        entry_opt = next((e for e in reversed(stack) if e.level == target), None)
        if entry_opt is None:
            raise RuntimeError(f"Trying to create a dual tensor at inactive dual level {target}")
        entry = entry_opt

    if not isinstance(tensor, Tensor):
        raise _ffi.FireError(
            f"make_dual expected primal Tensor, got {type(tensor).__name__}",
            code="INVALID_ARGUMENT",
        )
    if not isinstance(tangent, Tensor):
        raise _ffi.FireError(
            f"make_dual expected tangent Tensor, got {type(tangent).__name__}",
            code="INVALID_ARGUMENT",
        )
    if tensor.shape != tangent.shape:
        raise _ffi.FireError(
            f"make_dual shape mismatch: primal {tensor.shape} vs tangent {tangent.shape}",
            code="SHAPE_MISMATCH",
        )
    if str(tensor.dtype) != str(tangent.dtype):
        raise _ffi.FireError(
            f"make_dual dtype mismatch: primal '{tensor.dtype}' vs tangent '{tangent.dtype}'",
            code="DTYPE_MISMATCH",
        )
    if str(tensor.device) != str(tangent.device):
        raise _ffi.FireError(
            f"make_dual device mismatch: primal '{tensor.device}' vs tangent '{tangent.device}'",
            code="DEVICE_MISMATCH",
        )
    return DualTensor(tensor, tangent, _dual_level=entry.level, _dual_gen=entry.gen)


def unpack_dual(tensor: Any, *, level: int | None = None) -> UnpackedDualTensor:
    """Unpacks `(primal, tangent)` from a dual tensor at `level` (default: current top level)."""
    if level is not None:
        target_level: int | None = _validate_level_arg(level)
    else:
        target_level = None

    if not isinstance(tensor, DualTensor):
        return UnpackedDualTensor(tensor, None)

    stack = _level_stack()
    if not stack:
        return UnpackedDualTensor(tensor.primal, None)

    eff_level = stack[-1].level if target_level is None else target_level
    active_entry = next((e for e in reversed(stack) if e.level == eff_level), None)

    if tensor._dual_level is not None:
        if (
            active_entry is not None
            and tensor._dual_level == active_entry.level
            and tensor._dual_gen == active_entry.gen
        ):
            return UnpackedDualTensor(tensor.primal, tensor.tangent)
        still_live = _is_live_level(tensor._dual_level, tensor._dual_gen)
        return UnpackedDualTensor(tensor if still_live else tensor.primal, None)

    if active_entry is not None and active_entry.level == stack[-1].level:
        return UnpackedDualTensor(tensor.primal, tensor.tangent)
    return UnpackedDualTensor(tensor.primal, None)


class dual_level:
    """Context manager / decorator entering and exiting a forward-mode AD dual level."""

    __slots__ = ("_level",)

    def __init__(self) -> None:
        self._level: int | None = None

    def __enter__(self) -> int:
        self._level = enter_dual_level()
        return self._level

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        lvl = self._level
        self._level = None
        exit_dual_level(level=lvl)

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            with dual_level():
                return fn(*args, **kwargs)

        return _wrapped


__all__ = [
    "UnpackedDualTensor",
    "enter_dual_level",
    "exit_dual_level",
    "make_dual",
    "unpack_dual",
    "dual_level",
]
