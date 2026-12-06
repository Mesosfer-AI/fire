"""Wave 10 dynamic `Tensor` bitwise dunder and math method attachment."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from . import ops_comp, special
from .tensor import Tensor

_WAVE10_INSTALLED: bool = False


def _make_bitwise_dunder(fn: Callable[[Any, Any], Tensor], *, reverse: bool = False) -> Callable[[Tensor, Any], Any]:
    def _dunder(self: Tensor, other: Any) -> Any:
        if not isinstance(other, (Tensor, int)):
            return NotImplemented
        return fn(other, self) if reverse else fn(self, other)
    return _dunder


def _tensor_diff(
    self: Tensor,
    n: int = 1,
    dim: int = -1,
    prepend: Tensor | None = None,
    append: Tensor | None = None,
) -> Tensor:
    return ops_comp.diff(self, n=n, dim=dim, prepend=prepend, append=append)


def _tensor_rot90(self: Tensor, k: int = 1, dims: Sequence[int] = (0, 1)) -> Tensor:
    return ops_comp.rot90(self, k=k, dims=dims)


def _tensor_split(self: Tensor, indices_or_sections: int | Sequence[int] | Tensor, dim: int = 0) -> tuple[Tensor, ...]:
    return ops_comp.tensor_split(self, indices_or_sections, dim=dim)


def _tensor_isin(
    self: Tensor, test_elements: Tensor, *, assume_unique: bool = False, invert: bool = False
) -> Tensor:
    return ops_comp.isin(self, test_elements, assume_unique=assume_unique, invert=invert)


def _tensor_logit(self: Tensor, eps: float | None = None) -> Tensor:
    return special.logit(self, eps=eps)


def install_wave10_tensor_methods() -> None:
    """Dynamically attaches Wave 10 bitwise dunders and math methods onto `fire.Tensor`."""
    global _WAVE10_INSTALLED
    if _WAVE10_INSTALLED:
        return
    _WAVE10_INSTALLED = True

    methods: dict[str, Any] = {
        # Bitwise operators (integers + bool, Tensor or int/bool scalar on either side)
        "__and__": _make_bitwise_dunder(ops_comp.bitwise_and),
        "__rand__": _make_bitwise_dunder(ops_comp.bitwise_and, reverse=True),
        "__or__": _make_bitwise_dunder(ops_comp.bitwise_or),
        "__ror__": _make_bitwise_dunder(ops_comp.bitwise_or, reverse=True),
        "__xor__": _make_bitwise_dunder(ops_comp.bitwise_xor),
        "__rxor__": _make_bitwise_dunder(ops_comp.bitwise_xor, reverse=True),
        "__invert__": ops_comp.bitwise_not,
        "__lshift__": _make_bitwise_dunder(ops_comp.bitwise_left_shift),
        "__rlshift__": _make_bitwise_dunder(ops_comp.bitwise_left_shift, reverse=True),
        "__rshift__": _make_bitwise_dunder(ops_comp.bitwise_right_shift),
        "__rrshift__": _make_bitwise_dunder(ops_comp.bitwise_right_shift, reverse=True),
        # Bitwise & integer methods
        "bitwise_and": ops_comp.bitwise_and,
        "bitwise_or": ops_comp.bitwise_or,
        "bitwise_xor": ops_comp.bitwise_xor,
        "bitwise_not": ops_comp.bitwise_not,
        "bitwise_left_shift": ops_comp.bitwise_left_shift,
        "bitwise_right_shift": ops_comp.bitwise_right_shift,
        "gcd": ops_comp.gcd,
        "lcm": ops_comp.lcm,
        # Scans, layout, set & float manipulation methods
        "cummax": ops_comp.cummax,
        "cummin": ops_comp.cummin,
        "logcumsumexp": ops_comp.logcumsumexp,
        "diff": _tensor_diff,
        "rot90": _tensor_rot90,
        "tensor_split": _tensor_split,
        "isin": _tensor_isin,
        "hypot": ops_comp.hypot,
        "copysign": ops_comp.copysign,
        "nextafter": ops_comp.nextafter,
        "heaviside": ops_comp.heaviside,
        "frexp": ops_comp.frexp,
        "ldexp": ops_comp.ldexp,
        # Special math methods
        "xlogy": special.xlogy,
        "xlog1py": special.xlog1py,
        "logit": _tensor_logit,
        "expit": special.expit,
        "exp2": special.exp2,
        "erfcx": special.erfcx,
        "ndtr": special.ndtr,
        "log_ndtr": special.log_ndtr,
        "sinc": special.sinc,
        "i0": special.i0,
        "i0e": special.i0e,
        "i1": special.i1,
        "i1e": special.i1e,
        "lgamma": special.lgamma,
        "digamma": special.digamma,
        "erfinv": special.erfinv,
    }
    for name, fn in methods.items():
        setattr(Tensor, name, fn)


__all__ = ["install_wave10_tensor_methods"]
