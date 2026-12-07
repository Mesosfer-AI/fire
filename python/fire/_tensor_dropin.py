"""Wave 11 dynamic `Tensor` method attachment for predicates, stats, scatter/views, and BLAS ops."""

from __future__ import annotations

from typing import Any

from . import ops_stats_scatter as OS, serialization_state as SS
from .tensor import Tensor

_WAVE11_INSTALLED: bool = False


def install_wave11_tensor_methods() -> None:
    """Dynamically attaches Wave 11 drop-in methods onto `fire.Tensor`."""
    global _WAVE11_INSTALLED
    if _WAVE11_INSTALLED:
        return
    _WAVE11_INSTALLED = True

    methods: dict[str, Any] = {
        # Group 23 matrix builders & predicates
        "diag_embed": SS.diag_embed,
        "diagflat": SS.diagflat,
        "isfinite": SS.isfinite,
        "isposinf": SS.isposinf,
        "isneginf": SS.isneginf,
        "signbit": SS.signbit,
        "sgn": SS.sgn,
        "logical_xor": SS.logical_xor,
        "isclose": SS.isclose,
        "allclose": SS.allclose,
        "equal": SS.equal,
        # Group 24A order statistics, NaN reductions, cov/corrcoef & elementary math
        "median": OS.median,
        "nanmedian": OS.nanmedian,
        "quantile": OS.quantile,
        "nanquantile": OS.nanquantile,
        "mode": OS.mode,
        "kthvalue": OS.kthvalue,
        "nansum": OS.nansum,
        "nanmean": OS.nanmean,
        "cov": OS.cov,
        "corrcoef": OS.corrcoef,
        "std_mean": OS.std_mean,
        "var_mean": OS.var_mean,
        "log2": OS.log2,
        "log10": OS.log10,
        "logaddexp": OS.logaddexp,
        "logaddexp2": OS.logaddexp2,
        "deg2rad": OS.deg2rad,
        "rad2deg": OS.rad2deg,
        "frac": OS.frac,
        "fmax": OS.fmax,
        "fmin": OS.fmin,
        "float_power": OS.float_power,
        # Group 24A split, rank & view helpers
        "hsplit": OS.hsplit,
        "vsplit": OS.vsplit,
        "dsplit": OS.dsplit,
        "atleast_1d": OS.atleast_1d,
        "atleast_2d": OS.atleast_2d,
        "atleast_3d": OS.atleast_3d,
        "ravel": OS.ravel,
        "as_strided": OS.as_strided,
        # Group 24B scatter, indexing, unique_consecutive & view-scatters
        "scatter_reduce": OS.scatter_reduce,
        "index_reduce": OS.index_reduce,
        "take": OS.take,
        "put": OS.put,
        "put_": OS.put_,
        "masked_scatter": OS.masked_scatter,
        "unique_consecutive": OS.unique_consecutive,
        "select_scatter": OS.select_scatter,
        "slice_scatter": OS.slice_scatter,
        "diagonal_scatter": OS.diagonal_scatter,
        # Group 24B BLAS & contraction aliases
        "bmm": OS.bmm,
        "baddbmm": OS.baddbmm,
        "mm": OS.mm,
        "mv": OS.mv,
        "dot": OS.dot,
        "vdot": OS.vdot,
        "inner": OS.inner,
        "addr": OS.addr,
    }
    for name, fn in methods.items():
        setattr(Tensor, name, fn)

    from . import _tensor_inplace_ext, _tensor_longtail
    _tensor_longtail.install_wave13_tensor_methods()
    _tensor_inplace_ext.install_wave13_inplace_methods()


__all__ = ["install_wave11_tensor_methods"]
