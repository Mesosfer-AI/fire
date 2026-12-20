"""Wave 11 dynamic `Tensor` method attachment for predicates, stats, scatter/views, and BLAS ops."""

from __future__ import annotations

from ctypes import byref, c_uint64
from typing import Any

from . import _ffi, ops_stats_scatter as OS, serialization_state as SS
from .tensor import Tensor

_WAVE11_INSTALLED: bool = False


def _residual_rms768(self: Tensor, branch: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    """Return residual sum and its unweighted RMSNorm from one CUDA launch."""
    norm = c_uint64()
    stream = _ffi.check_handle(_ffi.get_lib().fire_residual_rms768(self._handle, branch._handle, eps, byref(norm)))
    return Tensor._from_handle(stream), Tensor._from_handle(norm.value)

def _mix_rms768(self: Tensor, branch: Tensor, a: Tensor, b: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    """Return a*self + b*branch and its unweighted RMSNorm from one CUDA launch."""
    norm = c_uint64()
    stream = _ffi.check_handle(
        _ffi.get_lib().fire_mix_rms768(self._handle, branch._handle, a._handle, b._handle, eps, byref(norm))
    )
    return Tensor._from_handle(stream), Tensor._from_handle(norm.value)

def _mlp_residual4(self: Tensor, projection: Tensor) -> Tensor:
    """Add four times an MLP projection to this residual stream on CUDA."""
    return Tensor._from_handle(_ffi.get_lib().fire_mlp_residual4(self._handle, projection._handle))

def _softcap15(self: Tensor) -> Tensor:
    """FP16/BF16 CUDA logits to FP32 with NanoChat softcap."""
    return Tensor._from_handle(_ffi.get_lib().fire_softcap15(self._handle))

def _scaled_relu2(self: Tensor) -> Tensor:
    """Fused CUDA F16/BF16/F32 (ReLU(x) / 2)^2 with FP32 intermediates."""
    return Tensor._from_handle(_ffi.get_lib().fire_scaled_relu2(self._handle))

def _relu2(self: Tensor) -> Tensor:
    """Fused CUDA F16/BF16/F32 ReLU(x)^2 with FP32 intermediates."""
    return Tensor._from_handle(_ffi.get_lib().fire_relu2(self._handle))

def _sigmoid_gated_add(self: Tensor, ve: Tensor, gate: Tensor, scale: float = 3.0) -> Tensor:
    """Fused CUDA `self + (scale * sigmoid(gate)).unsqueeze(-1) * ve` across F16/BF16/F32."""
    return Tensor._from_handle(_ffi.get_lib().fire_sigmoid_gated_add(self._handle, ve._handle, gate._handle, float(scale)))

def _matmul_fp32_out(self: Tensor, other: Tensor) -> Tensor:
    """Multiply two CUDA FP16/BF16 matrices with FP32 accumulation and output."""
    return Tensor._from_handle(_ffi.get_lib().fire_op_matmul_fp32_out(self._handle, other._handle))

def _linear_fp32_grad(self: Tensor, weight: Tensor, fp32_out: bool = False) -> Tensor:
    """CUDA FP16/BF16 [N,K] @ FP32 weight[M,K].T with FP32 dW."""
    return Tensor._from_handle(_ffi.get_lib().fire_op_linear_fp32_grad(self._handle, weight._handle, int(fp32_out)))

def _rope_rms_norm(
    self: Tensor, cos: Tensor, sin: Tensor, eps: float = 1e-6, scale: float = 1.0, conj: bool = False
) -> Tensor:
    """Fused half-split RoPE + unweighted RMSNorm + scalar scale."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_rope_rms_norm(self._handle, cos._handle, sin._handle, float(eps), float(scale), int(bool(conj)))
    )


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
        # NanoChat fused CUDA training helpers
        "residual_rms768": _residual_rms768,
        "mix_rms768": _mix_rms768,
        "residual_rms_norm": _residual_rms768,
        "mix_rms_norm": _mix_rms768,
        "mlp_residual4": _mlp_residual4,
        "softcap15": _softcap15,
        "scaled_relu2": _scaled_relu2,
        "relu2": _relu2,
        "sigmoid_gated_add": _sigmoid_gated_add,
        "matmul_fp32_out": _matmul_fp32_out,
        "linear_fp32_grad": _linear_fp32_grad,
        "rope_rms_norm": _rope_rms_norm,
    }
    for name, fn in methods.items():
        setattr(Tensor, name, fn)

    from . import _tensor_inplace_ext, _tensor_longtail
    _tensor_longtail.install_wave13_tensor_methods()
    _tensor_inplace_ext.install_wave13_inplace_methods()


__all__ = ["install_wave11_tensor_methods"]
