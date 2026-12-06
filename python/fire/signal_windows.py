"""PyTorch-compatible signal window generators (`fire.signal.windows`) backed by native FFI."""

from __future__ import annotations

from ctypes import c_double
from typing import Sequence

from . import _ffi, _ffi_comp, _ffi_dropin, fft
from .tensor import Tensor


def _signal_window(
    kind: str,
    M: int,
    *,
    sym: bool,
    param1: float = 0.0,
    center: float | None = None,
    dtype: str = "f32",
    device: str = "cpu",
) -> Tensor:
    m = _ffi.check_size_t(M, "M")
    has_center, center_val = (0, 0.0) if center is None else (1, float(center))
    return Tensor._from_handle(
        _ffi.get_lib().fire_signal_window(
            _ffi_comp.SIGNAL_WINDOW_CODES[kind],
            m,
            int(bool(sym)),
            float(param1),
            has_center,
            center_val,
            _ffi.parse_dtype(dtype),
            _ffi.parse_device(device),
        )
    )


def kaiser(
    M: int,
    *,
    beta: float = 12.0,
    sym: bool = True,
    dtype: str = "f32",
    device: str = "cpu",
) -> Tensor:
    """Computes a Kaiser window matching `torch.signal.windows.kaiser`."""
    return _signal_window("kaiser", M, sym=sym, param1=beta, dtype=dtype, device=device)


def gaussian(
    M: int,
    *,
    std: float = 1.0,
    sym: bool = True,
    dtype: str = "f32",
    device: str = "cpu",
) -> Tensor:
    """Computes a Gaussian window matching `torch.signal.windows.gaussian`."""
    return _signal_window("gaussian", M, sym=sym, param1=std, dtype=dtype, device=device)


def cosine(
    M: int,
    *,
    sym: bool = True,
    dtype: str = "f32",
    device: str = "cpu",
) -> Tensor:
    """Computes a sine/cosine window matching `torch.signal.windows.cosine`."""
    return _signal_window("cosine", M, sym=sym, dtype=dtype, device=device)


def exponential(
    M: int,
    *,
    center: float | None = None,
    tau: float = 1.0,
    sym: bool = True,
    dtype: str = "f32",
    device: str = "cpu",
) -> Tensor:
    """Computes an exponential (Poisson) window matching `torch.signal.windows.exponential`."""
    return _signal_window(
        "exponential", M, sym=sym, param1=tau, center=center, dtype=dtype, device=device
    )


def kaiser_window(
    window_length: int,
    periodic: bool = True,
    beta: float = 12.0,
    *,
    dtype: str = "f32",
    device: str = "cpu",
) -> Tensor:
    """Top-level `fire.kaiser_window` matching `torch.kaiser_window` (`sym = not periodic`)."""
    return kaiser(window_length, beta=beta, sym=not bool(periodic), dtype=dtype, device=device)


def hann(M: int, *, sym: bool = True, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return fft.hann_window(_ffi.check_size_t(M, "M"), periodic=not bool(sym), dtype=dtype, device=device)


def hamming(M: int, *, sym: bool = True, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return fft.hamming_window(_ffi.check_size_t(M, "M"), periodic=not bool(sym), dtype=dtype, device=device)


def blackman(M: int, *, sym: bool = True, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return fft.blackman_window(_ffi.check_size_t(M, "M"), periodic=not bool(sym), dtype=dtype, device=device)


def bartlett(M: int, *, sym: bool = True, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return fft.bartlett_window(_ffi.check_size_t(M, "M"), periodic=not bool(sym), dtype=dtype, device=device)


def general_cosine(
    M: int, *, a: Sequence[float], sym: bool = True, dtype: str = "f32", device: str = "cpu"
) -> Tensor:
    """Computes a generalized cosine window matching `torch.signal.windows.general_cosine`."""
    m = _ffi.check_size_t(M, "M")
    coeffs = [float(v) for v in a]
    arr = (c_double * len(coeffs))(*coeffs) if coeffs else None
    return Tensor._from_handle(
        _ffi.get_lib().fire_signal_window_dropin(
            _ffi_dropin.WINDOW_DROPIN_CODES["general_cosine"], m, arr, len(coeffs), 0.0,
            int(bool(sym)), _ffi.parse_dtype(dtype), _ffi.parse_device(device),
        )
    )


def nuttall(M: int, *, sym: bool = True, dtype: str = "f32", device: str = "cpu") -> Tensor:
    """Computes a minimum 4-term Blackman-Harris Nuttall window matching `torch.signal.windows.nuttall`."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_signal_window_dropin(
            _ffi_dropin.WINDOW_DROPIN_CODES["nuttall"], _ffi.check_size_t(M, "M"), None, 0, 0.0,
            int(bool(sym)), _ffi.parse_dtype(dtype), _ffi.parse_device(device),
        )
    )


def general_hamming(
    M: int, *, alpha: float = 0.54, sym: bool = True, dtype: str = "f32", device: str = "cpu"
) -> Tensor:
    """Computes a generalized Hamming window matching `torch.signal.windows.general_hamming`."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_signal_window_dropin(
            _ffi_dropin.WINDOW_DROPIN_CODES["general_hamming"], _ffi.check_size_t(M, "M"), None, 0, float(alpha),
            int(bool(sym)), _ffi.parse_dtype(dtype), _ffi.parse_device(device),
        )
    )


__all__ = [
    "kaiser", "gaussian", "cosine", "exponential", "kaiser_window",
    "hann", "hamming", "blackman", "bartlett",
    "general_cosine", "nuttall", "general_hamming",
]
