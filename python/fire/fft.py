"""Complex tensor constructors, spectral windows, STFT/iSTFT, and `fire.fft` transforms."""

from __future__ import annotations

from typing import Sequence

from . import _ffi, _ffi_dropin, _ffi_med
from .tensor import Tensor


def _parse_fft_norm(norm: str | None) -> int:
    key = "backward" if norm is None else norm.strip().lower()
    if key not in _ffi_med.FFT_NORM_CODES:
        raise _ffi.FireError(f"Unsupported FFT norm '{norm}'", code="INVALID_ARGUMENT")
    return _ffi_med.FFT_NORM_CODES[key]


def _opt_pos_i64(val: int | None, name: str) -> int:
    if val is None:
        return -1
    iv = int(val)
    if iv <= 0:
        raise _ffi.FireError(f"'{name}' must be positive, got {iv}", code="INVALID_ARGUMENT")
    return iv


# ============================================================================
# Complex Tensor Constructors & Component Ops
# ============================================================================

def complex(real: Tensor, imag: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_complex(real.handle, imag.handle))


def polar(abs: Tensor, angle: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_polar(abs.handle, angle.handle))


def view_as_real(input: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_view_as_real(input.handle))


def view_as_complex(input: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_view_as_complex(input.handle))


def real(input: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_real(input.handle))


def imag(input: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_imag(input.handle))


def conj(input: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_conj(input.handle))


def angle(input: Tensor) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_angle(input.handle))


# ============================================================================
# 1D, 2D, and N-D FFT Transforms
# ============================================================================

def _fft_1d(kind: str, input: Tensor, n: int | None, dim: int, norm: str | None) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_fft_1d(
            _ffi_med.FFT_1D_KIND_CODES[kind], input.handle, _opt_pos_i64(n, "n"), int(dim), _parse_fft_norm(norm)
        )
    )


def fft(input: Tensor, n: int | None = None, dim: int = -1, norm: str | None = None) -> Tensor:
    return _fft_1d("fft", input, n, dim, norm)


def ifft(input: Tensor, n: int | None = None, dim: int = -1, norm: str | None = None) -> Tensor:
    return _fft_1d("ifft", input, n, dim, norm)


def rfft(input: Tensor, n: int | None = None, dim: int = -1, norm: str | None = None) -> Tensor:
    return _fft_1d("rfft", input, n, dim, norm)


def irfft(input: Tensor, n: int | None = None, dim: int = -1, norm: str | None = None) -> Tensor:
    return _fft_1d("irfft", input, n, dim, norm)


def hfft(input: Tensor, n: int | None = None, dim: int = -1, norm: str | None = None) -> Tensor:
    return _fft_1d("hfft", input, n, dim, norm)


def ihfft(input: Tensor, n: int | None = None, dim: int = -1, norm: str | None = None) -> Tensor:
    return _fft_1d("ihfft", input, n, dim, norm)


def _fft_nd(
    kind: str,
    input: Tensor,
    s: Sequence[int] | None,
    dim: Sequence[int] | None,
    norm: str | None,
) -> Tensor:
    s_arr, s_len = (None, 0) if s is None else _ffi.shape_array([int(v) for v in s])
    d_arr, d_len = (None, 0) if dim is None else _ffi.signed_shape_array([int(v) for v in dim])
    return Tensor._from_handle(
        _ffi.get_lib().fire_fft_nd(
            _ffi_med.FFT_ND_KIND_CODES[kind], input.handle, s_arr, s_len, d_arr, d_len, _parse_fft_norm(norm)
        )
    )


def fftn(
    input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] | None = None, norm: str | None = None
) -> Tensor:
    return _fft_nd("fftn", input, s, dim, norm)


def ifftn(
    input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] | None = None, norm: str | None = None
) -> Tensor:
    return _fft_nd("ifftn", input, s, dim, norm)


def rfftn(
    input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] | None = None, norm: str | None = None
) -> Tensor:
    return _fft_nd("rfftn", input, s, dim, norm)


def irfftn(
    input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] | None = None, norm: str | None = None
) -> Tensor:
    return _fft_nd("irfftn", input, s, dim, norm)


def fft2(
    input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] = (-2, -1), norm: str | None = None
) -> Tensor:
    return _fft_nd("fftn", input, s, dim, norm)


def ifft2(
    input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] = (-2, -1), norm: str | None = None
) -> Tensor:
    return _fft_nd("ifftn", input, s, dim, norm)


def rfft2(
    input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] = (-2, -1), norm: str | None = None
) -> Tensor:
    return _fft_nd("rfftn", input, s, dim, norm)


def irfft2(
    input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] = (-2, -1), norm: str | None = None
) -> Tensor:
    return _fft_nd("irfftn", input, s, dim, norm)


def _fft_hermitian(
    kind: str, input: Tensor, s: Sequence[int] | None, dim: Sequence[int] | None, norm: str | None
) -> Tensor:
    key = "backward" if norm is None else norm.strip().lower()
    if key not in _ffi_dropin.FFT_HERMITIAN_NORM_CODES:
        raise _ffi.FireError(f"Unsupported FFT norm '{norm}'", code="INVALID_ARGUMENT")
    s_arr, s_len = (None, 0) if s is None else _ffi.shape_array([int(v) for v in s])
    d_arr, d_len = (None, 0) if dim is None else _ffi.signed_shape_array([int(v) for v in dim])
    return Tensor._from_handle(
        _ffi.get_lib().fire_fft_hermitian(
            _ffi_dropin.FFT_HERMITIAN_CODES[kind], input.handle, s_arr, s_len, d_arr, d_len,
            _ffi_dropin.FFT_HERMITIAN_NORM_CODES[key],
        )
    )


def hfft2(input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] = (-2, -1), norm: str | None = None) -> Tensor:
    return _fft_hermitian("hfft2", input, s, dim, norm)


def ihfft2(input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] = (-2, -1), norm: str | None = None) -> Tensor:
    return _fft_hermitian("ihfft2", input, s, dim, norm)


def hfftn(input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] | None = None, norm: str | None = None) -> Tensor:
    return _fft_hermitian("hfftn", input, s, dim, norm)


def ihfftn(input: Tensor, s: Sequence[int] | None = None, dim: Sequence[int] | None = None, norm: str | None = None) -> Tensor:
    return _fft_hermitian("ihfftn", input, s, dim, norm)


# ============================================================================
# Frequency Shifts, Grids, Windows, and STFT / iSTFT
# ============================================================================

def _shift(input: Tensor, dim: int | Sequence[int] | None, inverse: bool) -> Tensor:
    if dim is None:
        d_arr, d_len = None, 0
    elif isinstance(dim, int) and not isinstance(dim, bool):
        d_arr, d_len = _ffi.signed_shape_array([int(dim)])
    else:
        d_arr, d_len = _ffi.signed_shape_array([int(v) for v in dim])
    return Tensor._from_handle(_ffi.get_lib().fire_fft_shift(input.handle, d_arr, d_len, int(inverse)))


def fftshift(input: Tensor, dim: int | Sequence[int] | None = None) -> Tensor:
    return _shift(input, dim, False)


def ifftshift(input: Tensor, dim: int | Sequence[int] | None = None) -> Tensor:
    return _shift(input, dim, True)


def fftfreq(n: int, d: float = 1.0, *, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_fft_freq(int(n), float(d), 0, _ffi.parse_dtype(dtype), _ffi.parse_device(device))
    )


def rfftfreq(n: int, d: float = 1.0, *, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_fft_freq(int(n), float(d), 1, _ffi.parse_dtype(dtype), _ffi.parse_device(device))
    )


def _window(kind: str, window_length: int, periodic: bool, dtype: str, device: str) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_window_fn(
            _ffi_med.WINDOW_KIND_CODES[kind], int(window_length), int(bool(periodic)),
            _ffi.parse_dtype(dtype), _ffi.parse_device(device),
        )
    )


def hann_window(window_length: int, periodic: bool = True, *, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return _window("hann", window_length, periodic, dtype, device)


def hamming_window(window_length: int, periodic: bool = True, *, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return _window("hamming", window_length, periodic, dtype, device)


def blackman_window(window_length: int, periodic: bool = True, *, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return _window("blackman", window_length, periodic, dtype, device)


def bartlett_window(window_length: int, periodic: bool = True, *, dtype: str = "f32", device: str = "cpu") -> Tensor:
    return _window("bartlett", window_length, periodic, dtype, device)


def stft(
    input: Tensor,
    n_fft: int,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: Tensor | None = None,
    center: bool = True,
    pad_mode: str = "reflect",
    normalized: bool = False,
    onesided: bool | None = None,
    return_complex: bool = True,
) -> Tensor:
    pm_key = pad_mode.strip().lower()
    if pm_key not in _ffi_med.STFT_PAD_CODES:
        raise _ffi.FireError(f"Unsupported STFT pad_mode '{pad_mode}'", code="INVALID_ARGUMENT")
    os_code = -1 if onesided is None else int(bool(onesided))
    return Tensor._from_handle(
        _ffi.get_lib().fire_stft(
            input.handle, int(n_fft), _opt_pos_i64(hop_length, "hop_length"),
            _opt_pos_i64(win_length, "win_length"), 0 if window is None else window.handle,
            int(bool(center)), _ffi_med.STFT_PAD_CODES[pm_key], int(bool(normalized)),
            os_code, int(bool(return_complex)),
        )
    )


def istft(
    input: Tensor,
    n_fft: int,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: Tensor | None = None,
    center: bool = True,
    normalized: bool = False,
    onesided: bool | None = None,
    length: int | None = None,
) -> Tensor:
    os_code = -1 if onesided is None else int(bool(onesided))
    return Tensor._from_handle(
        _ffi.get_lib().fire_istft(
            input.handle, int(n_fft), _opt_pos_i64(hop_length, "hop_length"),
            _opt_pos_i64(win_length, "win_length"), 0 if window is None else window.handle,
            int(bool(center)), int(bool(normalized)), os_code, _opt_pos_i64(length, "length"),
        )
    )


__all__ = [
    "complex", "polar", "view_as_real", "view_as_complex", "real", "imag", "conj", "angle",
    "fft", "ifft", "rfft", "irfft", "hfft", "ihfft",
    "fft2", "ifft2", "rfft2", "irfft2", "hfft2", "ihfft2", "fftn", "ifftn", "rfftn", "irfftn", "hfftn", "ihfftn",
    "fftshift", "ifftshift", "fftfreq", "rfftfreq",
    "hann_window", "hamming_window", "blackman_window", "bartlett_window",
    "stft", "istft",
]
