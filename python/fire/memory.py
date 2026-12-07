"""Runtime memory inspection, device queries, backend execution telemetry, and `no_grad`."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from . import _ffi


def memory_stats(device: str = "cpu") -> dict[str, Any]:
    """Returns active, peak active, and pooled memory allocator statistics for `device`."""
    return _ffi.take_json_string(_ffi.get_lib().fire_memory_stats_json(_ffi.parse_device(device)))


def reset_peak_memory(device: str = "cpu") -> None:
    """Resets the peak active memory watermark for `device`."""
    _ffi.check_status(_ffi.get_lib().fire_reset_peak_memory(_ffi.parse_device(device)))


def empty_cache(device: str = "cpu") -> None:
    """Releases idle pooled allocations back to the OS or OpenCL driver."""
    _ffi.check_status(_ffi.get_lib().fire_empty_cache(_ffi.parse_device(device)))


def clear_kernel_cache() -> None:
    """Clears in-memory and on-disk compiled OpenCL kernel caches for cold-compile measurement."""
    _ffi.check_status(_ffi.get_lib().fire_clear_kernel_cache())


def synchronize(device: str = "cpu") -> None:
    """Synchronizes the device command queue (`clFinish` on iGPU; no-op on CPU/Meta)."""
    _ffi.check_status(_ffi.get_lib().fire_synchronize(_ffi.parse_device(device)))


def execution_stats() -> dict[str, Any]:
    """Returns backend execution counts (`cpu_ops`, `igpu_ops`, `cpu_fallback_ops`, cache flags)."""
    return _ffi.take_json_string(_ffi.get_lib().fire_execution_stats_json())


def reset_execution_stats() -> None:
    """Resets global backend execution counters."""
    _ffi.check_status(_ffi.get_lib().fire_reset_execution_stats())


def igpu_is_available() -> bool:
    """Returns `True` if a native OpenCL iGPU device is available."""
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_igpu_is_available()))


def device_name(device: str = "cpu") -> str:
    """Returns the human-readable backend/hardware name for `device`."""
    info = _ffi.take_json_string(_ffi.get_lib().fire_device_name_json(_ffi.parse_device(device)))
    return str(info.get("name", device))


def is_grad_enabled() -> bool:
    """Returns `True` if autograd graph recording is enabled on the current thread."""
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_is_grad_enabled()))


def set_grad_enabled(enabled: bool) -> None:
    """Sets autograd graph recording on the current thread."""
    _ffi.check_nonneg(_ffi.get_lib().fire_autograd_set_grad_enabled(int(bool(enabled))))


@contextmanager
def no_grad() -> Iterator[None]:
    """Context manager disabling autograd recording, restoring the prior state on exit."""
    prev = _ffi.check_nonneg(_ffi.get_lib().fire_autograd_set_grad_enabled(0))
    try:
        yield
    finally:
        _ffi.check_nonneg(_ffi.get_lib().fire_autograd_set_grad_enabled(prev))


def cuda_kernel_names() -> list[str]:
    """Returns all standalone CUDA NVRTC kernel names registered in `fire-backend`."""
    return list(_ffi.take_json_string(_ffi.get_lib().fire_cuda_kernel_names_json()))


def rocm_kernel_names() -> list[str]:
    """Returns all standalone ROCm HIPRTC kernel names registered in `fire-backend`."""
    return list(_ffi.take_json_string(_ffi.get_lib().fire_rocm_kernel_names_json()))


def rocm_driver_version() -> int | None:
    """Returns the discovered ROCm HIP driver version integer, or `None` if unavailable."""
    ver = int(_ffi.get_lib().fire_rocm_driver_version())
    if ver < 0:
        _, msg = _ffi.last_error()
        if msg:
            _ffi.raise_last_error()
        return None
    return ver
