"""PyTorch-compatible `fire.cuda`, `fire.rocm`, `fire.igpu`, and `fire.backends` namespaces."""

from __future__ import annotations

from ctypes import byref, c_uint64, create_string_buffer
import sys
import threading
from types import ModuleType
from typing import Any, Callable

from . import _ffi, _ffi_surface, gpu_async
from .types_surface import device as _FireDevice, normalize_device as _normalize_device

_NAME_BUF_LEN: int = 256
_TLS = threading.local()


def _get_current(backend: str) -> int:
    return int(getattr(_TLS, backend, 0))


def _set_current_raw(backend: str, ordinal: int) -> None:
    setattr(_TLS, backend, int(ordinal))


def _resolve_ordinal(
    backend: str,
    idx: Any,
    *,
    allow_none: bool = True,
    validate_upper: Callable[[], int] | None = None,
) -> int:
    if idx is None:
        if not allow_none:
            raise _ffi.FireError(f"{backend}: device index cannot be None", code="INVALID_ARGUMENT")
        return _get_current(backend)
    if isinstance(idx, bool):
        raise _ffi.FireError(f"{backend}: device index must be an int, not bool", code="INVALID_ARGUMENT")
    if isinstance(idx, int):
        ordinal = int(idx)
    elif isinstance(idx, (str, _FireDevice)) or isinstance(getattr(idx, "type", None), str):
        dev = _normalize_device(idx)
        if dev.type != backend:
            raise _ffi.FireError(
                f"Expected a '{backend}' device, got '{dev}'", code="INVALID_ARGUMENT"
            )
        ordinal = _get_current(backend) if dev.index is None else int(dev.index)
    else:
        raise _ffi.FireError(
            f"{backend}: unsupported device specification {idx!r}", code="INVALID_ARGUMENT"
        )
    if ordinal < 0:
        raise _ffi.FireError(
            f"{backend}: device ordinal must be non-negative, got {ordinal}", code="INVALID_ARGUMENT"
        )
    if validate_upper is not None:
        count = validate_upper()
        if count > 0 and ordinal >= count:
            raise _ffi.FireError(
                f"{backend}: device ordinal {ordinal} out of range (device_count={count})",
                code="INVALID_ARGUMENT",
            )
    return ordinal


def _query_memory_stat(device_kind: int, ordinal: int, slot: int) -> int:
    out = c_uint64(0)
    ptrs: list[Any] = [None, None, None, None]
    ptrs[slot] = byref(out)
    _ffi.check_status(
        _ffi.get_lib().fire_device_memory_stats(device_kind, ordinal, ptrs[0], ptrs[1], ptrs[2], ptrs[3])
    )
    return int(out.value)


def _manual_seed_native(seed: int) -> None:
    res = int(_ffi.get_lib().fire_manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF))
    if res == 0:
        _, msg = _ffi.last_error()
        if msg:
            _ffi.raise_last_error()


def _read_cstr_name(call: Callable[[Any, int], int]) -> str:
    buf = create_string_buffer(_NAME_BUF_LEN)
    _ffi.check_status(call(buf, _NAME_BUF_LEN))
    return buf.value.decode("utf-8", errors="replace")


def _check_usize_result(val: int) -> int:
    ival = int(val)
    if ival == 0:
        _, msg = _ffi.last_error()
        if msg:
            _ffi.raise_last_error()
    return ival


def _build_device_module(
    backend: str,
    full_name: str,
    *,
    is_available_fn: Callable[[], bool],
    device_count_fn: Callable[[], int],
    get_name_fn: Callable[[int], str],
    extra: dict[str, Any] | None = None,
) -> ModuleType:
    device_kind = _ffi_surface.DEVICE_KIND_CODES[backend]

    def current_device() -> int:
        return _get_current(backend)

    def set_device(device: Any) -> None:
        ordinal = _resolve_ordinal(
            backend, device, allow_none=False, validate_upper=device_count_fn
        )
        _set_current_raw(backend, ordinal)

    class _DeviceGuard:
        """Context manager temporarily switching the active device ordinal on this thread."""

        def __init__(self, device: Any) -> None:
            self.idx: int | None = (
                None if device is None else _resolve_ordinal(backend, device, allow_none=False)
            )
            self._prev_idx: int = _get_current(backend)

        def __enter__(self) -> _DeviceGuard:
            self._prev_idx = _get_current(backend)
            if self.idx is not None:
                set_device(self.idx)
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            _set_current_raw(backend, self._prev_idx)

    _DeviceGuard.__name__ = "device"
    _DeviceGuard.__qualname__ = f"{full_name}.device"

    def get_device_name(device: Any = None) -> str:
        ordinal = _resolve_ordinal(backend, device, validate_upper=device_count_fn)
        return get_name_fn(ordinal)

    def synchronize(device: Any = None) -> None:
        ordinal = _resolve_ordinal(backend, device, validate_upper=device_count_fn)
        _ffi.check_status(_ffi.get_lib().fire_device_synchronize(device_kind, ordinal))

    def empty_cache(device: Any = None) -> None:
        ordinal = _resolve_ordinal(backend, device, validate_upper=device_count_fn)
        _ffi.check_status(_ffi.get_lib().fire_device_empty_cache(device_kind, ordinal))

    def memory_allocated(device: Any = None) -> int:
        return _query_memory_stat(device_kind, _resolve_ordinal(backend, device, validate_upper=device_count_fn), 0)

    def max_memory_allocated(device: Any = None) -> int:
        return _query_memory_stat(device_kind, _resolve_ordinal(backend, device, validate_upper=device_count_fn), 1)

    def memory_reserved(device: Any = None) -> int:
        return _query_memory_stat(device_kind, _resolve_ordinal(backend, device, validate_upper=device_count_fn), 2)

    def max_memory_reserved(device: Any = None) -> int:
        return _query_memory_stat(device_kind, _resolve_ordinal(backend, device, validate_upper=device_count_fn), 3)

    def reset_peak_memory_stats(device: Any = None) -> None:
        ordinal = _resolve_ordinal(backend, device, validate_upper=device_count_fn)
        _ffi.check_status(_ffi.get_lib().fire_device_reset_peak_memory_stats(device_kind, ordinal))

    def manual_seed(seed: int) -> None:
        _manual_seed_native(seed)

    def manual_seed_all(seed: int) -> None:
        _manual_seed_native(seed)

    attrs: dict[str, Any] = {
        "is_available": is_available_fn,
        "device_count": device_count_fn,
        "current_device": current_device,
        "set_device": set_device,
        "device": _DeviceGuard,
        "get_device_name": get_device_name,
        "synchronize": synchronize,
        "empty_cache": empty_cache,
        "memory_allocated": memory_allocated,
        "max_memory_allocated": max_memory_allocated,
        "memory_reserved": memory_reserved,
        "max_memory_reserved": max_memory_reserved,
        "reset_peak_memory_stats": reset_peak_memory_stats,
        "manual_seed": manual_seed,
        "manual_seed_all": manual_seed_all,
    }
    if extra:
        attrs.update(extra)

    mod = ModuleType(full_name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    mod.__all__ = list(attrs.keys())  # type: ignore[attr-defined]
    sys.modules[full_name] = mod
    return mod


# ============================================================================
# `fire.cuda`
# ============================================================================

def _cuda_is_available() -> bool:
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_cuda_is_available()))


def _cuda_device_count() -> int:
    return _ffi.check_nonneg(_ffi.get_lib().fire_cuda_device_count())


def _cuda_get_name(ordinal: int) -> str:
    return _read_cstr_name(lambda buf, n: _ffi.get_lib().fire_cuda_get_device_name(ordinal, buf, n))


def _cuda_get_device_capability(device: Any = None) -> tuple[int, int]:
    _resolve_ordinal("cuda", device, validate_upper=_cuda_device_count)
    return (8, 0) if _cuda_is_available() else (0, 0)


def _cuda_is_bf16_supported() -> bool:
    if not _cuda_is_available():
        return False
    cap_fn = getattr(cuda, "get_device_capability", _cuda_get_device_capability)
    return int(cap_fn()[0]) >= 8


def _cuda_kernel_catalog_count() -> int:
    return _check_usize_result(_ffi.get_lib().fire_cuda_kernel_catalog_count())


cuda: ModuleType = _build_device_module(
    "cuda",
    "fire.cuda",
    is_available_fn=_cuda_is_available,
    device_count_fn=_cuda_device_count,
    get_name_fn=_cuda_get_name,
    extra={
        "get_device_capability": _cuda_get_device_capability,
        "is_bf16_supported": _cuda_is_bf16_supported,
        "kernel_catalog_count": _cuda_kernel_catalog_count,
        "Stream": gpu_async.Stream,
        "Event": gpu_async.Event,
        "CUDAGraph": gpu_async.CUDAGraph,
        "stream": gpu_async.cuda_stream,
        "current_stream": gpu_async.current_stream,
        "default_stream": gpu_async.default_stream,
        "set_stream": gpu_async.cuda_set_stream,
        "graph": gpu_async.cuda_graph,
        "cuda_graph": gpu_async.cuda_graph,
        "cusolver_available": gpu_async.cusolver_available,
        "training_plan": gpu_async.cuda_training_plan,
        "TrainingPlan": gpu_async.CudaTrainingPlan,
    },
)


# ============================================================================
# `fire.rocm`
# ============================================================================

def _rocm_is_available() -> bool:
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_rocm_is_available()))


def _rocm_device_count() -> int:
    return _ffi.check_nonneg(_ffi.get_lib().fire_rocm_device_count())


def _rocm_get_name(ordinal: int) -> str:
    return _read_cstr_name(lambda buf, n: _ffi.get_lib().fire_rocm_get_device_name(ordinal, buf, n))


def _rocm_kernel_catalog_count() -> int:
    return _check_usize_result(_ffi.get_lib().fire_rocm_kernel_catalog_count())


rocm: ModuleType = _build_device_module(
    "rocm",
    "fire.rocm",
    is_available_fn=_rocm_is_available,
    device_count_fn=_rocm_device_count,
    get_name_fn=_rocm_get_name,
    extra={
        "kernel_catalog_count": _rocm_kernel_catalog_count,
        "Stream": gpu_async.RocmStream,
        "Event": gpu_async.RocmEvent,
        "HIPGraph": gpu_async.HIPGraph,
        "stream": gpu_async.rocm_stream,
        "current_stream": gpu_async.rocm_current_stream,
        "default_stream": gpu_async.rocm_default_stream,
        "set_stream": gpu_async.rocm_set_stream,
        "graph": gpu_async.rocm_graph,
        "rocsolver_available": gpu_async.rocsolver_available,
    },
)


# ============================================================================
# `fire.igpu`
# ============================================================================

def _igpu_is_available() -> bool:
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_igpu_is_available()))


def _igpu_device_count() -> int:
    return _check_usize_result(_ffi.get_lib().fire_igpu_device_count())


def _igpu_get_name(_ordinal: int) -> str:
    return _read_cstr_name(lambda buf, n: _ffi.get_lib().fire_igpu_get_device_name(buf, n))


igpu: ModuleType = _build_device_module(
    "igpu",
    "fire.igpu",
    is_available_fn=_igpu_is_available,
    device_count_fn=_igpu_device_count,
    get_name_fn=_igpu_get_name,
)


# ============================================================================
# `fire.backends` (`cuda`, `cudnn`, `mps`)
# ============================================================================

class _CudaMatmulFlags:
    """Mutable CUDA matmul precision flags matching `torch.backends.cuda.matmul`."""

    __slots__ = ("_allow_tf32", "_allow_fp16_reduced_precision_reduction", "_allow_bf16_reduced_precision_reduction")

    def __init__(self) -> None:
        self._allow_tf32: bool = False
        self._allow_fp16_reduced_precision_reduction: bool = True
        self._allow_bf16_reduced_precision_reduction: bool = True

    @property
    def allow_tf32(self) -> bool:
        return self._allow_tf32

    @allow_tf32.setter
    def allow_tf32(self, value: bool) -> None:
        self._allow_tf32 = bool(value)

    @property
    def allow_fp16_reduced_precision_reduction(self) -> bool:
        return self._allow_fp16_reduced_precision_reduction

    @allow_fp16_reduced_precision_reduction.setter
    def allow_fp16_reduced_precision_reduction(self, value: bool) -> None:
        self._allow_fp16_reduced_precision_reduction = bool(value)

    @property
    def allow_bf16_reduced_precision_reduction(self) -> bool:
        return self._allow_bf16_reduced_precision_reduction

    @allow_bf16_reduced_precision_reduction.setter
    def allow_bf16_reduced_precision_reduction(self, value: bool) -> None:
        self._allow_bf16_reduced_precision_reduction = bool(value)


_sdp_flags: dict[str, bool] = {"flash": True, "math": True, "mem_efficient": True}

backends_cuda: ModuleType = ModuleType("fire.backends.cuda")
backends_cuda.is_built = lambda: _cuda_kernel_catalog_count() > 0  # type: ignore[attr-defined]
backends_cuda.matmul = _CudaMatmulFlags()  # type: ignore[attr-defined]
backends_cuda.flash_sdp_enabled = lambda: _sdp_flags["flash"]  # type: ignore[attr-defined]
backends_cuda.math_sdp_enabled = lambda: _sdp_flags["math"]  # type: ignore[attr-defined]
backends_cuda.mem_efficient_sdp_enabled = lambda: _sdp_flags["mem_efficient"]  # type: ignore[attr-defined]
backends_cuda.enable_flash_sdp = lambda enabled: _sdp_flags.__setitem__("flash", bool(enabled))  # type: ignore[attr-defined]
backends_cuda.enable_math_sdp = lambda enabled: _sdp_flags.__setitem__("math", bool(enabled))  # type: ignore[attr-defined]
backends_cuda.enable_mem_efficient_sdp = lambda enabled: _sdp_flags.__setitem__("mem_efficient", bool(enabled))  # type: ignore[attr-defined]
backends_cuda.__all__ = [  # type: ignore[attr-defined]
    "is_built", "matmul",
    "flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled",
    "enable_flash_sdp", "enable_math_sdp", "enable_mem_efficient_sdp",
]

backends_cudnn: ModuleType = ModuleType("fire.backends.cudnn")
backends_cudnn.is_available = lambda: False  # type: ignore[attr-defined]
backends_cudnn.enabled = True  # type: ignore[attr-defined]
backends_cudnn.deterministic = False  # type: ignore[attr-defined]
backends_cudnn.benchmark = False  # type: ignore[attr-defined]
backends_cudnn.allow_tf32 = True  # type: ignore[attr-defined]
backends_cudnn.version = lambda: None  # type: ignore[attr-defined]
backends_cudnn.__all__ = ["is_available", "enabled", "deterministic", "benchmark", "allow_tf32", "version"]  # type: ignore[attr-defined]

backends_mps: ModuleType = ModuleType("fire.backends.mps")
backends_mps.is_available = lambda: False  # type: ignore[attr-defined]
backends_mps.is_built = lambda: False  # type: ignore[attr-defined]
backends_mps.__all__ = ["is_available", "is_built"]  # type: ignore[attr-defined]

backends: ModuleType = ModuleType("fire.backends")
backends.__path__ = []  # type: ignore[attr-defined]
backends.cuda = backends_cuda  # type: ignore[attr-defined]
backends.cudnn = backends_cudnn  # type: ignore[attr-defined]
backends.mps = backends_mps  # type: ignore[attr-defined]
backends.__all__ = ["cuda", "cudnn", "mps"]  # type: ignore[attr-defined]

sys.modules["fire.backends"] = backends
sys.modules["fire.backends.cuda"] = backends_cuda
sys.modules["fire.backends.cudnn"] = backends_cudnn
sys.modules["fire.backends.mps"] = backends_mps

__all__ = ["cuda", "rocm", "igpu", "backends"]
