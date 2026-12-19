"""Async GPU runtime: CUDA/ROCm `Stream`, `Event`, `CUDAGraph`, `HIPGraph`, and solver probes."""

from __future__ import annotations

from contextlib import contextmanager
from ctypes import byref, c_double, c_int32
import sys
from typing import Any, Callable, Iterator

from . import _ffi, _ffi_longtail_sys, types_surface

_BACKEND_CUDA, _BACKEND_ROCM = 0, 1
_BACKEND_NAMES: dict[int, str] = {_BACKEND_CUDA: "cuda", _BACKEND_ROCM: "rocm"}
_CAPTURE_MODES: frozenset[str] = frozenset({"global", "thread_local", "relaxed"})


def _validate_backend(backend: int) -> int:
    b = int(backend)
    if b not in _BACKEND_NAMES:
        raise _ffi.FireError(f"Unknown GPU backend kind {backend} (expected 0=cuda or 1=rocm)", code="INVALID_ARGUMENT")
    return b


def _current_ordinal(backend: int) -> int:
    db = sys.modules.get("fire.device_backends")
    return int(db._get_current(_BACKEND_NAMES[backend])) if db is not None else 0


def _resolve_ordinal(backend: int, device: Any) -> int:
    name = _BACKEND_NAMES[backend]
    if device is None:
        return _current_ordinal(backend)
    if isinstance(device, bool):
        raise _ffi.FireError(f"{name}: device ordinal must be an int, not bool", code="INVALID_ARGUMENT")
    if isinstance(device, int):
        ordinal = int(device)
    elif isinstance(device, (str, types_surface.device)) or isinstance(getattr(device, "type", None), str):
        dev = types_surface.normalize_device(device)
        if dev.type != name:
            raise _ffi.FireError(f"Expected a '{name}' device, got '{dev}'", code="INVALID_ARGUMENT")
        ordinal = _current_ordinal(backend) if dev.index is None else int(dev.index)
    else:
        raise _ffi.FireError(f"{name}: unsupported device specification {device!r}", code="INVALID_ARGUMENT")
    if ordinal < 0:
        raise _ffi.FireError(f"{name}: device ordinal must be non-negative, got {ordinal}", code="INVALID_ARGUMENT")
    return ordinal


def _require_kind(obj: Any, cls: type, label: str, backend: int) -> Any:
    if not isinstance(obj, cls):
        raise _ffi.FireError(f"Expected {label}, got {type(obj).__name__}", code="INVALID_ARGUMENT")
    if obj._backend != backend:
        raise _ffi.FireError(
            f"{label} backend mismatch: expected '{_BACKEND_NAMES[backend]}', got '{_BACKEND_NAMES[obj._backend]}'",
            code="DEVICE_MISMATCH",
        )
    return obj


def _lib() -> Any:
    return _ffi_longtail_sys.get_lib()


def _safe_free(obj: Any, fn_name: str, _get_lib: Callable[[], Any] = _lib) -> None:
    h = getattr(obj, "_handle", 0)
    if h:
        obj._handle = 0
        try:
            getattr(_get_lib(), fn_name)(h)
        except Exception:
            pass


class Stream:
    """Asynchronous GPU execution stream backed by native CUDA/ROCm runtime handles."""

    _DEFAULT_BACKEND: int = _BACKEND_CUDA
    __slots__ = ("_backend", "_handle")

    def __init__(
        self, device: Any = None, priority: int = 0, *, _backend: int | None = None, _handle: int | None = None
    ) -> None:
        backend = _validate_backend(self._DEFAULT_BACKEND if _backend is None else _backend)
        self._backend: int = backend
        if _handle is not None:
            self._handle: int = _ffi.check_handle(_handle)
            return
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise _ffi.FireError(f"Stream priority must be an int, got {priority!r}", code="INVALID_ARGUMENT")
        self._handle = _ffi.check_handle(
            _lib().fire_gpu_stream_new(backend, _resolve_ordinal(backend, device), int(priority))
        )

    @classmethod
    def _from_handle(cls, handle: int, backend: int) -> Stream:
        return (RocmStream if backend == _BACKEND_ROCM else Stream)(_backend=backend, _handle=handle)

    def __del__(self, _free: Callable[[Any, str], None] = _safe_free) -> None: _free(self, "fire_gpu_stream_free")
    @property
    def handle(self) -> int: return self._handle
    @property
    def stream_id(self) -> int: return _ffi.check_nonneg(_lib().fire_gpu_stream_id(self._handle))
    @property
    def device_index(self) -> int: return _ffi.check_nonneg(_lib().fire_gpu_stream_ordinal(self._handle))
    @property
    def device(self) -> types_surface.device: return types_surface.device(_BACKEND_NAMES[self._backend], self.device_index)

    @property
    def priority(self) -> int:
        out = c_int32(0)
        _ffi.check_status(_lib().fire_gpu_stream_priority(self._handle, byref(out)))
        return int(out.value)

    def synchronize(self) -> None: _ffi.check_status(_lib().fire_gpu_stream_synchronize(self._handle))
    def query(self) -> bool: return bool(_ffi.check_nonneg(_lib().fire_gpu_stream_query(self._handle)))

    def wait_event(self, event: Event) -> None:
        ev = _require_kind(event, Event, "Event", self._backend)
        _ffi.check_status(_lib().fire_gpu_stream_wait_event(self._handle, ev._handle))

    def wait_stream(self, other: Stream) -> None:
        st = _require_kind(other, Stream, "Stream", self._backend)
        _ffi.check_status(_lib().fire_gpu_stream_wait_stream(self._handle, st._handle))

    def record_event(self, event: Event | None = None) -> Event:
        if event is None:
            ev_h = _ffi.check_handle(_lib().fire_gpu_stream_record_event(self._handle, 0))
            return Event._from_handle(ev_h, self._backend, enable_timing=False)
        ev = _require_kind(event, Event, "Event", self._backend)
        ret_h = _ffi.check_handle(_lib().fire_gpu_stream_record_event(self._handle, ev._handle))
        if ret_h != ev._handle:
            _lib().fire_gpu_event_free(ret_h)
        return ev

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Stream):
            return NotImplemented
        return self._backend == other._backend and self.device_index == other.device_index and self.stream_id == other.stream_id

    def __hash__(self) -> int: return hash((self._backend, self.device_index, self.stream_id))
    def __repr__(self) -> str: return f"<fire.{_BACKEND_NAMES[self._backend]}.Stream device={self.device} stream_id={self.stream_id}>"


class RocmStream(Stream):
    """ROCm HIP execution stream (`_backend=1`)."""
    _DEFAULT_BACKEND: int = _BACKEND_ROCM
    __slots__ = ()


class Event:
    """Asynchronous GPU synchronization and timing event backed by CUDA/ROCm runtime handles."""
    _DEFAULT_BACKEND: int = _BACKEND_CUDA
    __slots__ = ("_backend", "_handle", "_enable_timing", "_blocking", "_interprocess")

    def __init__(
        self, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False,
        *, device: Any = None, _backend: int | None = None, _handle: int | None = None,
    ) -> None:
        backend = _validate_backend(self._DEFAULT_BACKEND if _backend is None else _backend)
        self._backend, self._enable_timing = backend, bool(enable_timing)
        self._blocking, self._interprocess = bool(blocking), bool(interprocess)
        if _handle is not None:
            self._handle: int = _ffi.check_handle(_handle)
            return
        self._handle = _ffi.check_handle(_lib().fire_gpu_event_new(backend, _resolve_ordinal(backend, device), int(self._enable_timing)))

    @classmethod
    def _from_handle(cls, handle: int, backend: int, *, enable_timing: bool = False) -> Event:
        return (RocmEvent if backend == _BACKEND_ROCM else Event)(enable_timing=enable_timing, _backend=backend, _handle=handle)

    def __del__(self, _free: Callable[[Any, str], None] = _safe_free) -> None: _free(self, "fire_gpu_event_free")
    @property
    def handle(self) -> int: return self._handle
    @property
    def enable_timing(self) -> bool: return self._enable_timing

    def record(self, stream: Stream | None = None) -> None:
        _ffi.check_status(_lib().fire_gpu_event_record(self._handle, 0 if stream is None else _require_kind(stream, Stream, "Stream", self._backend)._handle))

    def wait(self, stream: Stream | None = None) -> None:
        _ffi.check_status(_lib().fire_gpu_event_wait(self._handle, 0 if stream is None else _require_kind(stream, Stream, "Stream", self._backend)._handle))

    def synchronize(self) -> None: _ffi.check_status(_lib().fire_gpu_event_synchronize(self._handle))
    def query(self) -> bool: return bool(_ffi.check_nonneg(_lib().fire_gpu_event_query(self._handle)))

    def elapsed_time(self, end_event: Event) -> float:
        end = _require_kind(end_event, Event, "Event", self._backend)
        out_ms = c_double(0.0)
        _ffi.check_status(_lib().fire_gpu_event_elapsed_time(self._handle, end._handle, byref(out_ms)))
        return float(out_ms.value)

    def __repr__(self) -> str: return f"<fire.{_BACKEND_NAMES[self._backend]}.Event handle={self._handle} timing={self._enable_timing}>"


class RocmEvent(Event):
    """ROCm HIP synchronization/timing event (`_backend=1`)."""
    _DEFAULT_BACKEND: int = _BACKEND_ROCM
    __slots__ = ()


class _GPUGraph:
    """Base CUDA/HIP graph capture and replay controller."""
    _DEFAULT_BACKEND: int = _BACKEND_CUDA
    __slots__ = ("_backend", "_ordinal", "_handle", "_recorded_fns")

    def __init__(self, device: Any = None, *, _backend: int | None = None) -> None:
        backend = _validate_backend(self._DEFAULT_BACKEND if _backend is None else _backend)
        self._backend, self._ordinal = backend, _resolve_ordinal(backend, device)
        self._handle: int = _ffi.check_handle(_lib().fire_gpu_graph_new(backend, self._ordinal))
        self._recorded_fns: list[Callable[[], Any]] = []

    def __del__(self, _free: Callable[[Any, str], None] = _safe_free) -> None: _free(self, "fire_gpu_graph_free")
    @property
    def handle(self) -> int: return self._handle
    @property
    def is_capturing(self) -> bool: return bool(_ffi.check_nonneg(_lib().fire_gpu_graph_is_capturing(self._handle)))
    @property
    def is_captured(self) -> bool: return bool(_ffi.check_nonneg(_lib().fire_gpu_graph_is_captured(self._handle)))
    @property
    def replay_count(self) -> int: return _ffi.check_nonneg(_lib().fire_gpu_graph_replay_count(self._handle))

    def capture_begin(self, pool: Any = None, capture_error_mode: str = "global", stream: Stream | None = None) -> None:
        _ = pool
        if not isinstance(capture_error_mode, str) or capture_error_mode not in _CAPTURE_MODES:
            raise _ffi.FireError(f"Invalid capture_error_mode {capture_error_mode!r}", code="INVALID_ARGUMENT")
        sh = 0 if stream is None else _require_kind(stream, Stream, "Stream", self._backend)._handle
        _ffi.check_status(_lib().fire_gpu_graph_capture_begin(self._handle, sh))
        self._recorded_fns.clear()

    def capture_end(self) -> None: _ffi.check_status(_lib().fire_gpu_graph_capture_end(self._handle))

    def record_fn(self, fn: Callable[[], Any]) -> Any:
        """Executes and records a Python callable for replay alongside native graph capture."""
        if not callable(fn):
            raise _ffi.FireError(f"record_fn expected a callable, got {type(fn).__name__}", code="INVALID_ARGUMENT")
        if not self.is_capturing:
            raise _ffi.FireError("Cannot call record_fn while graph is not capturing", code="INVALID_ARGUMENT")
        self._recorded_fns.append(fn)
        return fn()

    def replay(self) -> None:
        _ffi.check_status(_lib().fire_gpu_graph_replay(self._handle))
        for fn in self._recorded_fns:
            fn()

    def reset(self) -> None:
        _ffi.check_status(_lib().fire_gpu_graph_reset(self._handle))
        self._recorded_fns.clear()


class CUDAGraph(_GPUGraph):
    """CUDA Graph capture and replay wrapper (`fire.cuda.CUDAGraph`)."""
    _DEFAULT_BACKEND: int = _BACKEND_CUDA
    __slots__ = ()

class HIPGraph(_GPUGraph):
    """ROCm HIP Graph capture and replay wrapper (`fire.rocm.HIPGraph`)."""
    _DEFAULT_BACKEND: int = _BACKEND_ROCM
    __slots__ = ()

def current_stream(device: Any = None, *, _backend: int = _BACKEND_CUDA) -> Stream:
    backend = _validate_backend(_backend)
    return Stream._from_handle(_ffi.check_handle(_lib().fire_gpu_stream_current(backend, _resolve_ordinal(backend, device))), backend)

def default_stream(device: Any = None, *, _backend: int = _BACKEND_CUDA) -> Stream:
    backend = _validate_backend(_backend)
    return Stream._from_handle(_ffi.check_handle(_lib().fire_gpu_stream_default(backend, _resolve_ordinal(backend, device))), backend)

def set_stream(s: Stream) -> Stream:
    if not isinstance(s, Stream):
        raise _ffi.FireError(f"set_stream expected Stream, got {type(s).__name__}", code="INVALID_ARGUMENT")
    return Stream._from_handle(_ffi.check_handle(_lib().fire_gpu_stream_set_current(s._handle)), s._backend)

def cuda_set_stream(s: Stream) -> Stream: return set_stream(_require_kind(s, Stream, "Stream", _BACKEND_CUDA))
def rocm_current_stream(device: Any = None) -> Stream: return current_stream(device, _backend=_BACKEND_ROCM)
def rocm_default_stream(device: Any = None) -> Stream: return default_stream(device, _backend=_BACKEND_ROCM)
def rocm_set_stream(s: Stream) -> Stream: return set_stream(_require_kind(s, Stream, "Stream", _BACKEND_ROCM))


class stream:
    """Context manager selecting a given GPU `Stream` and restoring the prior stream on exit."""

    _EXPECTED_BACKEND: int | None = None
    __slots__ = ("_stream", "_prev_stream")

    def __init__(self, s: Stream | None) -> None:
        if s is not None:
            if self._EXPECTED_BACKEND is not None:
                _require_kind(s, Stream, "Stream", self._EXPECTED_BACKEND)
            elif not isinstance(s, Stream):
                raise _ffi.FireError(f"stream() expected Stream or None, got {type(s).__name__}", code="INVALID_ARGUMENT")
        self._stream, self._prev_stream = s, None

    def __enter__(self) -> Stream | None:
        if self._stream is not None:
            self._prev_stream = set_stream(self._stream)
        return self._stream

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        prev, self._prev_stream = self._prev_stream, None
        if prev is not None:
            set_stream(prev)


class cuda_stream(stream):
    """CUDA-specific stream context manager rejecting non-CUDA streams with `DEVICE_MISMATCH`."""
    _EXPECTED_BACKEND: int | None = _BACKEND_CUDA
    __slots__ = ()


class rocm_stream(stream):
    """ROCm-specific stream context manager rejecting non-ROCm streams with `DEVICE_MISMATCH`."""
    _EXPECTED_BACKEND: int | None = _BACKEND_ROCM
    __slots__ = ()


class graph:
    """Context manager capturing stream work into a `CUDAGraph` or `HIPGraph`."""

    _EXPECTED_BACKEND: int | None = None
    __slots__ = ("_graph", "_pool", "_capture_error_mode", "_stream", "_prev_stream")

    def __init__(self, cuda_graph: _GPUGraph, pool: Any = None, stream: Stream | None = None, capture_error_mode: str = "global") -> None:
        if self._EXPECTED_BACKEND is not None:
            _require_kind(cuda_graph, _GPUGraph, "CUDAGraph/HIPGraph", self._EXPECTED_BACKEND)
        elif not isinstance(cuda_graph, _GPUGraph):
            raise _ffi.FireError(f"graph() expected CUDAGraph or HIPGraph, got {type(cuda_graph).__name__}", code="INVALID_ARGUMENT")
        self._graph, self._pool, self._capture_error_mode, self._prev_stream = cuda_graph, pool, capture_error_mode, None
        if stream is None:
            self._stream: Stream = (RocmStream if cuda_graph._backend == _BACKEND_ROCM else Stream)(device=cuda_graph._ordinal)
        else:
            self._stream = _require_kind(stream, Stream, "Stream", cuda_graph._backend)

    def __enter__(self) -> _GPUGraph:
        self._prev_stream = set_stream(self._stream)
        try:
            self._graph.capture_begin(pool=self._pool, capture_error_mode=self._capture_error_mode, stream=self._stream)
        except BaseException:
            prev, self._prev_stream = self._prev_stream, None
            if prev is not None:
                set_stream(prev)
            raise
        return self._graph

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            self._graph.capture_end() if exc_type is None else self._graph.reset()
        finally:
            prev, self._prev_stream = self._prev_stream, None
            if prev is not None:
                set_stream(prev)


class cuda_graph(graph):
    """CUDA-specific graph context manager rejecting non-CUDA graphs with `DEVICE_MISMATCH`."""
    _EXPECTED_BACKEND: int | None = _BACKEND_CUDA
    __slots__ = ()


class rocm_graph(graph):
    """ROCm-specific graph context manager rejecting non-ROCm graphs with `DEVICE_MISMATCH`."""
    _EXPECTED_BACKEND: int | None = _BACKEND_ROCM
    __slots__ = ()


def cusolver_available() -> bool: return bool(_ffi.check_nonneg(_lib().fire_gpu_solver_available(_BACKEND_CUDA)))
def rocsolver_available() -> bool: return bool(_ffi.check_nonneg(_lib().fire_gpu_solver_available(_BACKEND_ROCM)))


_TRAINING_PLAN_COMMANDS: dict[str, int] = {
    "release": 0, "capture": 1, "freeze": 2, "begin": 3, "end": 4, "pause": 4, "stats": 5,
}


def cuda_training_plan(command: int | str = "stats") -> dict[str, int]:
    """Controls the experimental CUDA:0 training arena planner and returns allocator counters."""
    if isinstance(command, str):
        code = _TRAINING_PLAN_COMMANDS.get(command.strip().lower())
    elif isinstance(command, int) and not isinstance(command, bool) and 0 <= command <= 5:
        code = int(command)
    else:
        code = None
    if code is None:
        raise _ffi.FireError(f"cuda_training_plan: invalid command {command!r}", code="INVALID_ARGUMENT")
    return _ffi.take_json_string(_ffi.get_lib().fire_cuda_training_plan_json(code))


class CudaTrainingPlan:
    """Context-managed wrapper over CUDA:0 static training arena capture, step replay, and release."""

    __slots__ = ("_frozen", "_last_stats")

    def __init__(self) -> None:
        self._frozen, self._last_stats = False, {}

    @property
    def is_frozen(self) -> bool: return self._frozen

    @contextmanager
    def capture(self) -> Iterator[None]:
        self._frozen = False
        cuda_training_plan(1)
        try:
            yield
            _ffi.check_status(_ffi.get_lib().fire_synchronize(_ffi.parse_device("cuda:0")))
            self._last_stats = cuda_training_plan(2)
            self._frozen = True
        except BaseException:
            self._frozen = False
            try: cuda_training_plan(0)
            except Exception: pass
            raise

    @contextmanager
    def step(self) -> Iterator[None]:
        if not self._frozen:
            yield
            return
        cuda_training_plan(3)
        try: yield
        finally: self._last_stats = cuda_training_plan(4)

    def stats(self) -> dict[str, int]: return cuda_training_plan(5) if self._frozen else dict(self._last_stats)
    def release(self) -> None:
        self._frozen = False
        self._last_stats = cuda_training_plan(0)


__all__ = [
    "Stream", "RocmStream", "Event", "RocmEvent", "CUDAGraph", "HIPGraph",
    "stream", "cuda_stream", "rocm_stream", "current_stream", "default_stream", "set_stream", "cuda_set_stream",
    "rocm_current_stream", "rocm_default_stream", "rocm_set_stream",
    "graph", "cuda_graph", "rocm_graph", "cusolver_available", "rocsolver_available",
    "cuda_training_plan", "CudaTrainingPlan",
]
