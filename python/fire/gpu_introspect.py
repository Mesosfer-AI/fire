"""Wave 14 symmetric CUDA & ROCm introspection, telemetry, per-GPU RNG, NVTX/ROCTX, and NCCL/RCCL probes."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from ctypes import byref, c_uint8, c_uint64
from dataclasses import dataclass
import json
import operator
import sys
from types import ModuleType
from typing import Any, Iterator, Sequence

from . import _ffi, device_backends
from .types_surface import device as _FireDevice, normalize_device as _normalize_device

_U64_MASK: int = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class DeviceProperties:
    """Hardware properties for a CUDA or ROCm GPU device (`torch.cuda.get_device_properties`)."""

    ordinal: int
    name: str
    major: int
    minor: int
    total_memory: int
    multi_processor_count: int
    max_threads_per_block: int
    warp_size: int


def _resolve_ordinal(backend: str, dev: Any) -> int:
    if dev is None:
        return device_backends._get_current(backend)
    if isinstance(dev, bool):
        raise _ffi.FireError(f"{backend}: device ordinal must be an int, not bool", code="INVALID_ARGUMENT")
    if isinstance(dev, int) or hasattr(dev, "__index__"):
        ordinal = int(operator.index(dev))
    elif isinstance(dev, (str, _FireDevice)) or isinstance(getattr(dev, "type", None), str):
        norm = _normalize_device(dev)
        if norm.type != backend:
            raise _ffi.FireError(f"Expected a '{backend}' device, got '{norm}'", code="INVALID_ARGUMENT")
        ordinal = device_backends._get_current(backend) if norm.index is None else int(norm.index)
    else:
        raise _ffi.FireError(f"{backend}: unsupported device specification {dev!r}", code="INVALID_ARGUMENT")
    return _ffi.check_size_t(ordinal, "device")


def _parse_seed(seed: Any, label: str) -> int:
    if isinstance(seed, bool):
        raise _ffi.FireError(f"{label}: seed must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        return int(operator.index(seed)) & _U64_MASK
    except TypeError as exc:
        raise _ffi.FireError(f"{label}: seed must be an int, got {seed!r}", code="INVALID_ARGUMENT") from exc


def _to_rng_bytes(state: Any, label: str) -> bytes:
    if isinstance(state, bytes):
        return state
    if isinstance(state, (bytearray, memoryview)):
        return bytes(state)
    if not isinstance(state, int) and hasattr(state, "to_bytes") and callable(state.to_bytes):
        return bytes(state.to_bytes())
    if isinstance(state, Sequence) and not isinstance(state, str):
        try:
            return bytes(state)
        except (TypeError, ValueError) as exc:
            raise _ffi.FireError(f"{label}: invalid RNG state byte sequence: {exc}", code="INVALID_ARGUMENT") from exc
    raise _ffi.FireError(f"{label}: expected bytes-like RNG state, got {type(state).__name__}", code="INVALID_ARGUMENT")


def _encode_c_msg(msg: Any, label: str) -> bytes:
    if not isinstance(msg, str):
        raise _ffi.FireError(f"{label}: msg must be a str, got {type(msg).__name__}", code="INVALID_ARGUMENT")
    if "\x00" in msg:
        raise _ffi.FireError(f"{label}: msg must not contain NUL bytes", code="INVALID_ARGUMENT")
    return msg.encode("utf-8")


def _build_tx_module(backend: str, tx_name: str, comm_info_fn: str) -> ModuleType:
    full_name = f"fire.{backend}.{tx_name}"
    push_sym = f"fire_w14_{backend}_{tx_name}_range_push"
    pop_sym = f"fire_w14_{backend}_{tx_name}_range_pop"
    mark_sym = f"fire_w14_{backend}_{tx_name}_mark"
    avail_key = f"{tx_name}_available"

    def range_push(msg: str) -> int:
        raw = _encode_c_msg(msg, f"{tx_name}.range_push")
        return _ffi.check_nonneg(getattr(_ffi.get_lib(), push_sym)(raw))

    def range_pop() -> int:
        rc = int(getattr(_ffi.get_lib(), pop_sym)())
        if rc < 0:
            _, err_msg = _ffi.last_error()
            if err_msg:
                _ffi.raise_last_error()
        return rc

    def mark(msg: str) -> None:
        raw = _encode_c_msg(msg, f"{tx_name}.mark")
        _ffi.check_status(getattr(_ffi.get_lib(), mark_sym)(raw))

    @contextmanager
    def tx_range(msg: str) -> Iterator[None]:
        range_push(msg)
        try:
            yield
        finally:
            range_pop()

    def is_available() -> bool:
        info = _ffi.take_json_string(getattr(_ffi.get_lib(), comm_info_fn)())
        return bool(info.get(avail_key, False))

    tx_range.__name__ = "range"
    tx_range.__qualname__ = f"{full_name}.range"
    mod = ModuleType(full_name)
    mod.range_push = range_push  # type: ignore[attr-defined]
    mod.range_pop = range_pop  # type: ignore[attr-defined]
    mod.mark = mark  # type: ignore[attr-defined]
    mod.range = tx_range  # type: ignore[attr-defined]
    mod.is_available = is_available  # type: ignore[attr-defined]
    mod.__all__ = ["range_push", "range_pop", "mark", "range", "is_available"]  # type: ignore[attr-defined]
    sys.modules[full_name] = mod
    return mod


def _build_comm_module(backend: str, comm_name: str, comm_info_fn: str) -> ModuleType:
    full_name = f"fire.{backend}.{comm_name}"

    def _query() -> dict[str, Any]:
        return dict(_ffi.take_json_string(getattr(_ffi.get_lib(), comm_info_fn)()))

    def is_available() -> bool:
        return bool(_query().get("available", False))

    def version() -> int | None:
        ver = _query().get("version")
        return None if ver is None else int(ver)

    def capabilities() -> dict[str, Any]:
        return _query()

    mod = ModuleType(full_name)
    mod.is_available = is_available  # type: ignore[attr-defined]
    mod.version = version  # type: ignore[attr-defined]
    mod.capabilities = capabilities  # type: ignore[attr-defined]
    mod.__all__ = ["is_available", "version", "capabilities"]  # type: ignore[attr-defined]
    sys.modules[full_name] = mod
    return mod


def _attach_backend_surface(mod: ModuleType, backend: str, tx_name: str, comm_name: str) -> None:
    pfx = f"fire_w14_{backend}"
    comm_info_fn = f"{pfx}_{comm_name}_info_json"

    def get_device_properties(device: Any = None) -> DeviceProperties:
        ordinal = _resolve_ordinal(backend, device)
        d = _ffi.take_json_string(getattr(_ffi.get_lib(), f"{pfx}_device_properties_json")(ordinal))
        return DeviceProperties(
            ordinal=int(d["ordinal"]),
            name=str(d["name"]),
            major=int(d["major"]),
            minor=int(d["minor"]),
            total_memory=int(d["total_memory"]),
            multi_processor_count=int(d["multi_processor_count"]),
            max_threads_per_block=int(d["max_threads_per_block"]),
            warp_size=int(d["warp_size"]),
        )

    def get_device_capability(device: Any = None) -> tuple[int, int]:
        props = get_device_properties(device)
        return (props.major, props.minor)

    def mem_get_info(device: Any = None) -> tuple[int, int]:
        ordinal = _resolve_ordinal(backend, device)
        free_b, total_b = c_uint64(0), c_uint64(0)
        _ffi.check_status(getattr(_ffi.get_lib(), f"{pfx}_mem_get_info")(ordinal, byref(free_b), byref(total_b)))
        return (int(free_b.value), int(total_b.value))

    def memory_stats(device: Any = None) -> dict[str, int]:
        ordinal = _resolve_ordinal(backend, device)
        raw = _ffi.take_json_string(getattr(_ffi.get_lib(), f"{pfx}_memory_stats_json")(ordinal))
        alloc_cur = int(raw["allocated_bytes_current"])
        alloc_peak = int(raw["allocated_bytes_peak"])
        res_cur = int(raw["reserved_bytes_current"])
        res_peak = int(raw["reserved_bytes_peak"])
        n_allocs = int(raw["num_allocs"])
        n_frees = int(raw["num_frees"])
        return {
            "allocated_bytes_current": alloc_cur,
            "allocated_bytes_peak": alloc_peak,
            "reserved_bytes_current": res_cur,
            "reserved_bytes_peak": res_peak,
            "num_allocs": n_allocs,
            "num_frees": n_frees,
            "allocated_bytes.all.current": alloc_cur,
            "allocated_bytes.all.peak": alloc_peak,
            "reserved_bytes.all.current": res_cur,
            "reserved_bytes.all.peak": res_peak,
            "allocation.all.allocated": n_allocs,
            "allocation.all.freed": n_frees,
            "allocation.all.current": max(0, n_allocs - n_frees),
        }

    def memory_allocated(device: Any = None) -> int:
        return memory_stats(device)["allocated_bytes_current"]

    def max_memory_allocated(device: Any = None) -> int:
        return memory_stats(device)["allocated_bytes_peak"]

    def memory_reserved(device: Any = None) -> int:
        return memory_stats(device)["reserved_bytes_current"]

    def max_memory_reserved(device: Any = None) -> int:
        return memory_stats(device)["reserved_bytes_peak"]

    def reset_peak_memory_stats(device: Any = None) -> None:
        ordinal = _resolve_ordinal(backend, device)
        _ffi.check_status(getattr(_ffi.get_lib(), f"{pfx}_reset_peak_memory_stats")(ordinal))

    def memory_summary(device: Any = None, abbreviated: bool = False) -> str:
        _ = abbreviated
        ordinal = _resolve_ordinal(backend, device)
        return _ffi.take_owned_string(getattr(_ffi.get_lib(), f"{pfx}_memory_summary")(ordinal))

    def manual_seed(seed: int, device: Any = None) -> None:
        ordinal = _resolve_ordinal(backend, device)
        _ffi.check_status(getattr(_ffi.get_lib(), f"{pfx}_manual_seed")(ordinal, _parse_seed(seed, f"{backend}.manual_seed")))

    def manual_seed_all(seed: int) -> None:
        _ffi.check_status(getattr(_ffi.get_lib(), f"{pfx}_manual_seed_all")(_parse_seed(seed, f"{backend}.manual_seed_all")))

    def initial_seed(device: Any = None) -> int:
        ordinal = _resolve_ordinal(backend, device)
        val = int(getattr(_ffi.get_lib(), f"{pfx}_initial_seed")(ordinal))
        if val == 0:
            _, err_msg = _ffi.last_error()
            if err_msg:
                _ffi.raise_last_error()
        return val

    def get_rng_state(device: Any = None) -> bytes:
        ordinal = _resolve_ordinal(backend, device)
        d = _ffi.take_json_string(getattr(_ffi.get_lib(), f"{pfx}_get_rng_state_json")(ordinal))
        return base64.b64decode(d["bytes_b64"]) if "bytes_b64" in d else bytes(d["bytes"])

    def set_rng_state(new_state: Any, device: Any = None) -> None:
        ordinal = _resolve_ordinal(backend, device)
        raw = _to_rng_bytes(new_state, f"{backend}.set_rng_state")
        buf = (c_uint8 * len(raw)).from_buffer_copy(raw) if raw else None
        _ffi.check_status(getattr(_ffi.get_lib(), f"{pfx}_set_rng_state")(ordinal, buf, len(raw)))

    def get_rng_state_all() -> list[bytes]:
        d = _ffi.take_json_string(getattr(_ffi.get_lib(), f"{pfx}_get_rng_state_all_json")())
        if "states_b64" in d:
            return [base64.b64decode(item) for item in d["states_b64"]]
        return [bytes(item) for item in d["states"]]

    def set_rng_state_all(new_states: Sequence[Any]) -> None:
        if isinstance(new_states, (str, bytes, bytearray)) or not isinstance(new_states, Sequence):
            raise _ffi.FireError(f"{backend}.set_rng_state_all: expected a sequence of RNG states", code="INVALID_ARGUMENT")
        b64_list = [base64.b64encode(_to_rng_bytes(s, f"{backend}.set_rng_state_all")).decode("ascii") for s in new_states]
        payload = json.dumps({"states_b64": b64_list}).encode("utf-8")
        _ffi.check_status(getattr(_ffi.get_lib(), f"{pfx}_set_rng_state_all_json")(payload))

    tx_mod = _build_tx_module(backend, tx_name, comm_info_fn)
    comm_mod = _build_comm_module(backend, comm_name, comm_info_fn)

    if not hasattr(mod, "__path__"):
        mod.__path__ = []  # type: ignore[attr-defined]
    updates: dict[str, Any] = {
        "DeviceProperties": DeviceProperties,
        "get_device_properties": get_device_properties,
        "get_device_capability": get_device_capability,
        "mem_get_info": mem_get_info,
        "memory_stats": memory_stats,
        "memory_allocated": memory_allocated,
        "max_memory_allocated": max_memory_allocated,
        "memory_reserved": memory_reserved,
        "max_memory_reserved": max_memory_reserved,
        "reset_peak_memory_stats": reset_peak_memory_stats,
        "memory_summary": memory_summary,
        "manual_seed": manual_seed,
        "manual_seed_all": manual_seed_all,
        "initial_seed": initial_seed,
        "get_rng_state": get_rng_state,
        "set_rng_state": set_rng_state,
        "get_rng_state_all": get_rng_state_all,
        "set_rng_state_all": set_rng_state_all,
        tx_name: tx_mod,
        comm_name: comm_mod,
    }
    all_list: list[str] = list(getattr(mod, "__all__", []))
    for k, v in updates.items():
        setattr(mod, k, v)
        if k not in all_list:
            all_list.append(k)
    mod.__all__ = all_list  # type: ignore[attr-defined]


def attach_gpu_introspect_wave14(fire_mod: Any) -> None:
    """Attaches Wave 14 CUDA/ROCm introspection, telemetry, RNG, NVTX/ROCTX, and NCCL/RCCL surfaces."""
    cuda_mod = getattr(fire_mod, "cuda", device_backends.cuda)
    rocm_mod = getattr(fire_mod, "rocm", device_backends.rocm)
    _attach_backend_surface(cuda_mod, "cuda", "nvtx", "nccl")
    _attach_backend_surface(rocm_mod, "rocm", "roctx", "rccl")


__all__ = ["DeviceProperties", "attach_gpu_introspect_wave14"]
