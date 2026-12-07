"""Wave 13 Longtail Systems C-ABI ctypes signatures (46 `fire_*` symbols: samplers, MoE dist, async GPU)."""

from __future__ import annotations

import ctypes
from ctypes import (
    CDLL, POINTER, c_double, c_int32, c_int64,
    c_size_t, c_ssize_t, c_uint32, c_uint64,
)
from typing import Any

from . import _ffi

_U, _U32, _I, _I64, _Z, _S, _D = c_uint64, c_uint32, c_int32, c_int64, c_size_t, c_ssize_t, c_double
_PU, _PU32, _PI, _PZ, _PD = POINTER(_U), POINTER(_U32), POINTER(_I), POINTER(_Z), POINTER(_D)

_SPECS: tuple[tuple[str, list[Any], Any], ...] = (
    # Group 33: DistributedSampler (6 symbols)
    ("fire_dist_sampler_new", [_Z, _Z, _Z, _I, _U, _I], _U),
    ("fire_dist_sampler_set_epoch", [_U, _Z], _I),
    ("fire_dist_sampler_num_samples", [_U], _S),
    ("fire_dist_sampler_total_size", [_U], _S),
    ("fire_dist_sampler_sample", [_U, _PZ, _Z], _S),
    ("fire_dist_sampler_free", [_U], _I),
    # Group 33: WeightedRandomSampler (3 symbols)
    ("fire_weighted_sampler_new", [_PD, _Z, _Z, _I, _U], _U),
    ("fire_weighted_sampler_sample", [_U, _I, _U, _PZ, _Z], _S),
    ("fire_weighted_sampler_free", [_U], _I),
    # Group 33: Distributed MoE collectives, subgroups & batched P2P (7 symbols)
    ("fire_dist_new_group", [_U, _PZ, _Z, _PI], _U),
    ("fire_dist_global_ranks", [_U, _PZ, _Z], _S),
    ("fire_dist_all_to_all", [_U, _PU, _Z, _PU, _Z, _I, _PU], _I),
    ("fire_dist_all_to_all_single", [_U, _U, _U, _PZ, _Z, _PZ, _Z, _I, _PU], _I),
    ("fire_dist_gather", [_U, _U, _PU, _Z, _Z, _I, _PU], _I),
    ("fire_dist_scatter", [_U, _U, _PU, _Z, _Z, _I, _PU], _I),
    ("fire_dist_batch_isend_irecv", [_U, _PI, _PU, _PZ, _PU32, _Z, _PU, _Z], _S),
    # Group 34: Async GPU streams (13 symbols)
    ("fire_gpu_stream_new", [_I, _Z, _I], _U),
    ("fire_gpu_stream_free", [_U], _I),
    ("fire_gpu_stream_current", [_I, _Z], _U),
    ("fire_gpu_stream_default", [_I, _Z], _U),
    ("fire_gpu_stream_set_current", [_U], _U),
    ("fire_gpu_stream_id", [_U], _I64),
    ("fire_gpu_stream_ordinal", [_U], _I64),
    ("fire_gpu_stream_priority", [_U, _PI], _I),
    ("fire_gpu_stream_synchronize", [_U], _I),
    ("fire_gpu_stream_query", [_U], _I),
    ("fire_gpu_stream_wait_event", [_U, _U], _I),
    ("fire_gpu_stream_wait_stream", [_U, _U], _I),
    ("fire_gpu_stream_record_event", [_U, _U], _U),
    # Group 34: Async GPU events (7 symbols)
    ("fire_gpu_event_new", [_I, _Z, _I], _U),
    ("fire_gpu_event_free", [_U], _I),
    ("fire_gpu_event_record", [_U, _U], _I),
    ("fire_gpu_event_wait", [_U, _U], _I),
    ("fire_gpu_event_synchronize", [_U], _I),
    ("fire_gpu_event_query", [_U], _I),
    ("fire_gpu_event_elapsed_time", [_U, _U, _PD], _I),
    # Group 34: Async GPU graphs (9 symbols)
    ("fire_gpu_graph_new", [_I, _Z], _U),
    ("fire_gpu_graph_free", [_U], _I),
    ("fire_gpu_graph_capture_begin", [_U, _U], _I),
    ("fire_gpu_graph_capture_end", [_U], _I),
    ("fire_gpu_graph_replay", [_U], _I),
    ("fire_gpu_graph_reset", [_U], _I),
    ("fire_gpu_graph_is_capturing", [_U], _I),
    ("fire_gpu_graph_is_captured", [_U], _I),
    ("fire_gpu_graph_replay_count", [_U], _I64),
    # Group 34: Discrete GPU dense solver availability probe (1 symbol)
    ("fire_gpu_solver_available", [_I], _I),
)

LONGTAIL_SYS_SYMBOLS: tuple[str, ...] = tuple(name for name, _, _ in _SPECS)

_REGISTERED_LIB_ID: int | None = None


def register_longtail_sys_ffi(lib: ctypes.CDLL) -> None:
    """Configures fail-fast ctypes argtypes/restype for all 46 Wave 13 systems/async-GPU C-ABI symbols."""
    global _REGISTERED_LIB_ID
    for name, argtypes, restype in _SPECS:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    _REGISTERED_LIB_ID = id(lib)


def get_lib() -> CDLL:
    """Returns the cached `fire_ffi` library with Wave 13 longtail systems FFI signatures bound."""
    lib = _ffi.get_lib()
    if _REGISTERED_LIB_ID != id(lib):
        register_longtail_sys_ffi(lib)
    return lib


__all__ = [
    "LONGTAIL_SYS_SYMBOLS",
    "register_longtail_sys_ffi",
    "get_lib",
]
