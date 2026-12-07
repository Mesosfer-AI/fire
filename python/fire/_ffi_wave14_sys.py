"""Wave 14 Stores, Collectives, PP/FSDP2, Compiler IR & CUDA/ROCm C-ABI ctypes signatures (91 `fire_w14_*` symbols)."""

from __future__ import annotations

from ctypes import (
    CDLL, POINTER, c_char_p, c_double, c_float, c_int32, c_int64,
    c_size_t, c_ssize_t, c_uint8, c_uint16, c_uint32, c_uint64, c_void_p,
)
from typing import Any

_U, _U32, _U16, _U8 = c_uint64, c_uint32, c_uint16, c_uint8
_I, _I64, _Z, _S, _F, _D, _P, _CP = c_int32, c_int64, c_size_t, c_ssize_t, c_float, c_double, c_void_p, c_char_p
_PU, _PU16, _PI, _PZ, _PS = POINTER(_U), POINTER(_U16), POINTER(_I), POINTER(_Z), POINTER(_S)

_SPECS: tuple[tuple[str, list[Any], Any], ...] = (
    # 1. Distributed Coordination Stores (`DistStore`) (14)
    ("fire_w14_store_in_memory_new", [], _U),
    ("fire_w14_store_in_memory_with_timeout_new", [_U], _U),
    ("fire_w14_store_file_new", [_CP, _I], _U),
    ("fire_w14_store_tcp_new", [_CP, _U16, _I, _U, _PU16], _U),
    ("fire_w14_store_prefix_new", [_CP, _U], _U),
    ("fire_w14_store_set", [_U, _CP, _P, _Z], _I),
    ("fire_w14_store_get", [_U, _CP], _U),
    ("fire_w14_store_try_get", [_U, _CP, _PI], _U),
    ("fire_w14_store_add", [_U, _CP, _I64], _I64),
    ("fire_w14_store_check", [_U, _CP], _I),
    ("fire_w14_store_wait", [_U, _CP, _U], _I),
    ("fire_w14_store_delete_key", [_U, _CP], _I),
    ("fire_w14_store_num_keys", [_U], _I64),
    ("fire_w14_store_free", [_U], _I),
    # 2. Extended Collectives on `ProcessGroup` (13)
    ("fire_w14_dist_reduce", [_U, _U, _Z, _I], _U),
    ("fire_w14_dist_all_reduce_coalesced", [_U, _PU, _Z, _I, _PU], _I),
    ("fire_w14_dist_all_gather_coalesced", [_U, _PU, _Z, _PU], _I),
    ("fire_w14_dist_reduce_scatter_list", [_U, _PU, _Z, _I], _U),
    ("fire_w14_dist_monitored_barrier", [_U, _U], _I),
    ("fire_w14_dist_split_group", [_U, _I, _I64, _I64, _PI], _U),
    ("fire_w14_dist_new_subgroups", [_U, _Z], _U),
    ("fire_w14_dist_broadcast_bytes_json", [_U, _P, _Z, _Z], _P),
    ("fire_w14_dist_all_gather_bytes_json", [_U, _P, _Z], _P),
    ("fire_w14_dist_gather_bytes_json", [_U, _P, _Z, _Z], _P),
    ("fire_w14_dist_scatter_bytes_json", [_U, _CP, _Z], _P),
    ("fire_w14_dist_send_bytes", [_U, _P, _Z, _Z, _U32], _I),
    ("fire_w14_dist_recv_bytes_json", [_U, _Z, _U32], _P),
    # 3. Zero-Bubble Pipeline Schedule Plan, FSDP2 & DTensor (8)
    ("fire_w14_pp_schedule_plan_json", [_I, _Z, _Z, _Z], _P),
    ("fire_w14_fsdp2_new", [_U, _PU, _Z, _I, _I, _I], _U),
    ("fire_w14_fsdp2_unshard_all", [_U, _PU, _Z], _I64),
    ("fire_w14_fsdp2_reshard_all", [_U], _I),
    ("fire_w14_fsdp2_reduce_scatter_grads", [_U, _PU, _Z, _PU], _I),
    ("fire_w14_fsdp2_local_shards", [_U, _PU, _Z], _I64),
    ("fire_w14_fsdp2_free", [_U], _I),
    ("fire_w14_distribute_tensor", [_U, _U, _I, _Z], _U),
    # 4. Wave 14 `GraphBuilder` SSA IR Ops (24)
    ("fire_w14_graph_grouped_mm", [_U, _Z, _Z, _I64, _I64], _I64),
    ("fire_w14_graph_scaled_grouped_mm", [_U, _Z, _Z, _Z, _Z, _I64, _I64], _I64),
    ("fire_w14_graph_rope", [_U, _Z, _Z, _Z], _I64),
    ("fire_w14_graph_linear_cross_entropy", [_U, _Z, _Z, _I64, _Z, _I, _I64, _D], _I64),
    ("fire_w14_graph_flex_attention", [_U, _Z, _Z, _Z, _U8, _D, _Z, _I], _I64),
    ("fire_w14_graph_conv_transpose1d", [_U, _Z, _Z, _I64, _Z, _Z, _Z, _Z, _Z], _I64),
    ("fire_w14_graph_conv_transpose2d", [_U, _Z, _Z, _I64, _PZ, _PZ, _PZ, _PZ, _Z], _I64),
    ("fire_w14_graph_conv_transpose3d", [_U, _Z, _Z, _I64, _PZ, _PZ, _PZ, _PZ, _Z], _I64),
    ("fire_w14_graph_instance_norm", [_U, _Z, _I64, _I64, _F], _I64),
    ("fire_w14_graph_adaptive_max_pool2d", [_U, _Z, _Z, _Z], _I64),
    ("fire_w14_graph_affine_grid", [_U, _Z, _PZ, _Z, _I], _I64),
    ("fire_w14_graph_cdist", [_U, _Z, _Z, _D], _I64),
    ("fire_w14_graph_kron", [_U, _Z, _Z], _I64),
    ("fire_w14_graph_unfold", [_U, _Z, _Z, _Z, _Z], _I64),
    ("fire_w14_graph_cumsum", [_U, _Z, _Z], _I64),
    ("fire_w14_graph_topk", [_U, _Z, _Z, _Z, _I], _I64),
    ("fire_w14_graph_scatter_add", [_U, _Z, _Z, _Z, _Z], _I64),
    ("fire_w14_graph_triu", [_U, _Z, _S], _I64),
    ("fire_w14_graph_tril", [_U, _Z, _S], _I64),
    ("fire_w14_graph_masked_fill", [_U, _Z, _Z, _D], _I64),
    ("fire_w14_graph_roll", [_U, _Z, _PS, _Z, _PZ, _Z], _I64),
    ("fire_w14_graph_flip", [_U, _Z, _PZ, _Z], _I64),
    ("fire_w14_graph_repeat_interleave", [_U, _Z, _Z, _Z], _I64),
    ("fire_w14_graph_addcdiv", [_U, _Z, _Z, _Z, _D], _I64),
    # 5a. CUDA Introspection, Memory Telemetry, Per-GPU RNG, NVTX & NCCL Probes (16)
    ("fire_w14_cuda_device_properties_json", [_Z], _P),
    ("fire_w14_cuda_mem_get_info", [_Z, _PU, _PU], _I),
    ("fire_w14_cuda_memory_stats_json", [_Z], _P),
    ("fire_w14_cuda_memory_summary", [_Z], _P),
    ("fire_w14_cuda_reset_peak_memory_stats", [_Z], _I),
    ("fire_w14_cuda_manual_seed", [_Z, _U], _I),
    ("fire_w14_cuda_manual_seed_all", [_U], _I),
    ("fire_w14_cuda_initial_seed", [_Z], _U),
    ("fire_w14_cuda_get_rng_state_json", [_Z], _P),
    ("fire_w14_cuda_set_rng_state", [_Z, _P, _Z], _I),
    ("fire_w14_cuda_get_rng_state_all_json", [], _P),
    ("fire_w14_cuda_set_rng_state_all_json", [_CP], _I),
    ("fire_w14_cuda_nvtx_range_push", [_CP], _I),
    ("fire_w14_cuda_nvtx_range_pop", [], _I),
    ("fire_w14_cuda_nvtx_mark", [_CP], _I),
    ("fire_w14_cuda_nccl_info_json", [], _P),
    # 5b. ROCm Introspection, Memory Telemetry, Per-GPU RNG, ROCTX & RCCL Probes (16)
    ("fire_w14_rocm_device_properties_json", [_Z], _P),
    ("fire_w14_rocm_mem_get_info", [_Z, _PU, _PU], _I),
    ("fire_w14_rocm_memory_stats_json", [_Z], _P),
    ("fire_w14_rocm_memory_summary", [_Z], _P),
    ("fire_w14_rocm_reset_peak_memory_stats", [_Z], _I),
    ("fire_w14_rocm_manual_seed", [_Z, _U], _I),
    ("fire_w14_rocm_manual_seed_all", [_U], _I),
    ("fire_w14_rocm_initial_seed", [_Z], _U),
    ("fire_w14_rocm_get_rng_state_json", [_Z], _P),
    ("fire_w14_rocm_set_rng_state", [_Z, _P, _Z], _I),
    ("fire_w14_rocm_get_rng_state_all_json", [], _P),
    ("fire_w14_rocm_set_rng_state_all_json", [_CP], _I),
    ("fire_w14_rocm_roctx_range_push", [_CP], _I),
    ("fire_w14_rocm_roctx_range_pop", [], _I),
    ("fire_w14_rocm_roctx_mark", [_CP], _I),
    ("fire_w14_rocm_rccl_info_json", [], _P),
)

WAVE14_SYS_SYMBOLS: tuple[str, ...] = tuple(name for name, _, _ in _SPECS)


def configure_wave14_sys(lib: CDLL) -> None:
    """Configures fail-fast ctypes argtypes/restype for all 91 Wave 14 systems/compiler/GPU C-ABI symbols."""
    for name, argtypes, restype in _SPECS:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype


__all__ = ["WAVE14_SYS_SYMBOLS", "configure_wave14_sys"]
