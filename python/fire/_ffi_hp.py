"""Wave 7 High-Priority C-ABI ctypes signature declarations for `fire_ffi`."""

from __future__ import annotations

from ctypes import (
    CDLL, POINTER, c_char_p, c_double, c_float, c_int32, c_int64,
    c_size_t, c_ssize_t, c_uint8, c_uint16, c_uint64, c_void_p,
)
from typing import Any, Sequence

UNARY_HP_OP_CODES: dict[str, int] = {
    "asin": 0, "acos": 1, "atan": 2, "sinh": 3, "cosh": 4,
    "erf": 5, "erfc": 6, "expm1": 7, "log1p": 8, "floor": 9,
    "ceil": 10, "round": 11, "trunc": 12, "sign": 13,
}

FOREACH_BINARY_OP_CODES: dict[str, int] = {"add": 0, "sub": 1, "mul": 2, "div": 3}

FOREACH_UNARY_OP_CODES: dict[str, int] = {
    "neg": 0, "abs": 1, "sqrt": 2, "reciprocal": 3, "clamp_min": 4, "clamp_max": 5,
}

DIST_REDUCE_OP_CODES: dict[str, int] = {"sum": 0, "avg": 1, "min": 2, "max": 3, "product": 4}


def configure_hp_signatures(lib: CDLL) -> None:
    """Configures ctypes argtypes/restype for all Wave 7 High-Priority FFI symbols."""
    U, I, I64, Z, S = c_uint64, c_int32, c_int64, c_size_t, c_ssize_t
    F, D, P, CP = c_float, c_double, c_void_p, c_char_p
    PU, PZ, PS, PF, PD, PI, PI64 = (
        POINTER(U), POINTER(Z), POINTER(S), POINTER(F), POINTER(D), POINTER(I), POINTER(I64),
    )

    def reg(names: Sequence[str], argtypes: list[Any], restype: Any) -> None:
        for name in names:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype

    # Zero-arg queries
    reg(["fire_rocm_is_available"], [], I)
    reg(["fire_rocm_device_count"], [], I64)

    # Single-handle getters / ops / frees
    reg(["fire_tensor_to_dlpack", "fire_tensor_to_dlpack_versioned"], [U], P)
    reg([
        "fire_float8_linear_weight", "fire_float8_linear_bias",
        "fire_tensor_trace", "fire_tensor_nonzero", "fire_dist_barrier_async",
    ], [U], U)
    reg([
        "fire_tensor_is_read_only", "fire_float8_linear_free", "fire_hook_remove_and_free",
        "fire_dist_group_free", "fire_dist_barrier",
        "fire_dist_work_wait", "fire_dist_work_is_completed", "fire_dist_work_free",
    ], [U], I)
    reg([
        "fire_dist_group_rank", "fire_dist_group_world_size", "fire_muon_state_bytes",
    ], [U], I64)

    # Two-handle tensor ops
    reg([
        "fire_float8_linear_from_linear", "fire_float8_linear_forward",
        "fire_tensor_atan2", "fire_tensor_fmod", "fire_tensor_remainder",
    ], [U, U], U)

    # Handle + signed dim/offset -> handle
    reg([
        "fire_tensor_cumsum", "fire_tensor_cumprod", "fire_tensor_diag", "fire_tensor_one_hot",
    ], [U, S], U)

    # Detailed individual specifications
    specs: list[tuple[str, list[Any], Any]] = [
        # DLPack & zero-copy external CPU (NumPy)
        ("fire_tensor_from_dlpack", [P, I], U),
        ("fire_tensor_data_ptr", [U, PZ], I),
        ("fire_tensor_from_external_cpu", [P, Z, PZ, PS, Z, I, P, P], U),
        ("fire_tensor_from_external_cpu_ro", [P, Z, PZ, PS, Z, I, I, P, P], U),
        # Meta / finfo / iinfo / empty_like / FP8
        ("fire_finfo", [I, PI, PD, PD, PD, PD, PD, PD], I),
        ("fire_iinfo", [I, PI, PI64, PI64], I),
        ("fire_tensor_empty_like", [U, I, I], U),
        ("fire_scaled_mm", [U, U, U, U, U, I, I], U),
        ("fire_float8_linear_new", [Z, Z, I, U, I], U),
        # Math / Scans / Transforms / Einsum / Set
        ("fire_tensor_unary_hp", [I, U], U),
        ("fire_tensor_lerp_scalar", [U, U, D], U),
        ("fire_tensor_lerp_tensor", [U, U, U], U),
        ("fire_tensor_lerp_scalar_", [U, U, D], I),
        ("fire_tensor_lerp_tensor_", [U, U, U], I),
        ("fire_tensor_nan_to_num", [U, I, D, I, D, I, D], U),
        ("fire_tensor_roll", [U, PS, Z, PS, Z], U),
        ("fire_tensor_flip", [U, PS, Z], U),
        ("fire_tensor_repeat", [U, PZ, Z], U),
        ("fire_tensor_tile", [U, PZ, Z], U),
        ("fire_tensor_movedim", [U, PS, PS, Z], U),
        ("fire_tensor_diagonal", [U, S, S, S], U),
        ("fire_einsum", [CP, PU, Z], U),
        ("fire_tensor_unique", [U, I, I, I, PU, PU], U),
        ("fire_tensor_bincount", [U, U, Z], U),
        # Scatter & Advanced Indexing
        ("fire_tensor_scatter", [U, S, U, U], U),
        ("fire_tensor_scatter_", [U, S, U, U], I),
        ("fire_tensor_scatter_scalar", [U, S, U, D], U),
        ("fire_tensor_scatter_scalar_", [U, S, U, D], I),
        ("fire_tensor_scatter_add_", [U, S, U, U], I),
        ("fire_tensor_take_along_dim", [U, U, S], U),
        ("fire_tensor_index_add", [U, S, U, U, D], U),
        ("fire_tensor_index_add_", [U, S, U, U, D], I),
        ("fire_tensor_index_copy", [U, S, U, U], U),
        ("fire_tensor_index_copy_", [U, S, U, U], I),
        ("fire_tensor_index_fill", [U, S, U, D], U),
        ("fire_tensor_index_fill_", [U, S, U, D], I),
        ("fire_tensor_adv_index", [U, PU, Z], U),
        ("fire_tensor_adv_index_put", [U, PU, Z, U, I], U),
        ("fire_tensor_adv_index_put_", [U, PU, Z, U, I], I),
        # Autograd / Hooks / Custom Function
        ("fire_autograd_grad_ext", [PU, Z, PU, Z, PU, Z, I, I, I, PU], I),
        ("fire_tensor_backward_ext", [U, U, I, I], I),
        ("fire_tensor_register_hook", [U, P, P, P], U),
        ("fire_autograd_apply_custom", [PU, Z, PU, Z, P, P, P, PU], I),
        # Foreach multi-tensor ops
        ("fire_foreach_scalar", [I, PU, Z, D, I, PU], I),
        ("fire_foreach_list", [I, PU, PU, Z, D, I, PU], I),
        ("fire_foreach_lerp_scalar", [PU, PU, Z, D, I, PU], I),
        ("fire_foreach_lerp_list", [PU, PU, PU, Z, I, PU], I),
        ("fire_foreach_copy_", [PU, PU, Z], I),
        ("fire_foreach_zero_", [PU, Z], I),
        ("fire_foreach_unary", [I, PU, Z, D, I, PU], I),
        ("fire_foreach_norm", [PU, Z, D, PU], I),
        # Distributed training collectives & P2P
        ("fire_dist_init_inproc", [Z, PU], I),
        ("fire_dist_init_tcp_ephemeral", [Z, PU], I),
        ("fire_dist_init_tcp", [Z, Z, CP, Z, c_uint16], U),
        ("fire_dist_all_reduce", [U, U, I], I),
        ("fire_dist_broadcast", [U, U, Z], I),
        ("fire_dist_all_gather", [U, PU, Z, U], I),
        ("fire_dist_all_gather_into_tensor", [U, U, U], I),
        ("fire_dist_reduce_scatter_tensor", [U, U, U, I], I),
        ("fire_dist_all_reduce_async", [U, U, I], U),
        ("fire_dist_broadcast_async", [U, U, Z], U),
        ("fire_dist_all_gather_async", [U, PU, Z, U], U),
        ("fire_dist_all_gather_into_tensor_async", [U, U, U], U),
        ("fire_dist_reduce_scatter_tensor_async", [U, U, U, I], U),
        ("fire_dist_send", [U, U, Z], I),
        ("fire_dist_recv", [U, U, Z], I),
    ]
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    for name, argtypes, restype in (
        ("fire_adamw_f32_cuda_multi_step", [PU, PF, Z], I),
        ("fire_adamw_step_scaled", [U, F], I),
        ("fire_adamw_get_param_state", [U, Z, PU, PU, PU], I),
        ("fire_adamw_set_param_state", [U, Z, U, U, U, F, F, F, F, F], I),
        ("fire_grad_scaler_unscale_grads_ext", [U, PU, POINTER(c_uint8), Z, I, PD], I),
        ("fire_grad_scaler_get_state", [U, PD, PZ], I),
        ("fire_grad_scaler_set_state", [U, D, D, D, Z, Z], I),
        ("fire_muon_f32_cuda_step", [U, U, U, U, PU, Z, Z, Z, Z, F, F, F, F, PF, Z, Z, I, F], I),
    ):
        if hasattr(lib, name):
            reg([name], argtypes, restype)
