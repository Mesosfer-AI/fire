"""Wave 9 Advanced Research / LLM / Vision C-ABI ctypes signature bindings for `fire_ffi`."""

from __future__ import annotations

from ctypes import (
    CDLL, POINTER, c_char_p, c_double, c_float, c_int32, c_int64,
    c_size_t, c_ssize_t, c_uint64, c_void_p,
)
from typing import Any, Sequence

from . import _ffi

# ============================================================================
# Shared C-ABI Enum Code Tables (1-to-1 with Wave 9 Rust decoders)
# ============================================================================

GRID_SAMPLE_MODE_CODES: dict[str, int] = {
    "bilinear": 0,
    "nearest": 1,
    "bicubic": 2,
}

GRID_SAMPLE_PADDING_CODES: dict[str, int] = {
    "zeros": 0,
    "border": 1,
    "reflection": 2,
}


def parse_grid_sample_mode(mode: str) -> int:
    key = mode.strip().lower()
    if key not in GRID_SAMPLE_MODE_CODES:
        raise _ffi.FireError(f"Unsupported grid_sample mode '{mode}'", code="INVALID_ARGUMENT")
    return GRID_SAMPLE_MODE_CODES[key]


def parse_grid_sample_padding(padding_mode: str) -> int:
    key = padding_mode.strip().lower()
    if key not in GRID_SAMPLE_PADDING_CODES:
        raise _ffi.FireError(
            f"Unsupported grid_sample padding_mode '{padding_mode}'", code="INVALID_ARGUMENT"
        )
    return GRID_SAMPLE_PADDING_CODES[key]


def configure_adv_signatures(lib: CDLL) -> None:
    """Configures fail-fast ctypes argtypes/restype for all 71 Wave 9 C-ABI symbols."""
    U, I, I64, Z, S = c_uint64, c_int32, c_int64, c_size_t, c_ssize_t
    F, D, P, CP = c_float, c_double, c_void_p, c_char_p
    PU, PZ, PI, PD, PCP = POINTER(U), POINTER(Z), POINTER(I), POINTER(D), POINTER(CP)

    def reg(names: Sequence[str], argtypes: list[Any], restype: Any) -> None:
        for name in names:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype

    # Grouped identical signatures
    reg(["fire_int4_linear_free", "fire_nf4_linear_free"], [U], None)
    reg(["fire_int4_linear_weight_bytes", "fire_nf4_linear_weight_bytes"], [U], I64)
    reg(
        [
            "fire_int4_linear_dequantize",
            "fire_int4_linear_to_device",
            "fire_nf4_linear_dequantize",
            "fire_nf4_linear_to_device",
        ],
        [U, I],
        U,
    )
    reg(
        [
            "fire_func_jacrev_tanh_linear",
            "fire_func_jacfwd_tanh_linear",
            "fire_int4_linear_forward",
            "fire_nf4_linear_forward",
            "fire_dist_copy_to_tp_region",
            "fire_dist_reduce_from_tp_region",
        ],
        [U, U],
        U,
    )
    reg(
        [
            "fire_dist_gather_from_tp_region",
            "fire_dist_scatter_to_tp_region",
            "fire_dist_reduce_scatter_tp_region",
            "fire_dist_all_gather_tp_region",
        ],
        [U, U, Z],
        U,
    )
    reg(["fire_func_ensemble_linear", "fire_dynamic_quantized_linear_forward"], [U, U, U], U)
    reg(["fire_batch_norm3d", "fire_instance_norm3d"], [U, U, U, U, U, I, D, D], U)
    reg(["fire_adaptive_avg_pool1d", "fire_channel_shuffle"], [U, Z], U)

    # Individual Wave 9 specifications
    specs: list[tuple[str, list[Any], Any]] = [
        # Group 15: fire-func composable transforms
        ("fire_func_jvp_linear", [U, U, U, U, U, U, PU, PU], I),
        ("fire_func_vjp_linear", [U, U, U, U, PU, PU, PU, PU], I),
        ("fire_func_grad_linear_mse", [U, U, U, U, PU, PU, PU], I),
        ("fire_func_vmap_per_sample_grad_linear_mse", [U, U, U, U, PU, PU], I),
        ("fire_func_hessian_sin_sq", [U], U),
        # Group 16: INT4 / NF4 quantization, FakeQuantize, Observers, Dynamic & DoRA
        ("fire_int4_dequant", [U, U, U, Z, Z, Z, I], U),
        ("fire_int4_linear", [U, U, U, U, U, Z, Z, Z], U),
        ("fire_nf4_dequant", [U, U, U, Z, Z, Z, Z, I], U),
        ("fire_nf4_linear", [U, U, U, U, U, Z, Z, Z, Z], U),
        ("fire_fake_quantize_per_tensor", [U, D, I, I, I], U),
        ("fire_fake_quantize_per_channel", [U, U, U, S, I, I], U),
        ("fire_int4_linear_create", [U, U, Z, I], U),
        ("fire_nf4_linear_create", [U, U, Z, I, Z], U),
        ("fire_minmax_observer_qparams", [U, I, I, I, D, PD, PI], I),
        ("fire_per_channel_observer_qparams", [U, Z, I, I, I, D, PU, PU], I),
        ("fire_histogram_observer_qparams", [U, Z, I, I, I, D, PD, PI], I),
        ("fire_dora_linear_forward", [U, U, U, U, U, U, F], U),
        # Group 17: Distributed 2D DeviceMesh, SyncBatchNorm & Sharded Checkpoints
        ("fire_dist_mesh_init_inproc_2d", [Z, Z, PU, PU], I),
        ("fire_dist_sync_batch_norm_forward", [U, U, U, U, U, U, I, F, F], U),
        ("fire_dist_save_sharded_checkpoint", [U, CP, PCP, PU, Z], I),
        ("fire_dist_load_sharded_checkpoint", [U, CP, I], P),
        ("fire_dist_consolidate_sharded_checkpoint", [CP, CP, I], P),
        # Group 18: Grid sample, Metric/NLL losses, 1D/3D pool/unpool, Norms, Bilinear, RNN & Prune
        ("fire_affine_grid", [U, PZ, Z, I], U),
        ("fire_grid_sample", [U, U, I, I, I], U),
        ("fire_cosine_similarity", [U, U, S, D], U),
        ("fire_pairwise_distance", [U, U, D, D, I], U),
        ("fire_triplet_margin_loss", [U, U, U, D, D, D, I, I], U),
        ("fire_margin_ranking_loss", [U, U, U, D, I], U),
        ("fire_hinge_embedding_loss", [U, U, D, I], U),
        ("fire_poisson_nll_loss", [U, U, I, I, D, I], U),
        ("fire_gaussian_nll_loss", [U, U, U, I, D, I], U),
        ("fire_max_pool1d", [U, Z, Z, Z, Z, I, PU], U),
        ("fire_avg_pool1d", [U, Z, Z, Z, I, I], U),
        ("fire_adaptive_max_pool1d", [U, Z, PU], U),
        ("fire_max_pool3d", [U, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, I, PU], U),
        ("fire_avg_pool3d", [U, Z, Z, Z, Z, Z, Z, Z, Z, Z, I, I], U),
        ("fire_adaptive_avg_pool3d", [U, Z, Z, Z], U),
        ("fire_adaptive_max_pool3d", [U, Z, Z, Z, PU], U),
        ("fire_max_unpool2d", [U, U, Z, Z, Z, Z, Z, Z, I, Z, Z], U),
        ("fire_local_response_norm", [U, Z, D, D, D], U),
        ("fire_bilinear", [U, U, U, U], U),
        ("fire_pad_sequence", [PU, Z, I, D], U),
        ("fire_pack_padded_sequence", [U, PZ, Z, I, I], P),
        ("fire_pad_packed_sequence", [U, PZ, Z, PZ, PZ, Z, I, I, D, I, Z], P),
        ("fire_prune_l1_unstructured", [U, D, PU], U),
        ("fire_prune_ln_structured", [U, D, D, S, PU], U),
        ("fire_prune_random_unstructured", [U, D, U, PU], U),
    ]
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
