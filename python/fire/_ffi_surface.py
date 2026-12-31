"""Wave 12 Surface / GPU / Compile C-ABI ctypes signatures (all 104 `fire_*` symbols)."""

from __future__ import annotations

from ctypes import (
    CDLL, POINTER, c_char, c_char_p, c_double, c_int, c_int64,
    c_size_t, c_uint8, c_uint32, c_uint64,
)
from typing import Any, Sequence

# ============================================================================
# Shared C-ABI Enum Code Tables (1-to-1 with Wave 12 Rust FFI decoders)
# ============================================================================

UNARY_INPLACE_OP_CODES: dict[str, int] = {
    "abs_": 0, "neg_": 1, "exp_": 2, "log_": 3, "sqrt_": 4, "rsqrt_": 5,
    "sin_": 6, "cos_": 7, "tanh_": 8, "sigmoid_": 9, "relu_": 10, "silu_": 11,
    "gelu_": 12, "floor_": 13, "ceil_": 14, "round_": 15, "trunc_": 16,
    "reciprocal_": 17, "square_": 18, "erf_": 19, "erfc_": 20, "expm1_": 21,
    "log1p_": 22, "asin_": 23, "acos_": 24, "atan_": 25, "sinh_": 26, "cosh_": 27,
    "acosh_": 28, "asinh_": 29, "atanh_": 30, "sign_": 31,
}

STOCHASTIC_INPLACE_KINDS: dict[str, int] = {
    "bernoulli_": 0, "exponential_": 1, "cauchy_": 2,
    "log_normal_": 3, "geometric_": 4, "random_": 5,
}

DEVICE_KIND_CODES: dict[str, int] = {"cpu": 0, "igpu": 1, "cuda": 2, "rocm": 3}

WAVE12_DIST_OP_CODES: dict[str, int] = {
    "log_prob": 0, "mean": 1, "variance": 2, "entropy": 3,
    "rsample": 4, "cdf": 5, "icdf": 6,
}

GRAPH_INTERPOLATE_MODE_CODES: dict[str, int] = {"nearest": 0, "bilinear": 1, "bicubic": 2}
GRAPH_GRID_SAMPLE_MODE_CODES: dict[str, int] = {"bilinear": 0, "nearest": 1, "bicubic": 2}
GRAPH_GRID_SAMPLE_PADDING_CODES: dict[str, int] = {"zeros": 0, "border": 1, "reflection": 2}


def _bind(lib: CDLL, name: str, argtypes: list[Any], restype: Any) -> None:
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = restype


# ============================================================================
# Fail-Fast ctypes Signature Registration (Exact 104 Wave 12 C-ABI Symbols)
# ============================================================================

def _configure_surface_ffi(lib: CDLL) -> None:
    """Configures fail-fast ctypes argtypes/restype for all 104 Wave 12 C-ABI symbols."""
    U, U32, U8 = c_uint64, c_uint32, c_uint8
    I, I64, Z, D = c_int, c_int64, c_size_t, c_double
    CP, PC = c_char_p, POINTER(c_char)
    PU, PI64, PZ, PD = POINTER(U), POINTER(I64), POINTER(Z), POINTER(D)

    def reg(names: Sequence[str], argtypes: list[Any], restype: Any) -> None:
        for name in names:
            _bind(lib, name, argtypes, restype)

    # Grouped identical signatures (surface_tensor_api.rs + surface_subsystems_api.rs + compile_wave12_api.rs)
    reg(["fire_autograd_is_anomaly_enabled", "fire_autograd_is_anomaly_check_nan_enabled"], [], I)
    reg(["fire_cuda_kernel_catalog_count", "fire_rocm_kernel_catalog_count", "fire_igpu_device_count"], [], Z)
    reg([
        "fire_tensor_acosh", "fire_tensor_asinh", "fire_tensor_atanh",
        "fire_tensor_prod_all", "fire_tensor_argwhere", "fire_tensor_fliplr", "fire_tensor_flipud",
    ], [U], U)
    reg([
        "fire_tensor_has_grad_fn", "fire_tensor_is_leaf",
        "fire_nn_init_zeros_inplace", "fire_nn_init_ones_inplace", "fire_nn_init_eye_inplace",
    ], [U], I)
    reg(["fire_tensor_logsumexp", "fire_tensor_amax", "fire_tensor_amin"], [U, PI64, Z, I], U)
    reg(["fire_tensor_addcmul", "fire_tensor_addcdiv", "fire_nn_remove_spectral_norm_tensor"], [U, U, U, D], U)
    reg(["fire_tensor_addmv", "fire_tensor_addbmm"], [U, U, U, D, D], U)
    reg(["fire_tensor_cholesky_inverse", "fire_dist_transform_corr_cholesky"], [U, I], U)
    reg(["fire_tensor_add_inplace", "fire_tensor_sub_inplace"], [U, U, D], I)
    reg(["fire_tensor_mul_inplace", "fire_tensor_div_inplace", "fire_tensor_pow_inplace"], [U, U], I)
    reg([
        "fire_tensor_add_scalar_inplace", "fire_tensor_sub_scalar_inplace",
        "fire_tensor_mul_scalar_inplace", "fire_tensor_div_scalar_inplace",
        "fire_tensor_pow_scalar_inplace", "fire_nn_init_constant_inplace",
    ], [U, D], I)
    reg([
        "fire_tensor_add_scalar_i64_inplace",
        "fire_tensor_sub_scalar_i64_inplace",
        "fire_tensor_mul_scalar_i64_inplace",
    ], [U, I64], I)
    reg(["fire_tensor_addcmul_inplace", "fire_tensor_addcdiv_inplace"], [U, U, U, D], I)
    reg(["fire_nn_init_uniform_inplace", "fire_nn_init_normal_inplace", "fire_nn_init_sparse_inplace"], [U, D, D, I, U], I)
    reg(["fire_nn_init_xavier_uniform_inplace", "fire_nn_init_xavier_normal_inplace", "fire_nn_init_orthogonal_inplace"], [U, D, I, U], I)
    reg(["fire_nn_init_kaiming_uniform_inplace", "fire_nn_init_kaiming_normal_inplace"], [U, D, CP, CP, I, U], I)
    reg(["fire_cuda_get_device_name", "fire_rocm_get_device_name"], [Z, PC, Z], I)
    reg(["fire_device_empty_cache", "fire_device_synchronize", "fire_device_reset_peak_memory_stats"], [U32, Z], I)
    reg(["fire_dist_low_rank_mvn_eval", "fire_dist_generalized_pareto_eval"], [U, U, U, U, U32, U, I, PZ, Z], U)
    reg(["fire_dist_kumaraswamy_eval", "fire_dist_inverse_gamma_eval", "fire_dist_fisher_snedecor_eval"], [U, U, U, U32, U, I, PZ, Z], U)
    reg(["fire_graph_unsqueeze", "fire_graph_log_softmax"], [U, Z, Z], I64)
    reg(["fire_graph_cat", "fire_graph_stack"], [U, PZ, Z, Z], I64)
    reg(["fire_graph_logsumexp", "fire_graph_amax", "fire_graph_amin"], [U, Z, PZ, Z, I], I64)

    # Individual specifications
    specs: list[tuple[str, list[Any], Any]] = [
        # surface_tensor_api.rs
        ("fire_tensor_aminmax", [U, I, I64, I, PU, PU], I),
        ("fire_tensor_prod_dim", [U, I64, I], U),
        ("fire_tensor_count_nonzero", [U, I, I64], U),
        ("fire_tensor_broadcast_to", [U, PZ, Z], U),
        ("fire_tensor_linalg_cross", [U, U, I, I64], U),
        ("fire_tensor_combinations", [U, Z, I], U),
        ("fire_tensor_gradient", [U, PD, Z, PI64, Z, Z, PU, Z, PZ], I),
        ("fire_tensor_histogramdd", [U, PZ, Z, PD, PD, I, I, PU, PU, Z], I),
        ("fire_tensor_lu_unpack", [U, U, I, I, PU, PU, PU], I),
        ("fire_tensor_linalg_polar", [U, PU, PU], I),
        ("fire_tensor_clamp_inplace", [U, I, D, I, D], I),
        ("fire_tensor_unary_inplace", [U, U32], I),
        ("fire_tensor_fill_diagonal_inplace", [U, D, I], I),
        ("fire_tensor_index_put", [U, PU, Z, U, I], U),
        ("fire_tensor_index_put_inplace", [U, PU, Z, U, I], I),
        ("fire_tensor_stochastic_inplace", [U, U32, D, D, I, I64, I], I),
        ("fire_autograd_set_detect_anomaly", [I, I], I),
        ("fire_autograd_set_grad_enabled", [I], I),
        # surface_subsystems_api.rs
        ("fire_nn_init_calculate_gain", [CP, I, D, PD], I),
        ("fire_nn_init_trunc_normal_inplace", [U, D, D, D, D, I, U], I),
        ("fire_nn_init_dirac_inplace", [U, Z], I),
        ("fire_nn_parameters_to_vector", [PU, Z], U),
        ("fire_nn_vector_to_parameters", [U, PU, Z], I),
        ("fire_nn_fuse_conv_bn_weights", [U, U, U, U, D, U, U, I, PU, PU], I),
        ("fire_nn_fuse_linear_bn_weights", [U, U, U, U, D, U, U, PU, PU], I),
        ("fire_nn_remove_weight_norm_tensor", [U, U, I64], U),
        ("fire_igpu_get_device_name", [PC, Z], I),
        ("fire_device_memory_stats", [U32, Z, PU, PU, PU, PU], I),
        ("fire_dist_transform_corr_cholesky_ladj", [U, U], U),
        ("fire_dist_continuous_bernoulli_eval", [U, I, D, D, U, U32, U, I, PZ, Z], U),
        ("fire_dist_one_hot_cat_st_eval", [U, I, U, U32, U, I, PZ, Z], U),
        # compile_wave12_api.rs
        ("fire_graph_permute", [U, Z, PZ, Z], I64),
        ("fire_graph_slice", [U, Z, Z, Z, Z, Z], I64),
        ("fire_graph_select", [U, Z, Z, Z], I64),
        ("fire_graph_squeeze", [U, Z, I, Z], I64),
        ("fire_graph_conv3d", [U, Z, Z, I, Z, PZ, PZ, PZ, Z], I64),
        ("fire_graph_interpolate", [U, Z, Z, Z, U8, I], I64),
        ("fire_graph_grid_sample", [U, Z, Z, U8, U8, I], I64),
        ("fire_graph_addcmul", [U, Z, Z, Z, D], I64),
    ]
    for name, argtypes, restype in specs:
        _bind(lib, name, argtypes, restype)


configure_surface_signatures = _configure_surface_ffi
