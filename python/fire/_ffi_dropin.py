"""Wave 11 Drop-In Completeness C-ABI ctypes signatures (all 129 `fire_*` symbols) & device maps."""

from __future__ import annotations

from ctypes import (
    CDLL, POINTER, c_char_p, c_double, c_int32, c_int64,
    c_size_t, c_ssize_t, c_uint64, c_void_p,
)
from typing import Any, Sequence


# ============================================================================
# Multi-Ordinal Device Code Maps (1-to-1 with `fire-ffi/src/handles.rs`)
# ============================================================================

def _parse_ordinal_device(key: str) -> int | None:
    if key.startswith("cuda:"):
        rest = key[5:]
        if rest.isascii() and rest.isdigit():
            ord_idx = int(rest)
            if 0 <= ord_idx < 1024:
                return 3 if ord_idx == 0 else 1000 + ord_idx
    elif key.startswith("rocm:"):
        rest = key[5:]
        if rest.isascii() and rest.isdigit():
            ord_idx = int(rest)
            if 0 <= ord_idx < 1024:
                return 4 if ord_idx == 0 else 2024 + ord_idx
    return None


class _DeviceToCodeMap(dict[str, int]):
    """`dict` mapping canonical device strings (including `cuda:k` / `rocm:k`) to C-ABI codes."""

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        return isinstance(key, str) and _parse_ordinal_device(key) is not None

    def __getitem__(self, key: str) -> int:
        if super().__contains__(key):
            return super().__getitem__(key)
        if isinstance(key, str):
            code = _parse_ordinal_device(key)
            if code is not None:
                return code
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


class _CodeToDeviceMap(dict[int, str]):
    """`dict` decoding C-ABI device codes (including multi-ordinal `cuda:k` / `rocm:k`) to strings."""

    def __contains__(self, code: object) -> bool:
        if super().__contains__(code):
            return True
        return isinstance(code, int) and not isinstance(code, bool) and (1000 <= code <= 3047)

    def __getitem__(self, code: int) -> str:
        if super().__contains__(code):
            return super().__getitem__(code)
        if isinstance(code, int) and not isinstance(code, bool):
            if 1000 <= code <= 2023:
                return f"cuda:{code - 1000}"
            if 2024 <= code <= 3047:
                return f"rocm:{code - 2024}"
        raise KeyError(code)

    def get(self, code: int, default: Any = None) -> Any:
        try:
            return self[code]
        except KeyError:
            return default


def make_device_maps() -> tuple[dict[str, int], dict[int, str]]:
    """Builds multi-ordinal-aware `DEVICE_TO_CODE` and `CODE_TO_DEVICE` maps for `_ffi.py`."""
    d2c = _DeviceToCodeMap({
        "cpu": 0, "igpu": 1, "gpu": 1, "opencl": 1,
        "meta": 2, "cuda": 3, "cuda:0": 3, "rocm": 4, "rocm:0": 4, "hip": 4,
    })
    c2d = _CodeToDeviceMap({0: "cpu", 1: "igpu", 2: "meta", 3: "cuda:0", 4: "rocm:0"})
    return (d2c, c2d)


# ============================================================================
# Shared C-ABI Enum Code Tables (1-to-1 with Wave 11 Rust FFI decoders)
# ============================================================================

MATMUL_PRECISION_CODES: dict[str, int] = {"highest": 0, "high": 1, "medium": 2}
CODE_TO_MATMUL_PRECISION: dict[int, str] = {0: "highest", 1: "high", 2: "medium"}

RAND_LIKE_CODES: dict[str, int] = {"rand_like": 0, "randn_like": 1, "randint_like": 2}
PRED_OP_CODES: dict[str, int] = {"isfinite": 0, "isposinf": 1, "isneginf": 2, "signbit": 3, "sgn": 4}
QUANTILE_INTERP_CODES: dict[str, int] = {"linear": 0, "lower": 1, "higher": 2, "midpoint": 3, "nearest": 4}
UNARY_MATH_CODES: dict[str, int] = {"log2": 0, "log10": 1, "deg2rad": 2, "rad2deg": 3, "frac": 4}
BINARY_MATH_CODES: dict[str, int] = {"logaddexp": 0, "logaddexp2": 1, "fmax": 2, "fmin": 3, "float_power": 4}
SCATTER_REDUCE_CODES: dict[str, int] = {"sum": 0, "prod": 1, "mean": 2, "amax": 3, "amin": 4}
SEGMENT_REDUCE_CODES: dict[str, int] = {"sum": 0, "prod": 1, "mean": 2, "max": 3, "min": 4}
BLAS_BINARY_CODES: dict[str, int] = {"bmm": 0, "mm": 1, "mv": 2, "dot": 3, "vdot": 4, "inner": 5}

SPECIAL_UNARY_DROPIN_CODES: dict[str, int] = {
    "modified_bessel_i0": 0, "modified_bessel_i1": 1,
    "modified_bessel_k0": 2, "modified_bessel_k1": 3,
    "scaled_modified_bessel_k0": 4, "scaled_modified_bessel_k1": 5,
    "spherical_bessel_j0": 6, "airy_ai": 7,
}
CHEBYSHEV_DROPIN_CODES: dict[str, int] = {
    "v": 0, "w": 1, "shifted_t": 2, "shifted_u": 3, "shifted_v": 4, "shifted_w": 5,
}
FFT_HERMITIAN_CODES: dict[str, int] = {"hfft2": 0, "ihfft2": 1, "hfftn": 2, "ihfftn": 3}
FFT_HERMITIAN_NORM_CODES: dict[str, int] = {"backward": 0, "forward": 1, "ortho": 2}
WINDOW_DROPIN_CODES: dict[str, int] = {"general_cosine": 0, "nuttall": 1, "general_hamming": 2}

NN_DROPIN_ACT_CODES: dict[str, int] = {
    "relu6": 0, "rrelu": 1, "hardshrink": 2, "softshrink": 3,
    "tanhshrink": 4, "threshold": 5, "softmin": 6,
    "dropout1d": 7, "dropout2d": 8, "dropout3d": 9, "alpha_dropout": 10, "normalize": 11,
}
NN_MARGIN_LOSS_CODES: dict[str, int] = {
    "soft_margin": 0, "multi_margin": 1, "multilabel_margin": 2, "multilabel_soft_margin": 3,
}

TRANSFORM_CODES: dict[str, int] = {
    "identity": 0, "affine": 1, "exp": 2, "power": 3, "sigmoid": 4, "tanh": 5,
    "softplus": 6, "abs": 7, "reshape": 8, "stick_breaking": 9, "lower_cholesky": 10, "compose": 11,
}
DIST_EVAL_OP_CODES: dict[str, int] = {
    "log_prob": 0, "sample": 1, "rsample": 2, "entropy": 3, "mean": 4, "variance": 5,
}
EXTENDED_DIST_CODES: dict[str, int] = {
    "log_normal": 0, "logistic_normal": 1, "student_t": 2, "chi2": 3, "cauchy": 4,
    "half_normal": 5, "half_cauchy": 6, "pareto": 7, "weibull": 8, "von_mises": 9,
    "poisson": 10, "geometric": 11, "binomial": 12, "negative_binomial": 13, "multinomial": 14,
    "wishart": 15, "lkj_cholesky": 16, "one_hot_categorical": 17, "relaxed_bernoulli": 18,
    "relaxed_one_hot_categorical": 19, "independent": 20, "mixture_same_family": 21,
}


# ============================================================================
# Fail-Fast ctypes Signature Registration (Exact 129 Wave 11 C-ABI Symbols)
# ============================================================================

def configure_dropin_signatures(lib: CDLL) -> None:
    """Configures fail-fast ctypes argtypes/restype for all 129 Wave 11 C-ABI symbols."""
    U, I, I64, Z, S = c_uint64, c_int32, c_int64, c_size_t, c_ssize_t
    D, P, CP = c_double, c_void_p, c_char_p
    PU, PZ, PS, PD, PCP = POINTER(U), POINTER(Z), POINTER(S), POINTER(D), POINTER(CP)

    def reg(names: Sequence[str], argtypes: list[Any], restype: Any) -> None:
        for name in names:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype

    # Grouped identical signatures
    reg(["fire_seed_random", "fire_initial_seed", "fire_get_rng_state"], [], U)
    reg(["fire_get_default_dtype", "fire_get_default_device", "fire_get_float32_matmul_precision"], [], I)
    reg(["fire_get_num_threads"], [], I64)
    reg(["fire_set_default_dtype", "fire_set_default_device", "fire_set_float32_matmul_precision"], [I], I)
    reg(["fire_set_num_threads"], [Z], I)
    reg(["fire_manual_seed", "fire_corrcoef", "fire_linalg_matrix_exp",
         "fire_sparse_csc_from_dense", "fire_sparse_csc_from_coo", "fire_sparse_csc_from_csr",
         "fire_sparse_csc_to_dense", "fire_sparse_csc_to_coo", "fire_sparse_csc_to_csr"], [U], U)
    reg([
        "fire_set_rng_state",
        "fire_adamax_step", "fire_adamax_zero_grad", "fire_adamax_free",
        "fire_asgd_step", "fire_asgd_zero_grad", "fire_asgd_free",
        "fire_rprop_step", "fire_rprop_zero_grad", "fire_rprop_free",
        "fire_sparse_adam_step", "fire_sparse_adam_zero_grad", "fire_sparse_adam_free",
        "fire_transform_free", "fire_sparse_csc_free",
    ], [U], I)
    reg(["fire_sparse_csc_props_json"], [U], P)
    reg(["fire_adamax_set_lr", "fire_asgd_set_lr", "fire_rprop_set_lr", "fire_sparse_adam_set_lr"], [U, D], I)
    reg(["fire_dropin_pred", "fire_dropin_unary_math", "fire_dropin_special_unary"], [I, U], U)
    reg(["fire_dropin_binary_math", "fire_blas_binary", "fire_dropin_chebyshev"], [I, U, U], U)
    reg(["fire_logical_xor", "fire_take", "fire_linalg_householder_product",
         "fire_transform_call", "fire_transform_inv"], [U, U], U)
    reg(["fire_tensor_equal"], [U, U], I)
    reg(["fire_float_power_scalar", "fire_pdist"], [U, D], U)
    reg(["fire_adamax_new", "fire_asgd_new", "fire_rprop_new"], [PU, Z, D, D, D, D, D, I], U)

    # Individual specifications
    specs: list[tuple[str, list[Any], Any]] = [
        # Group 23: Checkpoint, Factories & Predicates
        ("fire_checkpoint_save_manifest", [CP, CP, PCP, PU, Z], I),
        ("fire_checkpoint_load_manifest_json", [CP, I, I], P),
        ("fire_eye", [Z, Z, I, I], U),
        ("fire_randperm", [Z, U, I, I], U),
        ("fire_rand_like_op", [I, U, I64, I64, I, I, I, I, U], U),
        ("fire_logspace", [D, D, Z, D, I, I], U),
        ("fire_tri_indices", [I, Z, Z, S, I, I], U),
        ("fire_diag_embed", [U, S, S, S], U),
        ("fire_diagflat", [U, S], U),
        ("fire_unravel_index_json", [U, PZ, Z], P),
        ("fire_isclose", [U, U, D, D, I], U),
        ("fire_allclose", [U, U, D, D, I], I),
        # Group 24A: Stats, Math & Views
        ("fire_median_scalar", [U, I], U),
        ("fire_median_dim", [U, S, I, I, PU], U),
        ("fire_kthvalue", [U, Z, S, I, PU], U),
        ("fire_mode", [U, S, I, PU], U),
        ("fire_quantile", [U, PD, Z, I, I, S, I, I, I], U),
        ("fire_nan_reduce", [U, PS, Z, I, I, I], U),
        ("fire_cov", [U, Z, U, U], U),
        ("fire_stat_mean", [U, PS, Z, I, Z, I, I, PU], U),
        ("fire_as_strided", [U, PZ, PZ, Z, I, Z], U),
        # Group 24B: Scatter, View-Scatters & BLAS
        ("fire_scatter_reduce", [U, S, U, U, I, I], U),
        ("fire_index_reduce", [U, S, U, U, I, I], U),
        ("fire_segment_reduce", [U, I, U, U, S, I, D], U),
        ("fire_put", [U, U, U, I], U),
        ("fire_put_inplace", [U, U, U, I], I),
        ("fire_masked_scatter", [U, U, U], U),
        ("fire_unique_consecutive_json", [U, I, I, I, S], P),
        ("fire_select_scatter", [U, U, S, S], U),
        ("fire_slice_scatter", [U, U, S, I, S, I, S, Z], U),
        ("fire_diagonal_scatter", [U, U, S, S, S], U),
        ("fire_baddbmm", [U, U, U, D, D], U),
        ("fire_addr", [U, U, U, D, D], U),
        # Group 26A: Linalg & Tails
        ("fire_linalg_matrix_power", [U, I64], U),
        ("fire_linalg_matrix_rank", [U, I, D, I, D, I], U),
        ("fire_linalg_multi_dot", [PU, Z], U),
        ("fire_linalg_vecdot", [U, U, S], U),
        ("fire_linalg_norm", [U, CP, PS, Z, I, I], U),
        ("fire_geqrf", [U, PU], U),
        ("fire_ormqr", [U, U, U, I, I], U),
        ("fire_linalg_ldl_factor_ex", [U, I, PU, PU], U),
        ("fire_linalg_ldl_solve", [U, U, U, I], U),
        ("fire_linalg_cholesky_ex", [U, I, PU], U),
        ("fire_cholesky_solve", [U, U, I], U),
        ("fire_linalg_lu_factor_ex", [U, PU, PU], U),
        ("fire_linalg_solve_ex", [U, U, I, PU], U),
        ("fire_linalg_tensorsolve", [U, U, PS, Z, I], U),
        ("fire_linalg_tensorinv", [U, Z], U),
        ("fire_svd_pca_lowrank", [U, I, Z, Z, I, I, U, PU, PU], U),
        ("fire_lobpcg", [U, Z, U, U, I, D, Z, PU], U),
        ("fire_fft_hermitian", [I, U, PZ, Z, PS, Z, I], U),
        ("fire_signal_window_dropin", [I, Z, PD, Z, D, I, I, I], U),
        ("fire_masked_median", [U, U, I, S, I, PU], U),
        ("fire_masked_logaddexp", [U, U, U, U, PU], U),
        # Group 26B: NN, Optim, Distributions/Transforms & Sparse CSC/spsolve
        ("fire_nn_dropin_act", [I, U, D, D, S, I, U], U),
        ("fire_nn_lp_pool", [I, U, D, PZ, PZ, I, I], U),
        ("fire_nn_fractional_max_pool", [I, U, PZ, PZ, U, PU], U),
        ("fire_nn_max_unpool_nd", [I, U, U, PZ, PZ, PZ, PZ, Z], U),
        ("fire_nn_pad3d_mode", [U, PS, CP, D], U),
        ("fire_nn_margin_loss", [I, U, U, U, Z, D, I], U),
        ("fire_nn_cross_entropy_weighted", [U, U, U, I64, I, D], U),
        ("fire_sparse_adam_new", [PU, Z, D, D, D, D], U),
        ("fire_optim_set_momentum", [I, U, D], I),
        ("fire_transform_new", [I, U, U, Z, PZ, Z, PZ, Z, PU, Z], U),
        ("fire_transform_ladj", [U, U, U], U),
        ("fire_transformed_dist_eval", [U, PU, Z, I, U, PZ, Z, U], U),
        ("fire_extended_dist_eval", [I, I, U, U, U, I64, D, I, U, PZ, Z, U], U),
        ("fire_sparse_csc_new", [U, U, U, Z, Z], U),
        ("fire_sparse_spdiags", [U, U, Z, Z], U),
        ("fire_sparse_spsolve", [U, I, U], U),
        ("fire_sparse_sum", [U, PS, Z, I], U),
        ("fire_sparse_softmax", [U, S, I], U),
    ]
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
