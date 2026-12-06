"""Wave 10 Complementary Ops, Special Math, Signal Windows, Linalg & Masked C-ABI bindings."""

from __future__ import annotations

from ctypes import (
    CDLL, POINTER, c_char_p, c_double, c_int32, c_int64,
    c_size_t, c_ssize_t, c_uint32, c_uint64, c_void_p,
)
from typing import Any, Sequence

# ============================================================================
# Shared C-ABI Enum Code Tables (1-to-1 with Wave 10 Rust decoders)
# ============================================================================

SPECIAL_UNARY_CODES: dict[str, int] = {
    "entr": 0, "expit": 1, "exp2": 2, "erfcx": 3, "ndtr": 4, "log_ndtr": 5, "sinc": 6,
    "i0": 7, "i0e": 8, "i1": 9, "i1e": 10,
    "bessel_j0": 11, "bessel_j1": 12, "bessel_y0": 13, "bessel_y1": 14,
    "lgamma": 15, "digamma": 16,
}

SPECIAL_BINARY_CODES: dict[str, int] = {
    "xlogy": 0, "xlog1py": 1, "gammainc": 2, "gammaincc": 3, "zeta": 4,
}

SPECIAL_ORTHO_CODES: dict[str, int] = {
    "chebyshev_t": 0, "chebyshev_u": 1, "hermite_h": 2, "hermite_he": 3,
    "laguerre_l": 4, "legendre_p": 5,
}

SIGNAL_WINDOW_CODES: dict[str, int] = {
    "kaiser": 0, "gaussian": 1, "cosine": 2, "exponential": 3,
}

COMP_FLOAT_BINARY_CODES: dict[str, int] = {
    "hypot": 0, "copysign": 1, "nextafter": 2, "heaviside": 3,
}

COMP_INT_BINARY_CODES: dict[str, int] = {
    "gcd": 0, "lcm": 1, "and": 2, "or": 3, "xor": 4, "lshift": 5, "rshift": 6,
}

BITWISE_SCALAR_CODES: dict[str, int] = {
    "and": 0, "or": 1, "xor": 2, "lshift": 3, "rshift": 4,
}

LAYOUT_CAT_CODES: dict[str, int] = {
    "hstack": 0, "vstack": 1, "dstack": 2, "column_stack": 3,
}

MASKED_REDUCE_CODES: dict[str, int] = {
    "sum": 0, "prod": 1, "mean": 2, "var": 3, "std": 4,
    "amax": 5, "amin": 6, "norm": 7, "logsumexp": 8,
}

MASKED_DIM_OP_CODES: dict[str, int] = {
    "softmax": 0, "log_softmax": 1, "softmin": 2, "normalize": 3,
    "cumsum": 4, "cumprod": 5, "argmax": 6, "argmin": 7,
}


def configure_comp_signatures(lib: CDLL) -> None:
    """Configures fail-fast ctypes argtypes/restype for all 41 Wave 10 C-ABI symbols."""
    U, U32, I, I64, Z, S = c_uint64, c_uint32, c_int32, c_int64, c_size_t, c_ssize_t
    D, P, CP = c_double, c_void_p, c_char_p
    PU, PS = POINTER(U), POINTER(S)

    def reg(names: Sequence[str], argtypes: list[Any], restype: Any) -> None:
        for name in names:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype

    # Grouped identical Wave 10 signatures
    reg(["fire_cuda_kernel_names_json", "fire_rocm_kernel_names_json"], [], P)
    reg(["fire_rocm_driver_version"], [], I)
    reg(["fire_tensor_bitwise_not"], [U], U)
    reg(["fire_tensor_ldexp"], [U, U], U)
    reg(["fire_tensor_frexp", "fire_linalg_eig", "fire_linalg_inv_ex"], [U, PU], U)
    reg(["fire_tensor_cartesian_prod", "fire_tensor_block_diag"], [PU, Z], U)
    reg(
        [
            "fire_special_binary",
            "fire_special_ortho_poly",
            "fire_tensor_comp_float_binary",
            "fire_tensor_comp_int_binary",
        ],
        [U, U, U32],
        U,
    )

    # Individual Wave 10 specifications
    specs: list[tuple[str, list[Any], Any]] = [
        # Special math & signal windows
        ("fire_special_unary", [U, U32], U),
        ("fire_special_logit", [U, I, D], U),
        ("fire_special_polygamma", [Z, U], U),
        ("fire_special_multigammaln", [U, Z], U),
        ("fire_signal_window", [U32, Z, I, D, I, D, I, I], U),
        # Search, histograms, contractions, grid & matrix builders
        ("fire_tensor_cdist", [U, U, D], U),
        ("fire_tensor_tensordot_int", [U, U, Z], U),
        ("fire_tensor_tensordot_axes", [U, U, PS, Z, PS, Z], U),
        ("fire_tensor_einsum_path_json", [CP, PU, Z], P),
        ("fire_tensor_searchsorted", [U, U, I, I, I], U),
        ("fire_tensor_histc", [U, Z, D, D], U),
        ("fire_tensor_histogram", [U, U, Z, I, D, D, U, I, PU], U),
        ("fire_tensor_isin", [U, U, I, I], U),
        ("fire_tensor_meshgrid", [PU, Z, I, PU], I),
        ("fire_tensor_vander", [U, I, Z, I], U),
        # Scans, calculus, bitwise scalar & layout helpers
        ("fire_tensor_cummax_cummin", [U, S, I, PU], U),
        ("fire_tensor_logcumsumexp", [U, S], U),
        ("fire_tensor_diff", [U, Z, S, U, U], U),
        ("fire_tensor_trapezoid", [U, U, D, S, I], U),
        ("fire_tensor_bitwise_scalar", [U, I64, U32], U),
        ("fire_tensor_layout_cat", [PU, Z, U32], U),
        ("fire_tensor_split_sections", [U, Z, S, PU, Z], S),
        ("fire_tensor_split_indices", [U, PS, Z, S, PU, Z], S),
        ("fire_tensor_rot90", [U, I64, S, S], U),
        ("fire_tensor_broadcast_tensors", [PU, Z, PU], I),
        # Masked reductions, normalizations & scans
        ("fire_masked_reduce", [U, U, PS, Z, I, U32, Z, D], U),
        ("fire_masked_dim_op", [U, U, I, S, I, U32, D, D], U),
    ]
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
