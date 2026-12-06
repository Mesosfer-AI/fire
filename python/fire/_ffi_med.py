"""Wave 8 Medium-Priority & Domain Subsystems C-ABI ctypes signature bindings for `fire_ffi`."""

from __future__ import annotations

from ctypes import (
    CDLL, POINTER, c_char_p, c_double, c_float, c_int32, c_int64,
    c_size_t, c_ssize_t, c_uint64, c_void_p,
)
from typing import Any, Sequence

from . import _ffi

# ============================================================================
# Shared C-ABI Enum Code Tables (1-to-1 with `fire-ffi` Wave 8 decoders)
# ============================================================================

EXT_ACT_OP_CODES: dict[str, int] = {
    "leaky_relu": 0, "elu": 1, "selu": 2, "celu": 3, "mish": 4,
    "hardswish": 5, "hardsigmoid": 6, "hardtanh": 7, "softplus": 8,
    "softsign": 9, "logsigmoid": 10,
}

PAD_MODE_CODES: dict[str, int] = {
    "constant": 0, "reflect": 1, "replicate": 2, "circular": 3,
}

LOSS_REDUCTION_CODES: dict[str, int] = {
    "none": 0, "mean": 1, "sum": 2, "batchmean": 3,
}

INTERP_MODE_CODES: dict[str, int] = {
    "nearest": 0, "linear": 1, "bilinear": 2, "bicubic": 3, "trilinear": 4,
}

EMBBAG_MODE_CODES: dict[str, int] = {
    "sum": 0, "mean": 1, "max": 2,
}

QR_MODE_CODES: dict[str, int] = {
    "reduced": 0, "complete": 1, "r": 2,
}

MATRIX_NORM_ORD_CODES: dict[Any, int] = {
    "fro": 0, "nuc": 1,
    float("inf"): 2, "inf": 2, float("-inf"): 3, "-inf": 3,
    1: 4, 1.0: 4, -1: 5, -1.0: 5,
    2: 6, 2.0: 6, -2: 7, -2.0: 7,
}

COND_ORD_CODES: dict[Any, int] = {
    None: 0, 2: 0, 2.0: 0, -2: 1, -2.0: 1, "fro": 2,
    float("inf"): 3, "inf": 3, float("-inf"): 4, "-inf": 4,
    1: 5, 1.0: 5, -1: 6, -1.0: 6,
}

FFT_NORM_CODES: dict[str, int] = {
    "backward": 0, "ortho": 1, "forward": 2,
}

FFT_1D_KIND_CODES: dict[str, int] = {
    "fft": 0, "ifft": 1, "rfft": 2, "irfft": 3, "hfft": 4, "ihfft": 5,
}

FFT_ND_KIND_CODES: dict[str, int] = {
    "fftn": 0, "ifftn": 1, "rfftn": 2, "irfftn": 3,
}

WINDOW_KIND_CODES: dict[str, int] = {
    "hann": 0, "hamming": 1, "blackman": 2, "bartlett": 3,
}

STFT_PAD_CODES: dict[str, int] = {
    "reflect": 0, "constant": 1, "replicate": 2,
}

DIST_CODES: dict[str, int] = {
    "normal": 0, "uniform": 1, "exponential": 2, "laplace": 3, "gumbel": 4,
    "gamma": 5, "beta": 6, "categorical": 7, "bernoulli": 8,
    "dirichlet": 9, "multivariate_normal": 10,
}


def parse_loss_reduction(reduction: str) -> int:
    key = reduction.strip().lower()
    if key not in LOSS_REDUCTION_CODES:
        raise _ffi.FireError(f"Invalid reduction '{reduction}'", code="INVALID_ARGUMENT")
    return LOSS_REDUCTION_CODES[key]


def configure_med_signatures(lib: CDLL) -> None:
    """Configures fail-fast ctypes argtypes/restype for all 170 Wave 8 C-ABI symbols."""
    U, I, I64, Z, S = c_uint64, c_int32, c_int64, c_size_t, c_ssize_t
    F, D, P, CP = c_float, c_double, c_void_p, c_char_p
    PU, PZ, PS, PCP = POINTER(U), POINTER(Z), POINTER(S), POINTER(CP)

    def reg(names: Sequence[str], argtypes: list[Any], restype: Any) -> None:
        for name in names:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype

    # Zero-arg calls
    reg(["fire_profiler_start"], [], U)

    # Single-handle -> I (step / zero_grad / free)
    reg([
        "fire_adam_step", "fire_adam_zero_grad", "fire_adam_free",
        "fire_rmsprop_step", "fire_rmsprop_zero_grad", "fire_rmsprop_free",
        "fire_adagrad_step", "fire_adagrad_zero_grad", "fire_adagrad_free",
        "fire_adadelta_step", "fire_adadelta_zero_grad", "fire_adadelta_free",
        "fire_nadam_step", "fire_nadam_zero_grad", "fire_nadam_free",
        "fire_radam_step", "fire_radam_zero_grad", "fire_radam_free",
        "fire_adafactor_step", "fire_adafactor_zero_grad", "fire_adafactor_free",
        "fire_averaged_model_free", "fire_dist_free",
        "fire_sparse_coo_free", "fire_sparse_csr_free", "fire_nested_free",
        "fire_profiler_free", "fire_exported_program_free", "fire_blob_free",
    ], [U], I)

    # Single-handle -> U
    reg([
        "fire_linalg_svdvals", "fire_linalg_inv", "fire_linalg_det",
        "fire_view_as_real", "fire_view_as_complex",
        "fire_tensor_real", "fire_tensor_imag", "fire_tensor_conj", "fire_tensor_angle",
        "fire_dist_mean", "fire_dist_variance", "fire_dist_entropy",
        "fire_sparse_coo_coalesce", "fire_sparse_coo_to_dense", "fire_sparse_coo_to_csr",
        "fire_sparse_coo_indices", "fire_sparse_coo_values",
        "fire_sparse_csr_to_dense", "fire_sparse_csr_to_coo",
        "fire_sparse_csr_crow", "fire_sparse_csr_col", "fire_sparse_csr_values",
    ], [U], U)

    # Single-handle -> I64 / P
    reg(["fire_nested_len", "fire_blob_len"], [U], I64)
    reg(["fire_profiler_stop_and_json", "fire_profiler_summary_json"], [U], P)

    # Two-handle -> U
    reg([
        "fire_tensor_prelu", "fire_kron", "fire_complex", "fire_polar",
        "fire_dist_log_prob", "fire_dist_cdf", "fire_dist_icdf", "fire_dist_kl_divergence",
        "fire_sparse_csr_spmm",
    ], [U, U], U)

    # Optimizer set_lr (U, D) -> I
    reg([
        "fire_adam_set_lr", "fire_rmsprop_set_lr", "fire_adagrad_set_lr",
        "fire_adadelta_set_lr", "fire_nadam_set_lr", "fire_radam_set_lr", "fire_adafactor_set_lr",
    ], [U, D], I)

    # Detailed individual specifications
    specs: list[tuple[str, list[Any], Any]] = [
        # Compile (16)
        ("fire_graph_conv1d", [U, Z, Z, I64, Z, Z, Z, Z], I64),
        ("fire_graph_conv2d", [U, Z, Z, I64, Z, Z, Z, Z, Z, Z, Z], I64),
        ("fire_graph_max_pool2d", [U, Z, Z, Z, Z, Z, Z, Z], I64),
        ("fire_graph_avg_pool2d", [U, Z, Z, Z, Z, Z, Z, Z], I64),
        ("fire_graph_adaptive_avg_pool2d", [U, Z, Z, Z], I64),
        ("fire_graph_batch_norm2d", [U, Z, I64, I64, I64, I64, I, F, F], I64),
        ("fire_graph_group_norm", [U, Z, I64, I64, Z, F], I64),
        ("fire_graph_pad", [U, Z, PS, Z, I, D], I64),
        ("fire_graph_clamp", [U, Z, I, D, I, D], I64),
        ("fire_graph_where", [U, Z, Z, Z], I64),
        ("fire_graph_gather", [U, Z, S, Z], I64),
        ("fire_graph_index_select", [U, Z, S, Z], I64),
        ("fire_graph_ext_activation", [U, I, Z, D, D], I64),
        ("fire_graph_mse_loss", [U, Z, Z], I64),
        ("fire_graph_bce_with_logits_loss", [U, Z, Z], I64),
        ("fire_graph_kl_div_loss", [U, Z, Z, I, I], I64),
        # Activations, Padding, Losses & Spatial Vision (27 + fire_tensor_prelu above = 28)
        ("fire_tensor_ext_activation", [I, U, D, D], U),
        ("fire_tensor_glu", [U, S], U),
        ("fire_tensor_pad_mode", [U, PS, Z, I, D], U),
        ("fire_loss_mse", [U, U, I], U),
        ("fire_loss_l1", [U, U, I], U),
        ("fire_loss_smooth_l1", [U, U, D, I], U),
        ("fire_loss_huber", [U, U, D, I], U),
        ("fire_loss_bce_with_logits", [U, U, U, U, I], U),
        ("fire_loss_bce", [U, U, U, I], U),
        ("fire_loss_nll", [U, U, U, I64, I], U),
        ("fire_loss_kl_div", [U, U, I, I], U),
        ("fire_loss_cosine_embedding", [U, U, U, D, I], U),
        ("fire_loss_ctc", [U, U, PZ, PZ, Z, Z, I, I], U),
        ("fire_conv3d", [U, U, U, PZ, PZ, PZ, Z], U),
        ("fire_conv_transpose1d", [U, U, U, Z, Z, Z, Z, Z], U),
        ("fire_conv_transpose2d", [U, U, U, PZ, PZ, PZ, PZ, Z], U),
        ("fire_conv_transpose3d", [U, U, U, PZ, PZ, PZ, PZ, Z], U),
        ("fire_adaptive_avg_pool2d", [U, Z, Z], U),
        ("fire_adaptive_max_pool2d", [U, Z, Z, PU], U),
        ("fire_interpolate", [U, PZ, Z, I, I], U),
        ("fire_unfold", [U, PZ, PZ, PZ, PZ], U),
        ("fire_fold", [U, PZ, PZ, PZ, PZ, PZ], U),
        ("fire_pixel_shuffle", [U, Z], U),
        ("fire_pixel_unshuffle", [U, Z], U),
        ("fire_batch_norm1d", [U, U, U, U, U, I, D, D], U),
        ("fire_instance_norm", [U, U, U, U, U, I, D, D], U),
        ("fire_embedding_bag", [U, U, U, I, U, I64], U),
        # Optimizers & Averaging constructors + clip/update/copy/get
        ("fire_clip_grad_value_", [PU, Z, D], I),
        ("fire_adam_new", [PU, Z, D, D, D, D, D, I, I], U),
        ("fire_rmsprop_new", [PU, Z, D, D, D, D, D, I], U),
        ("fire_adagrad_new", [PU, Z, D, D, D, D, D], U),
        ("fire_adadelta_new", [PU, Z, D, D, D, D], U),
        ("fire_nadam_new", [PU, Z, D, D, D, D, D, D, I], U),
        ("fire_radam_new", [PU, Z, D, D, D, D, D, I], U),
        ("fire_adafactor_new", [PU, Z, D, D, D, D, D, D], U),
        ("fire_averaged_model_new", [PU, Z, I, D], U),
        ("fire_averaged_model_update", [U, PU, Z], I),
        ("fire_averaged_model_copy_to", [U, PU, Z], I),
        ("fire_averaged_model_get_param", [U, Z], U),
        # Linalg & Complex/FFT
        ("fire_linalg_qr", [U, I, PU, PU], I),
        ("fire_linalg_svd", [U, I, PU, PU, PU], I),
        ("fire_linalg_cholesky", [U, I], U),
        ("fire_linalg_lu_factor", [U, PU, PU], I),
        ("fire_linalg_lu", [U, PU, PU, PU], I),
        ("fire_linalg_lu_solve", [U, U, U, I, I], U),
        ("fire_linalg_solve", [U, U, I], U),
        ("fire_linalg_solve_triangular", [U, U, I, I, I], U),
        ("fire_linalg_pinv", [U, I, D, I], U),
        ("fire_linalg_eigh", [U, I, PU, PU], I),
        ("fire_linalg_eigvalsh", [U, I], U),
        ("fire_linalg_slogdet", [U, PU, PU], I),
        ("fire_linalg_matrix_norm", [U, I, S, S, I], U),
        ("fire_linalg_cond", [U, I], U),
        ("fire_linalg_lstsq", [U, U, I, D, PU, PU, PU, PU], I),
        ("fire_linalg_cross", [U, U, S], U),
        ("fire_fft_1d", [I, U, I64, S, I], U),
        ("fire_fft_nd", [I, U, PZ, Z, PS, Z, I], U),
        ("fire_fft_shift", [U, PS, Z, I], U),
        ("fire_fft_freq", [Z, D, I, I, I], U),
        ("fire_window_fn", [I, Z, I, I, I], U),
        ("fire_stft", [U, Z, I64, I64, U, I, I, I, I, I], U),
        ("fire_istft", [U, Z, I64, I64, U, I, I, I, I64], U),
        # Distributions, Sparse, Nested, Profiler, Export & ONNX
        ("fire_dist_new", [I, U, U, I], U),
        ("fire_dist_sample", [U, PZ, Z, U, I], U),
        ("fire_gumbel_softmax", [U, D, I, S, U, U], U),
        ("fire_sparse_coo_new", [U, U, PZ, Z], U),
        ("fire_sparse_csr_new", [U, U, U, PZ, Z], U),
        ("fire_sparse_csr_addmm", [U, U, U, D, D], U),
        ("fire_nested_new", [PU, Z], U),
        ("fire_nested_unbind", [U, PU, Z], I64),
        ("fire_nested_to_padded", [U, D, I64], U),
        ("fire_nested_from_padded", [U, PZ, Z], U),
        ("fire_nested_varlen_sdpa", [U, U, U, I, I, D], U),
        ("fire_profiler_record_scope", [U, CP, U, Z], I),
        ("fire_export_program", [U, Z, PCP, PU, Z, CP, CP], U),
        ("fire_exported_program_run", [U, PU, Z, PU, Z], I64),
        ("fire_exported_program_save", [U, CP], I),
        ("fire_exported_program_load", [CP, I], U),
        ("fire_export_onnx_to_blob", [U, I64], U),
        ("fire_export_onnx_file", [U, CP, I64], I),
        ("fire_blob_copy", [U, P, Z], I),
        ("fire_inspect_onnx_bytes", [P, Z], P),
    ]
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
