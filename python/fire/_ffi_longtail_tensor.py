"""Wave 13 Longtail Tensor / Autograd / MoE C-ABI ctypes signatures (55 `fire_*` symbols)."""

from __future__ import annotations

import ctypes
from ctypes import (
    CDLL, CFUNCTYPE, POINTER, c_double, c_int16, c_int32, c_int64,
    c_size_t, c_ssize_t, c_uint16, c_uint32, c_uint64, c_void_p,
)
from typing import Any

from . import _ffi

# Callback signatures for `fire_tensor_register_post_accumulate_grad_hook`.
POST_ACCUMULATE_HOOK_CB = CFUNCTYPE(c_int32, c_uint64, c_void_p)
FREE_CTX_CB = CFUNCTYPE(None, c_void_p)

_U, _U16, _U32 = c_uint64, c_uint16, c_uint32
_I16, _I, _I64, _Z, _S, _D, _P = c_int16, c_int32, c_int64, c_size_t, c_ssize_t, c_double, c_void_p
_PU, _PI16, _PU16, _PU32 = POINTER(_U), POINTER(_I16), POINTER(_U16), POINTER(_U32)
_PI, _PI64, _PZ = POINTER(_I), POINTER(_I64), POINTER(_Z)

_SPECS: tuple[tuple[str, list[Any], Any], ...] = (
    # Group 31: 17-DType metadata, integer tensor creation/copy, and short() cast
    ("fire_dtype_is_signed", [_I], _I),
    ("fire_iinfo_u64", [_I, _PI, _PI64, _PU, _PI], _I),
    ("fire_tensor_from_i16", [_PI16, _Z, _PZ, _Z, _I], _U),
    ("fire_tensor_from_u16", [_PU16, _Z, _PZ, _Z, _I], _U),
    ("fire_tensor_from_u32", [_PU32, _Z, _PZ, _Z, _I], _U),
    ("fire_tensor_from_u64", [_PU, _Z, _PZ, _Z, _I], _U),
    ("fire_tensor_copy_i16", [_U, _PI16, _Z], _S),
    ("fire_tensor_copy_u16", [_U, _PU16, _Z], _S),
    ("fire_tensor_copy_u32", [_U, _PU32, _Z], _S),
    ("fire_tensor_copy_u64", [_U, _PU, _Z], _S),
    ("fire_tensor_short", [_U], _U),
    # Group 34: Pinned host memory & async H2D/D2H device transfers
    ("fire_tensor_is_pinned", [_U], _I),
    ("fire_tensor_pin_memory", [_U], _U),
    ("fire_tensor_to_device_async", [_U, _I, _I], _U),
    # Group 32: Autograd retain_grad & post-accumulate grad hooks
    ("fire_tensor_retain_grad", [_U], _I),
    ("fire_tensor_retains_grad", [_U], _I),
    ("fire_tensor_register_post_accumulate_grad_hook", [_U, _P, _P, _P], _U),
    # Group 32: Tensor views, copies, shape & predicate helpers
    ("fire_tensor_unfold_view", [_U, _I64, _Z, _Z], _U),
    ("fire_tensor_unflatten", [_U, _I64, _PI64, _Z], _U),
    ("fire_tensor_sum_to_size", [_U, _PZ, _Z], _U),
    ("fire_tensor_split_with_sizes", [_U, _PZ, _Z, _I64, _PU, _Z], _S),
    ("fire_tensor_narrow_copy", [_U, _I64, _Z, _Z], _U),
    ("fire_tensor_expand_copy", [_U, _PI64, _Z], _U),
    ("fire_tensor_is_same_size", [_U, _U], _I),
    ("fire_tensor_isreal", [_U], _U),
    # Group 32: View mutators (*_)
    ("fire_tensor_squeeze_inplace", [_U, _I, _I64], _I),
    ("fire_tensor_unsqueeze_inplace", [_U, _I64], _I),
    ("fire_tensor_transpose_inplace", [_U, _I64, _I64], _I),
    ("fire_tensor_t_inplace", [_U], _I),
    ("fire_tensor_swapaxes_inplace", [_U, _I64, _I64], _I),
    ("fire_tensor_swapdims_inplace", [_U, _I64, _I64], _I),
    # Group 32: In-place longtail mutators
    ("fire_tensor_tril_inplace", [_U, _I64], _I),
    ("fire_tensor_triu_inplace", [_U, _I64], _I),
    ("fire_tensor_cumsum_inplace", [_U, _I64], _I),
    ("fire_tensor_cumprod_inplace", [_U, _I64], _I),
    ("fire_tensor_renorm_inplace", [_U, _D, _I64, _D], _I),
    ("fire_tensor_nan_to_num_inplace", [_U, _I, _D, _I, _D, _I, _D], _I),
    ("fire_tensor_masked_scatter_inplace", [_U, _U, _U], _I),
    ("fire_tensor_scatter_reduce_inplace", [_U, _I64, _U, _U, _I, _I], _I),
    ("fire_tensor_index_reduce_inplace", [_U, _I64, _U, _U, _I, _I], _I),
    ("fire_tensor_unary_ext_inplace", [_U, _I, _I, _D, _I64], _I),
    ("fire_tensor_binary_ext_inplace", [_U, _U, _I], _I),
    ("fire_tensor_scalar_ext_inplace", [_U, _I, _D, _I64], _I),
    ("fire_tensor_blas_ext_inplace", [_U, _U, _U, _I, _D, _D], _I),
    # Group 32: Complementary Tensor math & Hermitian matrix square root
    ("fire_kron", [_U, _U], _U),
    ("fire_ger", [_U, _U], _U),
    ("fire_msort", [_U], _U),
    ("fire_renorm", [_U, _D, _I64, _D], _U),
    ("fire_hardshrink", [_U, _D], _U),
    ("fire_linalg_matrix_sqrth", [_U], _U),
    # Group 33: MoE grouped GEMM, fused linear cross-entropy, pooling & dropout
    ("fire_grouped_mm", [_U, _U, _U, _U, _I], _U),
    ("fire_scaled_grouped_mm", [_U, _U, _U, _U, _U, _U, _I], _U),
    ("fire_linear_cross_entropy", [_U, _U, _U, _U, _I, _I64, _D, _I, _Z], _U),
    ("fire_max_pool2d_with_indices", [_U, _Z, _Z, _Z, _Z, _Z, _Z, _Z, _Z, _I, _PU], _U),
    ("fire_feature_alpha_dropout", [_U, _D, _I], _U),
)

LONGTAIL_TENSOR_SYMBOLS: tuple[str, ...] = tuple(name for name, _, _ in _SPECS)

_REGISTERED_LIB_ID: int | None = None


def register_longtail_tensor_ffi(lib: ctypes.CDLL) -> None:
    """Configures fail-fast ctypes argtypes/restype for all Wave 13 tensor/autograd/MoE C-ABI symbols."""
    global _REGISTERED_LIB_ID
    for name, argtypes, restype in _SPECS:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    _REGISTERED_LIB_ID = id(lib)


def get_lib() -> CDLL:
    """Returns the cached `fire_ffi` library with Wave 13 longtail tensor FFI signatures bound."""
    lib = _ffi.get_lib()
    if _REGISTERED_LIB_ID != id(lib):
        register_longtail_tensor_ffi(lib)
    return lib


__all__ = [
    "POST_ACCUMULATE_HOOK_CB",
    "FREE_CTX_CB",
    "LONGTAIL_TENSOR_SYMBOLS",
    "register_longtail_tensor_ffi",
    "get_lib",
]
