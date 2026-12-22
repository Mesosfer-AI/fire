"""Wave 14 Tensor, Attention, Sobol & Sparse C-ABI ctypes signatures (54 `fire_w14_*` + 9 fused/decode symbols)."""

from __future__ import annotations

from ctypes import (
    CDLL, POINTER, c_double, c_float, c_int32, c_int64,
    c_size_t, c_uint32, c_uint64, c_void_p,
)
from typing import Any

_U, _U32, _I, _I64, _Z, _F, _D, _P = c_uint64, c_uint32, c_int32, c_int64, c_size_t, c_float, c_double, c_void_p
_PU, _PZ = POINTER(_U), POINTER(_Z)

_SPECS: tuple[tuple[str, list[Any], Any], ...] = (
    # Group 35A: MemoryFormat, untyped storage metadata, strided/permuted factories & in-place mutators (11)
    ("fire_w14_tensor_to_memory_format", [_U, _I], _U),
    ("fire_w14_tensor_is_contiguous_format", [_U, _I], _I),
    ("fire_w14_tensor_untyped_storage_info_json", [_U], _P),
    ("fire_w14_empty_strided", [_PZ, _PZ, _Z, _I, _I], _U),
    ("fire_w14_new_empty_strided", [_U, _PZ, _PZ, _Z, _I, _I], _U),
    ("fire_w14_empty_permuted", [_PZ, _PZ, _Z, _I, _I], _U),
    ("fire_w14_tensor_as_strided_inplace", [_U, _PZ, _PZ, _Z, _Z], _I),
    ("fire_w14_tensor_as_strided_scatter", [_U, _U, _PZ, _PZ, _Z, _Z], _U),
    ("fire_w14_tensor_resize_inplace", [_U, _PZ, _Z], _I),
    ("fire_w14_tensor_resize_as_inplace", [_U, _U], _I),
    ("fire_w14_tensor_set_storage_inplace", [_U, _U, _Z, _PZ, _PZ, _Z], _I),
    # Group 35B: FlexBlockMask & FlexAttention (8)
    ("fire_w14_flex_block_mask_from_tensor", [_U, _Z, _Z, _Z, _Z], _U),
    ("fire_w14_flex_block_mask_causal", [_Z, _Z, _Z, _Z, _Z, _Z, _I], _U),
    ("fire_w14_flex_block_mask_sliding_window", [_Z, _Z, _Z, _Z, _Z, _Z, _Z, _I], _U),
    ("fire_w14_flex_block_mask_document", [_U, _I, _Z, _Z], _U),
    ("fire_w14_flex_block_mask_info_json", [_U], _P),
    ("fire_w14_flex_block_mask_to_tensor", [_U], _U),
    ("fire_w14_flex_block_mask_free", [_U], _I),
    ("fire_w14_flex_attention", [_U, _U, _U, _I, _I, _D, _D, _I, _I, _U, _U, _U, _U, _I, _PU], _U),
    # Group 35B: SobolEngine (8)
    ("fire_w14_sobol_new", [_Z, _I, _I, _U], _U),
    ("fire_w14_sobol_draw", [_U, _Z, _I, _I], _U),
    ("fire_w14_sobol_draw_base2", [_U, _U32, _I, _I], _U),
    ("fire_w14_sobol_fast_forward", [_U, _Z], _I),
    ("fire_w14_sobol_reset", [_U], _I),
    ("fire_w14_sobol_dimension", [_U], _I64),
    ("fire_w14_sobol_num_generated", [_U], _I64),
    ("fire_w14_sobol_free", [_U], _I),
    # Group 35B: ConvTBC, FractionalMaxPool2d/3d, RReLU, Threshold, Binomial, Poisson (7)
    ("fire_w14_conv_tbc", [_U, _U, _U, _Z], _U),
    ("fire_w14_fractional_max_pool2d_with_indices", [_U, _Z, _Z, _Z, _Z, _U, _PU], _U),
    ("fire_w14_fractional_max_pool3d_with_indices", [_U, _Z, _Z, _Z, _Z, _Z, _Z, _U, _PU], _U),
    ("fire_w14_rrelu", [_U, _D, _D, _I, _I, _U], _U),
    ("fire_w14_threshold", [_U, _D, _D], _U),
    ("fire_w14_binomial", [_U, _U, _I, _U], _U),
    ("fire_w14_poisson", [_U, _I, _U], _U),
    # Group 36: Sparse BSR, BSC, CSR sampled_addmm & 2:4 Semi-Structured (20)
    ("fire_w14_sparse_bsr_from_dense", [_U, _Z, _Z], _U),
    ("fire_w14_sparse_bsr_new", [_U, _U, _U, _Z, _Z], _U),
    ("fire_w14_sparse_bsr_to_dense", [_U], _U),
    ("fire_w14_sparse_bsr_parts", [_U, _PU, _PU, _PU, _PZ, _PZ, _PZ, _PZ], _I),
    ("fire_w14_sparse_bsr_mm", [_U, _U], _U),
    ("fire_w14_sparse_bsr_addmm", [_U, _U, _U, _D, _D], _U),
    ("fire_w14_sparse_bsr_free", [_U], _I),
    ("fire_w14_sparse_bsc_from_dense", [_U, _Z, _Z], _U),
    ("fire_w14_sparse_bsc_new", [_U, _U, _U, _Z, _Z], _U),
    ("fire_w14_sparse_bsc_to_dense", [_U], _U),
    ("fire_w14_sparse_bsc_parts", [_U, _PU, _PU, _PU, _PZ, _PZ, _PZ, _PZ], _I),
    ("fire_w14_sparse_bsc_mm", [_U, _U], _U),
    ("fire_w14_sparse_bsc_free", [_U], _I),
    ("fire_w14_sparse_sampled_addmm", [_U, _U, _U, _D, _D], _U),
    ("fire_w14_sparse_semi_from_dense", [_U, _I], _U),
    ("fire_w14_sparse_semi_to_dense", [_U], _U),
    ("fire_w14_sparse_semi_parts", [_U, _PU, _PU, _PZ, _PZ], _I),
    ("fire_w14_sparse_semi_mm", [_U, _U], _U),
    ("fire_w14_sparse_semi_linear", [_U, _U, _U], _U),
    ("fire_w14_sparse_semi_free", [_U], _I),
    # Fused transformer v2 & FP8 primitives (7)
    ("fire_softcap15_cross_entropy", [_U, _U, _I64, _I, _F], _U),
    ("fire_embedding_cast", [_U, _U, _I], _U),
    ("fire_qkv_linear_fp32_grad", [_U, _U, _U, _U, _PU, _PU], _U),
    ("fire_qk_rope_rms_norm", [_U, _U, _U, _U, _F, _F, _F, _I, _PU], _U),
    ("fire_fp8_quantize", [_U, _I, _I, _PU], _U),
    ("fire_fp8_linear", [_U, _U, _U, _I], _U),
    ("fire_fp8_qkv_linear", [_U, _U, _U, _U, _PU, _PU], _U),
)

_DECODE_SPECS: tuple[tuple[str, list[Any], Any], ...] = (
    ("fire_qk_rope_rms_norm_pos", [_U, _U, _U, _U, _U, _F, _F, _F, _I, _PU], _U),
    ("fire_flash_attn_with_kvcache", [_U, _U, _U, _U, _U, _U, _I, _I64, _I, _F], _U),
)

WAVE14_ATTN_SYMBOLS: tuple[str, ...] = tuple(name for name, _, _ in (*_SPECS, *_DECODE_SPECS))


def configure_wave14_attn(lib: CDLL) -> None:
    """Configures ctypes argtypes/restype for Wave 14 attention/sparse, fused v2, and KV-decode symbols."""
    for name, argtypes, restype in _SPECS:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    for name, argtypes, restype in _DECODE_SPECS:
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype


__all__ = ["WAVE14_ATTN_SYMBOLS", "configure_wave14_attn"]
