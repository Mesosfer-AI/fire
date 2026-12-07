#![forbid(unsafe_code)]
//! Wave 13 OpenCL 1.2/3.0 native zero-fallback iGPU C kernels for grouped GEMM / MoE
//! (`grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`), N-D Kronecker product (`kron`),
//! `renorm` + `renorm_backward`, `hardshrink` + `hardshrink_backward`, and race-free gather-based
//! `unfold1d_view_backward`.
//!
//! Default kernels strictly use 32-bit `float` and 32/64-bit integer arithmetic with 64-bit
//! `ulong` element indexing, zero VLAs, and zero recursion. Optional `F64`/`Complex128` kernels
//! are isolated behind `#pragma OPENCL EXTENSION cl_khr_fp64 : enable` and only compiled when
//! `IgpuContext::supports_fp64()` is `true`.

use fire_types::{DType, FireError, FireResult};

use crate::igpu::kernels::{dtype_conv_header_str, float_or_fp8_dtype_code};

// ============================================================================
// Unified Dtype Codes for Wave 13 OpenCL Kernels
// ============================================================================

/// Maps any of Fire's 17 dtypes to a stable Wave 13 OpenCL kernel code:
/// - `0=F32, 1=F16, 2=BF16, 8=F8E4M3Fn, 9=F8E5M2` (matching `dtype_conv_header_str!()`)
/// - `3=I32, 4=I8, 5=U8, 6=Bool, 7=I64, 10=I16, 11=U16, 12=U32, 13=U64`
/// - `14=Complex64, 15=F64, 16=Complex128`
#[inline]
pub(crate) fn longtail_dtype_code(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::I32 => 3,
        DType::I8 => 4,
        DType::U8 => 5,
        DType::Bool => 6,
        DType::I64 => 7,
        DType::F8E4M3Fn => 8,
        DType::F8E5M2 => 9,
        DType::I16 => 10,
        DType::U16 => 11,
        DType::U32 => 12,
        DType::U64 => 13,
        DType::Complex64 => 14,
        DType::F64 => 15,
        DType::Complex128 => 16,
    }
}

/// Validates that `dtype` is a non-FP64 OpenCL iGPU float/FP8 dtype (`F32`, `F16`, `BF16`,
/// `F8E4M3Fn`, `F8E5M2`) and returns its `load_elem`/`store_elem` code.
#[inline]
pub(crate) fn longtail_float_or_fp8_code(dtype: DType) -> FireResult<i32> {
    float_or_fp8_dtype_code(dtype)
}

/// Validates that `dtype` is supported natively by the Wave 13 `unfold1d_view_backward` kernel.
#[inline]
pub(crate) fn longtail_unfold_dtype_code(dtype: DType, supports_fp64: bool) -> FireResult<i32> {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
            float_or_fp8_dtype_code(dtype)
        }
        DType::Complex64 => Ok(14),
        DType::F64 if supports_fp64 => Ok(15),
        DType::Complex128 if supports_fp64 => Ok(16),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU unfold1d_view_backward does not natively support dtype {other}"
        ))),
    }
}

// ============================================================================
// 1. Grouped GEMM / MoE (`validate_offs_i32`, `grouped_mm_fwd`, Backward)
// ============================================================================

/// On-device `offs` validator checking non-negativity (bit 0), monotonic non-decreasing order
/// (bit 1), and upper bound `<= total_dim` (bit 2) via lock-free `atomic_or`.
pub(crate) const VALIDATE_OFFS_SRC: &str = r#"
__kernel void validate_offs_i32(
    const __global int* offs,
    volatile __global uint* err_flag,
    const uint offs_off,
    const uint offs_stride,
    const uint num_groups,
    const uint total_dim
) {
    uint gid = get_global_id(0);
    if (gid >= num_groups) return;
    int cur = offs[(ulong)offs_off + (ulong)gid * (ulong)offs_stride];
    if (cur < 0) {
        atomic_or(err_flag, 1u);
        return;
    }
    if ((uint)cur > total_dim) {
        atomic_or(err_flag, 4u);
    }
    if (gid > 0u) {
        int prev = offs[(ulong)offs_off + (ulong)(gid - 1u) * (ulong)offs_stride];
        if (cur < prev) {
            atomic_or(err_flag, 2u);
        }
    }
}
"#;

/// Unified zero-race Grouped GEMM forward + backward kernels covering all 4 modes:
/// - `0 = Batched3d3d { g, m, k, n }`
/// - `1 = Ragged2d3d  { total_m, g, k, n }`
/// - `2 = Ragged3d2d  { g, m, k, total_n }`
/// - `3 = Ragged2d2d  { m, total_k, g, n }`
///
/// Supports arbitrary strided 2D/3D inputs, optional `offs` (with trailing indices `>= offs[G-1]`
/// zeroed to match CPU), optional per-tensor/per-group/per-axis `scale_a` & `scale_b`, optional
/// broadcast `bias`, and F32/F16/BF16/F8E4M3Fn/F8E5M2 storage via `load_elem`/`store_elem`.
///
/// Forward `meta` layout (33 `uint` entries):
/// `[0] mode_code`, `[1] out_numel`, `[2] dim_g`, `[3] dim_m`, `[4] dim_k`, `[5] dim_n`,
/// `[6..10] a_off, a_s0, a_s1, a_s2`,
/// `[10..14] b_off, b_s0, b_s1, b_s2`,
/// `[14..16] offs_off, offs_stride`,
/// `[16..23] has_scales, sa_off, sa_gs, sa_as, sb_off, sb_gs, sb_as`,
/// `[23..27] has_bias, bias_off, bias_gs, bias_cs`,
/// `[27..33] a_code, b_code, sa_code, sb_code, bias_code, out_code`.
///
/// Backward `meta` layout (24 `uint` entries):
/// `[0] mode_code`, `[1] out_numel`, `[2] dim_g`, `[3] dim_m`, `[4] dim_k`, `[5] dim_n`,
/// `[6..10] go_off, go_s0, go_s1, go_s2`,
/// `[10..14] a_off, a_s0, a_s1, a_s2`,
/// `[14..18] b_off, b_s0, b_s1, b_s2`,
/// `[18..20] offs_off, offs_stride`,
/// `[20..24] go_code, a_code, b_code, dst_code`.
pub(crate) const GROUPED_MM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline uint gmm_load_off(
    const __global int* offs,
    uint offs_off,
    uint offs_stride,
    uint idx
) {
    return (uint)offs[(ulong)offs_off + (ulong)idx * (ulong)offs_stride];
}

// Upper-bound binary search: returns smallest group index b in [0, num_groups) with
// offs[b] > pos, or num_groups when pos >= offs[num_groups - 1] (or num_groups == 0).
static inline uint gmm_find_group(
    const __global int* offs,
    uint offs_off,
    uint offs_stride,
    uint num_groups,
    uint pos
) {
    uint lo = 0u;
    uint hi = num_groups;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        uint end_val = gmm_load_off(offs, offs_off, offs_stride, mid);
        if (end_val <= pos) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__kernel void grouped_mm_fwd(
    const __global uchar* mat_a,
    const __global uchar* mat_b,
    const __global int* offs,
    const __global uchar* scale_a,
    const __global uchar* scale_b,
    const __global uchar* bias,
    __global uchar* out,
    const __global uint* meta
) {
    uint gid = get_global_id(0);
    uint out_numel = meta[1];
    if (gid >= out_numel) return;

    uint mode_code   = meta[0];
    uint dim_g       = meta[2];
    uint dim_m       = meta[3];
    uint dim_k       = meta[4];
    uint dim_n       = meta[5];
    uint a_off       = meta[6];
    uint a_s0        = meta[7];
    uint a_s1        = meta[8];
    uint a_s2        = meta[9];
    uint b_off       = meta[10];
    uint b_s0        = meta[11];
    uint b_s1        = meta[12];
    uint b_s2        = meta[13];
    uint offs_off    = meta[14];
    uint offs_stride = meta[15];
    uint has_scales  = meta[16];
    uint sa_off      = meta[17];
    uint sa_gs       = meta[18];
    uint sa_as       = meta[19];
    uint sb_off      = meta[20];
    uint sb_gs       = meta[21];
    uint sb_as       = meta[22];
    uint has_bias    = meta[23];
    uint bias_off    = meta[24];
    uint bias_gs     = meta[25];
    uint bias_cs     = meta[26];
    int a_code       = (int)meta[27];
    int b_code       = (int)meta[28];
    int sa_code      = (int)meta[29];
    int sb_code      = (int)meta[30];
    int bias_code    = (int)meta[31];
    int out_code     = (int)meta[32];

    uint b = 0u;
    uint r = 0u;
    uint c = 0u;
    uint p_start = 0u;
    uint p_end = dim_k;
    ulong a_base = (ulong)a_off;
    ulong a_ps = 0UL;
    ulong b_base = (ulong)b_off;
    ulong b_ps = 0UL;

    if (mode_code == 0u) {
        // Batched3d3d: out[g, m, n]
        c = gid % dim_n;
        uint tmp = gid / dim_n;
        r = tmp % dim_m;
        b = tmp / dim_m;
        a_base += (ulong)b * (ulong)a_s0 + (ulong)r * (ulong)a_s1;
        a_ps = (ulong)a_s2;
        b_base += (ulong)b * (ulong)b_s0 + (ulong)c * (ulong)b_s2;
        b_ps = (ulong)b_s1;
    } else if (mode_code == 1u) {
        // Ragged2d3d: out[total_m, n], A[total_m, k], B[g, k, n]
        c = gid % dim_n;
        r = gid / dim_n;
        b = gmm_find_group(offs, offs_off, offs_stride, dim_g, r);
        if (b >= dim_g) {
            store_elem(out, (ulong)gid, out_code, 0.0f);
            return;
        }
        a_base += (ulong)r * (ulong)a_s0;
        a_ps = (ulong)a_s1;
        b_base += (ulong)b * (ulong)b_s0 + (ulong)c * (ulong)b_s2;
        b_ps = (ulong)b_s1;
    } else if (mode_code == 2u) {
        // Ragged3d2d: out[m, total_n], A[g, m, k], B[k, total_n]
        c = gid % dim_n;
        r = gid / dim_n;
        b = gmm_find_group(offs, offs_off, offs_stride, dim_g, c);
        if (b >= dim_g) {
            store_elem(out, (ulong)gid, out_code, 0.0f);
            return;
        }
        a_base += (ulong)b * (ulong)a_s0 + (ulong)r * (ulong)a_s1;
        a_ps = (ulong)a_s2;
        b_base += (ulong)c * (ulong)b_s1;
        b_ps = (ulong)b_s0;
    } else {
        // Ragged2d2d: out[g, m, n], A[m, total_k], B[total_k, n]
        c = gid % dim_n;
        uint tmp = gid / dim_n;
        r = tmp % dim_m;
        b = tmp / dim_m;
        p_start = (b == 0u) ? 0u : gmm_load_off(offs, offs_off, offs_stride, b - 1u);
        p_end = gmm_load_off(offs, offs_off, offs_stride, b);
        a_base += (ulong)r * (ulong)a_s0;
        a_ps = (ulong)a_s1;
        b_base += (ulong)c * (ulong)b_s1;
        b_ps = (ulong)b_s0;
    }

    float acc = 0.0f;
    for (uint p = p_start; p < p_end; ++p) {
        float va = load_elem(mat_a, a_base + (ulong)p * a_ps, a_code);
        float vb = load_elem(mat_b, b_base + (ulong)p * b_ps, b_code);
        acc = fma(va, vb, acc);
    }

    if (has_scales != 0u) {
        ulong sa_idx = (ulong)sa_off + (ulong)b * (ulong)sa_gs + (ulong)r * (ulong)sa_as;
        ulong sb_idx = (ulong)sb_off + (ulong)b * (ulong)sb_gs + (ulong)c * (ulong)sb_as;
        float sa = load_elem(scale_a, sa_idx, sa_code);
        float sb = load_elem(scale_b, sb_idx, sb_code);
        acc *= (sa * sb);
    }

    if (has_bias != 0u) {
        ulong bias_idx = (ulong)bias_off + (ulong)b * (ulong)bias_gs + (ulong)c * (ulong)bias_cs;
        acc += load_elem(bias, bias_idx, bias_code);
    }

    store_elem(out, (ulong)gid, out_code, acc);
}

__kernel void grouped_mm_bwd_da(
    const __global uchar* grad_out,
    const __global uchar* mat_b,
    const __global int* offs,
    __global uchar* da_out,
    const __global uint* meta
) {
    uint gid = get_global_id(0);
    uint out_numel = meta[1];
    if (gid >= out_numel) return;

    uint mode_code   = meta[0];
    uint dim_g       = meta[2];
    uint dim_m       = meta[3];
    uint dim_k       = meta[4];
    uint dim_n       = meta[5];
    uint go_off      = meta[6];
    uint go_s0       = meta[7];
    uint go_s1       = meta[8];
    uint go_s2       = meta[9];
    uint b_off       = meta[14];
    uint b_s0        = meta[15];
    uint b_s1        = meta[16];
    uint b_s2        = meta[17];
    uint offs_off    = meta[18];
    uint offs_stride = meta[19];
    int go_code      = (int)meta[20];
    int b_code       = (int)meta[22];
    int dst_code     = (int)meta[23];

    uint c_start = 0u;
    uint c_end = dim_n;
    ulong go_base = (ulong)go_off;
    ulong go_cs = 0UL;
    ulong b_base = (ulong)b_off;
    ulong b_cs = 0UL;

    if (mode_code == 0u) {
        // Batched3d3d: dA[g, m, k], grad_out[g, m, n], B[g, k, n]
        uint p = gid % dim_k;
        uint tmp = gid / dim_k;
        uint r = tmp % dim_m;
        uint b = tmp / dim_m;
        go_base += (ulong)b * (ulong)go_s0 + (ulong)r * (ulong)go_s1;
        go_cs = (ulong)go_s2;
        b_base += (ulong)b * (ulong)b_s0 + (ulong)p * (ulong)b_s1;
        b_cs = (ulong)b_s2;
    } else if (mode_code == 1u) {
        // Ragged2d3d: dA[total_m, k], grad_out[total_m, n], B[g, k, n]
        uint p = gid % dim_k;
        uint r = gid / dim_k;
        uint b = gmm_find_group(offs, offs_off, offs_stride, dim_g, r);
        if (b >= dim_g) {
            store_elem(da_out, (ulong)gid, dst_code, 0.0f);
            return;
        }
        go_base += (ulong)r * (ulong)go_s0;
        go_cs = (ulong)go_s1;
        b_base += (ulong)b * (ulong)b_s0 + (ulong)p * (ulong)b_s1;
        b_cs = (ulong)b_s2;
    } else if (mode_code == 2u) {
        // Ragged3d2d: dA[g, m, k], grad_out[m, total_n], B[k, total_n]
        uint p = gid % dim_k;
        uint tmp = gid / dim_k;
        uint r = tmp % dim_m;
        uint b = tmp / dim_m;
        c_start = (b == 0u) ? 0u : gmm_load_off(offs, offs_off, offs_stride, b - 1u);
        c_end = gmm_load_off(offs, offs_off, offs_stride, b);
        go_base += (ulong)r * (ulong)go_s0;
        go_cs = (ulong)go_s1;
        b_base += (ulong)p * (ulong)b_s0;
        b_cs = (ulong)b_s1;
    } else {
        // Ragged2d2d: dA[m, total_k], grad_out[g, m, n], B[total_k, n]
        uint p = gid % dim_k;
        uint r = gid / dim_k;
        uint b = gmm_find_group(offs, offs_off, offs_stride, dim_g, p);
        if (b >= dim_g) {
            store_elem(da_out, (ulong)gid, dst_code, 0.0f);
            return;
        }
        go_base += (ulong)b * (ulong)go_s0 + (ulong)r * (ulong)go_s1;
        go_cs = (ulong)go_s2;
        b_base += (ulong)p * (ulong)b_s0;
        b_cs = (ulong)b_s1;
    }

    float acc = 0.0f;
    for (uint c = c_start; c < c_end; ++c) {
        float vg = load_elem(grad_out, go_base + (ulong)c * go_cs, go_code);
        float vb = load_elem(mat_b, b_base + (ulong)c * b_cs, b_code);
        acc = fma(vg, vb, acc);
    }
    store_elem(da_out, (ulong)gid, dst_code, acc);
}

__kernel void grouped_mm_bwd_db(
    const __global uchar* grad_out,
    const __global uchar* mat_a,
    const __global int* offs,
    __global uchar* db_out,
    const __global uint* meta
) {
    uint gid = get_global_id(0);
    uint out_numel = meta[1];
    if (gid >= out_numel) return;

    uint mode_code   = meta[0];
    uint dim_g       = meta[2];
    uint dim_m       = meta[3];
    uint dim_k       = meta[4];
    uint dim_n       = meta[5];
    uint go_off      = meta[6];
    uint go_s0       = meta[7];
    uint go_s1       = meta[8];
    uint go_s2       = meta[9];
    uint a_off       = meta[10];
    uint a_s0        = meta[11];
    uint a_s1        = meta[12];
    uint a_s2        = meta[13];
    uint offs_off    = meta[18];
    uint offs_stride = meta[19];
    int go_code      = (int)meta[20];
    int a_code       = (int)meta[21];
    int dst_code     = (int)meta[23];

    uint r_start = 0u;
    uint r_end = dim_m;
    ulong a_base = (ulong)a_off;
    ulong a_rs = 0UL;
    ulong go_base = (ulong)go_off;
    ulong go_rs = 0UL;

    if (mode_code == 0u) {
        // Batched3d3d: dB[g, k, n], A[g, m, k], grad_out[g, m, n]
        uint c = gid % dim_n;
        uint tmp = gid / dim_n;
        uint p = tmp % dim_k;
        uint b = tmp / dim_k;
        a_base += (ulong)b * (ulong)a_s0 + (ulong)p * (ulong)a_s2;
        a_rs = (ulong)a_s1;
        go_base += (ulong)b * (ulong)go_s0 + (ulong)c * (ulong)go_s2;
        go_rs = (ulong)go_s1;
    } else if (mode_code == 1u) {
        // Ragged2d3d: dB[g, k, n], A[total_m, k], grad_out[total_m, n]
        uint c = gid % dim_n;
        uint tmp = gid / dim_n;
        uint p = tmp % dim_k;
        uint b = tmp / dim_k;
        r_start = (b == 0u) ? 0u : gmm_load_off(offs, offs_off, offs_stride, b - 1u);
        r_end = gmm_load_off(offs, offs_off, offs_stride, b);
        a_base += (ulong)p * (ulong)a_s1;
        a_rs = (ulong)a_s0;
        go_base += (ulong)c * (ulong)go_s1;
        go_rs = (ulong)go_s0;
    } else if (mode_code == 2u) {
        // Ragged3d2d: dB[k, total_n], A[g, m, k], grad_out[m, total_n]
        uint c = gid % dim_n;
        uint p = gid / dim_n;
        uint b = gmm_find_group(offs, offs_off, offs_stride, dim_g, c);
        if (b >= dim_g) {
            store_elem(db_out, (ulong)gid, dst_code, 0.0f);
            return;
        }
        a_base += (ulong)b * (ulong)a_s0 + (ulong)p * (ulong)a_s2;
        a_rs = (ulong)a_s1;
        go_base += (ulong)c * (ulong)go_s1;
        go_rs = (ulong)go_s0;
    } else {
        // Ragged2d2d: dB[total_k, n], A[m, total_k], grad_out[g, m, n]
        uint c = gid % dim_n;
        uint p = gid / dim_n;
        uint b = gmm_find_group(offs, offs_off, offs_stride, dim_g, p);
        if (b >= dim_g) {
            store_elem(db_out, (ulong)gid, dst_code, 0.0f);
            return;
        }
        a_base += (ulong)p * (ulong)a_s1;
        a_rs = (ulong)a_s0;
        go_base += (ulong)b * (ulong)go_s0 + (ulong)c * (ulong)go_s2;
        go_rs = (ulong)go_s1;
    }

    float acc = 0.0f;
    for (uint r = r_start; r < r_end; ++r) {
        float va = load_elem(mat_a, a_base + (ulong)r * a_rs, a_code);
        float vg = load_elem(grad_out, go_base + (ulong)r * go_rs, go_code);
        acc = fma(va, vg, acc);
    }
    store_elem(db_out, (ulong)gid, dst_code, acc);
}

__kernel void grouped_mm_bwd_dbias(
    const __global uchar* grad_out,
    const __global int* offs,
    __global uchar* dbias_out,
    const __global uint* meta
) {
    uint gid = get_global_id(0);
    uint out_numel = meta[1];
    if (gid >= out_numel) return;

    uint mode_code   = meta[0];
    uint dim_g       = meta[2];
    uint dim_m       = meta[3];
    uint dim_n       = meta[5];
    uint go_off      = meta[6];
    uint go_s0       = meta[7];
    uint go_s1       = meta[8];
    uint go_s2       = meta[9];
    uint offs_off    = meta[18];
    uint offs_stride = meta[19];
    int go_code      = (int)meta[20];
    int dst_code     = (int)meta[23];

    uint r_start = 0u;
    uint r_end = dim_m;
    ulong go_base = (ulong)go_off;
    ulong go_rs = 0UL;

    if (mode_code == 0u || mode_code == 3u) {
        // Batched3d3d / Ragged2d2d: dbias[g, n], grad_out[g, m, n]
        uint c = gid % dim_n;
        uint b = gid / dim_n;
        go_base += (ulong)b * (ulong)go_s0 + (ulong)c * (ulong)go_s2;
        go_rs = (ulong)go_s1;
    } else if (mode_code == 1u) {
        // Ragged2d3d: dbias[g, n], grad_out[total_m, n]
        uint c = gid % dim_n;
        uint b = gid / dim_n;
        r_start = (b == 0u) ? 0u : gmm_load_off(offs, offs_off, offs_stride, b - 1u);
        r_end = gmm_load_off(offs, offs_off, offs_stride, b);
        go_base += (ulong)c * (ulong)go_s1;
        go_rs = (ulong)go_s0;
    } else {
        // Ragged3d2d: dbias[total_n], grad_out[m, total_n]
        uint c = gid;
        uint b = gmm_find_group(offs, offs_off, offs_stride, dim_g, c);
        if (b >= dim_g) {
            store_elem(dbias_out, (ulong)gid, dst_code, 0.0f);
            return;
        }
        go_base += (ulong)c * (ulong)go_s1;
        go_rs = (ulong)go_s0;
    }

    float acc = 0.0f;
    for (uint r = r_start; r < r_end; ++r) {
        acc += load_elem(grad_out, go_base + (ulong)r * go_rs, go_code);
    }
    store_elem(dbias_out, (ulong)gid, dst_code, acc);
}
"#
);

// ============================================================================
// 2. N-D Kronecker Product (`kron_any` for 15 non-FP64 dtypes, `kron_fp64` optional)
// ============================================================================

/// Portable N-D Kronecker product kernel covering all 15 non-FP64/non-Complex128 dtypes
/// (including mixed input dtypes, 0-D scalars, arbitrary rank via `meta`, `I16`/`U16`/`U32`/`U64`,
/// `Bool`, FP8, and `Complex64`).
///
/// `meta` layout (length `4 * rank` when `rank > 0`):
/// `[0..rank] out_dims`, `[rank..2*rank] padded_b_dims`,
/// `[2*rank..3*rank] padded_a_strides`, `[3*rank..4*rank] padded_b_strides`.
pub(crate) const KRON_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline int kron_is_float_code(int code) {
    return (code == 0 || code == 1 || code == 2 || code == 8 || code == 9) ? 1 : 0;
}

static inline float kron_load_f32(const __global uchar* buf, ulong idx, int code) {
    if (kron_is_float_code(code)) {
        return load_elem(buf, idx, code);
    } else if (code == 3) {
        return (float)(((const __global int*)buf)[idx]);
    } else if (code == 4) {
        return (float)(((const __global char*)buf)[idx]);
    } else if (code == 5) {
        return (float)(buf[idx]);
    } else if (code == 6) {
        return (buf[idx] != (uchar)0u) ? 1.0f : 0.0f;
    } else if (code == 7) {
        return (float)(((const __global long*)buf)[idx]);
    } else if (code == 10) {
        return (float)(((const __global short*)buf)[idx]);
    } else if (code == 11) {
        return (float)(((const __global ushort*)buf)[idx]);
    } else if (code == 12) {
        return (float)(((const __global uint*)buf)[idx]);
    } else {
        return (float)(((const __global ulong*)buf)[idx]);
    }
}

static inline float2 kron_load_c64(const __global uchar* buf, ulong idx, int code) {
    if (code == 14) {
        const __global float* p = (const __global float*)buf;
        return (float2)(p[2UL * idx], p[2UL * idx + 1UL]);
    }
    return (float2)(kron_load_f32(buf, idx, code), 0.0f);
}

// Sign-extends signed integer dtypes and zero-extends unsigned integer / Bool dtypes into ulong
// so modular 64-bit multiplication matches two's-complement wrapping_mul for every integer width.
static inline ulong kron_load_u64(const __global uchar* buf, ulong idx, int code) {
    if (code == 3) {
        return (ulong)(long)(((const __global int*)buf)[idx]);
    } else if (code == 4) {
        return (ulong)(long)(((const __global char*)buf)[idx]);
    } else if (code == 5) {
        return (ulong)(buf[idx]);
    } else if (code == 6) {
        return (buf[idx] != (uchar)0u) ? 1UL : 0UL;
    } else if (code == 7) {
        return (ulong)(((const __global long*)buf)[idx]);
    } else if (code == 10) {
        return (ulong)(long)(((const __global short*)buf)[idx]);
    } else if (code == 11) {
        return (ulong)(((const __global ushort*)buf)[idx]);
    } else if (code == 12) {
        return (ulong)(((const __global uint*)buf)[idx]);
    } else {
        return ((const __global ulong*)buf)[idx];
    }
}

static inline void kron_store_u64(__global uchar* buf, ulong idx, int code, ulong val) {
    if (code == 3) {
        ((__global int*)buf)[idx] = (int)val;
    } else if (code == 4) {
        ((__global char*)buf)[idx] = (char)val;
    } else if (code == 5) {
        buf[idx] = (uchar)val;
    } else if (code == 6) {
        buf[idx] = (val != 0UL) ? (uchar)1u : (uchar)0u;
    } else if (code == 7) {
        ((__global long*)buf)[idx] = (long)val;
    } else if (code == 10) {
        ((__global short*)buf)[idx] = (short)val;
    } else if (code == 11) {
        ((__global ushort*)buf)[idx] = (ushort)val;
    } else if (code == 12) {
        ((__global uint*)buf)[idx] = (uint)val;
    } else {
        ((__global ulong*)buf)[idx] = val;
    }
}

__kernel void kron_any(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const __global uint* meta,
    const uint out_numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const int a_code,
    const int b_code,
    const int out_code
) {
    uint gid = get_global_id(0);
    if (gid >= out_numel) return;

    uint rem = gid;
    ulong a_idx = (ulong)a_off;
    ulong b_idx = (ulong)b_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint od = meta[d];
        uint coord = rem % od;
        rem /= od;
        uint bd = meta[(uint)rank + (uint)d];
        uint a_coord = coord / bd;
        uint b_coord = coord % bd;
        a_idx += (ulong)a_coord * (ulong)meta[2u * rank + (uint)d];
        b_idx += (ulong)b_coord * (ulong)meta[3u * rank + (uint)d];
    }

    if (out_code == 14) {
        float2 va = kron_load_c64(a, a_idx, a_code);
        float2 vb = kron_load_c64(b, b_idx, b_code);
        __global float* dst = (__global float*)out;
        dst[2UL * (ulong)gid]       = va.x * vb.x - va.y * vb.y;
        dst[2UL * (ulong)gid + 1UL] = va.x * vb.y + va.y * vb.x;
    } else if (kron_is_float_code(out_code)) {
        float va = kron_load_f32(a, a_idx, a_code);
        float vb = kron_load_f32(b, b_idx, b_code);
        store_elem(out, (ulong)gid, out_code, va * vb);
    } else if (out_code == 6) {
        int va = (kron_load_u64(a, a_idx, a_code) != 0UL) ? 1 : 0;
        int vb = (kron_load_u64(b, b_idx, b_code) != 0UL) ? 1 : 0;
        out[(ulong)gid] = (va != 0 && vb != 0) ? (uchar)1u : (uchar)0u;
    } else {
        ulong va = kron_load_u64(a, a_idx, a_code);
        ulong vb = kron_load_u64(b, b_idx, b_code);
        kron_store_u64(out, (ulong)gid, out_code, va * vb);
    }
}
"#
);

/// Optional FP64/Complex128 Kronecker product kernel compiled ONLY when `supports_fp64()` is `true`.
pub(crate) const KRON_FP64_SRC: &str = concat!(
    "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n",
    dtype_conv_header_str!(),
    r#"
static inline int kron64_is_f32_family(int code) {
    return (code == 0 || code == 1 || code == 2 || code == 8 || code == 9) ? 1 : 0;
}

static inline double kron64_load_f64(const __global uchar* buf, ulong idx, int code) {
    if (code == 15) {
        return ((const __global double*)buf)[idx];
    } else if (kron64_is_f32_family(code)) {
        return (double)load_elem(buf, idx, code);
    } else if (code == 3) {
        return (double)(((const __global int*)buf)[idx]);
    } else if (code == 4) {
        return (double)(((const __global char*)buf)[idx]);
    } else if (code == 5) {
        return (double)(buf[idx]);
    } else if (code == 6) {
        return (buf[idx] != (uchar)0u) ? 1.0 : 0.0;
    } else if (code == 7) {
        return (double)(((const __global long*)buf)[idx]);
    } else if (code == 10) {
        return (double)(((const __global short*)buf)[idx]);
    } else if (code == 11) {
        return (double)(((const __global ushort*)buf)[idx]);
    } else if (code == 12) {
        return (double)(((const __global uint*)buf)[idx]);
    } else {
        return (double)(((const __global ulong*)buf)[idx]);
    }
}

static inline double2 kron64_load_c128(const __global uchar* buf, ulong idx, int code) {
    if (code == 16) {
        const __global double* p = (const __global double*)buf;
        return (double2)(p[2UL * idx], p[2UL * idx + 1UL]);
    } else if (code == 14) {
        const __global float* p = (const __global float*)buf;
        return (double2)((double)p[2UL * idx], (double)p[2UL * idx + 1UL]);
    }
    return (double2)(kron64_load_f64(buf, idx, code), 0.0);
}

__kernel void kron_fp64(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const __global uint* meta,
    const uint out_numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const int a_code,
    const int b_code,
    const int out_code
) {
    uint gid = get_global_id(0);
    if (gid >= out_numel) return;

    uint rem = gid;
    ulong a_idx = (ulong)a_off;
    ulong b_idx = (ulong)b_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint od = meta[d];
        uint coord = rem % od;
        rem /= od;
        uint bd = meta[(uint)rank + (uint)d];
        uint a_coord = coord / bd;
        uint b_coord = coord % bd;
        a_idx += (ulong)a_coord * (ulong)meta[2u * rank + (uint)d];
        b_idx += (ulong)b_coord * (ulong)meta[3u * rank + (uint)d];
    }

    if (out_code == 16) {
        double2 va = kron64_load_c128(a, a_idx, a_code);
        double2 vb = kron64_load_c128(b, b_idx, b_code);
        __global double* dst = (__global double*)out;
        dst[2UL * (ulong)gid]       = va.x * vb.x - va.y * vb.y;
        dst[2UL * (ulong)gid + 1UL] = va.x * vb.y + va.y * vb.x;
    } else if (out_code == 14) {
        double2 va = kron64_load_c128(a, a_idx, a_code);
        double2 vb = kron64_load_c128(b, b_idx, b_code);
        __global float* dst = (__global float*)out;
        dst[2UL * (ulong)gid]       = (float)(va.x * vb.x - va.y * vb.y);
        dst[2UL * (ulong)gid + 1UL] = (float)(va.x * vb.y + va.y * vb.x);
    } else if (out_code == 15) {
        double va = kron64_load_f64(a, a_idx, a_code);
        double vb = kron64_load_f64(b, b_idx, b_code);
        ((__global double*)out)[(ulong)gid] = va * vb;
    } else {
        double va = kron64_load_f64(a, a_idx, a_code);
        double vb = kron64_load_f64(b, b_idx, b_code);
        store_elem(out, (ulong)gid, out_code, (float)(va * vb));
    }
}
"#
);

// ============================================================================
// 3. `renorm` & `renorm_backward` (Two-Pass Work-Group Reduced, Zero Races)
// ============================================================================

/// Work-group-parallel two-pass `renorm` and `renorm_backward` kernels (`eps = 1e-7f`)
/// matching PyTorch / CPU parity for `p_mode`:
/// `1u` (`p == 1`), `2u` (`p == 2`), `3u` (`p == +inf`), `4u` (general finite `p > 0`).
pub(crate) const RENORM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define RENORM_WG 64
#define RENORM_EPS 1.0e-7f

static inline float renorm_sign_f32(float v) {
    if (isnan(v)) return NAN;
    if (v > 0.0f) return 1.0f;
    if (v < 0.0f) return -1.0f;
    return 0.0f;
}

__kernel void renorm_slice_scale(
    const __global uchar* x,
    __global float* scales,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint p_mode,
    const float p_val,
    const float maxnorm,
    const int dtype_code
) {
    uint slice_i = get_group_id(0);
    if (slice_i >= axis_len) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    ulong slice_elems = (ulong)outer * (ulong)inner;

    __local float l_val[RENORM_WG];
    __local uint l_flag[RENORM_WG];

    float max_abs = 0.0f;
    uint has_nan = 0u;
    for (ulong idx = (ulong)lid; idx < slice_elems; idx += (ulong)lsize) {
        ulong o = idx / (ulong)inner;
        ulong k = idx % (ulong)inner;
        ulong flat = (o * (ulong)axis_len + (ulong)slice_i) * (ulong)inner + k;
        float v = load_elem(x, (ulong)x_off + flat, dtype_code);
        if (isnan(v)) {
            has_nan = 1u;
        } else {
            float a = fabs(v);
            if (a > max_abs) max_abs = a;
        }
    }

    l_val[lid] = max_abs;
    l_flag[lid] = has_nan;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            float other = l_val[lid + stride];
            if (other > l_val[lid]) l_val[lid] = other;
            l_flag[lid] |= l_flag[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float slice_max = l_val[0];
    uint slice_nan = l_flag[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float norm;
    if (slice_nan != 0u) {
        norm = NAN;
    } else if (p_mode == 3u || slice_max == 0.0f || isinf(slice_max)) {
        norm = slice_max;
    } else {
        float partial = 0.0f;
        for (ulong idx = (ulong)lid; idx < slice_elems; idx += (ulong)lsize) {
            ulong o = idx / (ulong)inner;
            ulong k = idx % (ulong)inner;
            ulong flat = (o * (ulong)axis_len + (ulong)slice_i) * (ulong)inner + k;
            float a = fabs(load_elem(x, (ulong)x_off + flat, dtype_code));
            if (p_mode == 1u) {
                partial += a;
            } else if (p_mode == 2u) {
                float s = a / slice_max;
                partial = fma(s, s, partial);
            } else {
                float s = a / slice_max;
                partial += (s == 0.0f) ? 0.0f : pow(s, p_val);
            }
        }
        l_val[lid] = partial;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                l_val[lid] += l_val[lid + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float sum_val = l_val[0];
        if (p_mode == 1u) {
            norm = sum_val;
        } else if (p_mode == 2u) {
            norm = slice_max * sqrt(sum_val);
        } else {
            norm = slice_max * pow(sum_val, 1.0f / p_val);
        }
    }

    if (lid == 0u) {
        scales[slice_i] = (norm > maxnorm) ? (maxnorm / (norm + RENORM_EPS)) : 1.0f;
    }
}

__kernel void renorm_apply_fwd(
    const __global uchar* x,
    const __global float* scales,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    uint slice_i = (gid / inner) % axis_len;
    float v = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    store_elem(out, (ulong)gid, dtype_code, v * scales[slice_i]);
}

__kernel void renorm_bwd_stats(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global float* norms,
    __global float* dots,
    __global uint* ties,
    const uint g_off,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint p_mode,
    const float p_val,
    const float maxnorm,
    const int dtype_code
) {
    uint slice_i = get_group_id(0);
    if (slice_i >= axis_len) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    ulong slice_elems = (ulong)outer * (ulong)inner;

    __local float l_val[RENORM_WG];
    __local uint l_flag[RENORM_WG];

    float max_abs = 0.0f;
    uint has_nan = 0u;
    for (ulong idx = (ulong)lid; idx < slice_elems; idx += (ulong)lsize) {
        ulong o = idx / (ulong)inner;
        ulong k = idx % (ulong)inner;
        ulong flat = (o * (ulong)axis_len + (ulong)slice_i) * (ulong)inner + k;
        float v = load_elem(x, (ulong)x_off + flat, dtype_code);
        if (isnan(v)) {
            has_nan = 1u;
        } else {
            float a = fabs(v);
            if (a > max_abs) max_abs = a;
        }
    }

    l_val[lid] = max_abs;
    l_flag[lid] = has_nan;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            float other = l_val[lid + stride];
            if (other > l_val[lid]) l_val[lid] = other;
            l_flag[lid] |= l_flag[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float slice_max = l_val[0];
    uint slice_nan = l_flag[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float norm;
    if (slice_nan != 0u) {
        norm = NAN;
    } else if (p_mode == 3u || slice_max == 0.0f || isinf(slice_max)) {
        norm = slice_max;
    } else {
        float partial = 0.0f;
        for (ulong idx = (ulong)lid; idx < slice_elems; idx += (ulong)lsize) {
            ulong o = idx / (ulong)inner;
            ulong k = idx % (ulong)inner;
            ulong flat = (o * (ulong)axis_len + (ulong)slice_i) * (ulong)inner + k;
            float a = fabs(load_elem(x, (ulong)x_off + flat, dtype_code));
            if (p_mode == 1u) {
                partial += a;
            } else if (p_mode == 2u) {
                float s = a / slice_max;
                partial = fma(s, s, partial);
            } else {
                float s = a / slice_max;
                partial += (s == 0.0f) ? 0.0f : pow(s, p_val);
            }
        }
        l_val[lid] = partial;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                l_val[lid] += l_val[lid + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float sum_val = l_val[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (p_mode == 1u) {
            norm = sum_val;
        } else if (p_mode == 2u) {
            norm = slice_max * sqrt(sum_val);
        } else {
            norm = slice_max * pow(sum_val, 1.0f / p_val);
        }
    }

    if (!isnan(norm) && norm > maxnorm) {
        float dot_part = 0.0f;
        uint tie_part = 0u;
        for (ulong idx = (ulong)lid; idx < slice_elems; idx += (ulong)lsize) {
            ulong o = idx / (ulong)inner;
            ulong k = idx % (ulong)inner;
            ulong flat = (o * (ulong)axis_len + (ulong)slice_i) * (ulong)inner + k;
            float g = load_elem(grad_out, (ulong)g_off + flat, dtype_code);
            float v = load_elem(x, (ulong)x_off + flat, dtype_code);
            dot_part = fma(g, v, dot_part);
            if (p_mode == 3u && (fabs(v) == norm || isnan(v))) {
                tie_part += 1u;
            }
        }
        l_val[lid] = dot_part;
        l_flag[lid] = tie_part;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                l_val[lid] += l_val[lid + stride];
                l_flag[lid] += l_flag[lid + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0u) {
            norms[slice_i] = norm;
            dots[slice_i] = l_val[0];
            ties[slice_i] = l_flag[0];
        }
    } else if (lid == 0u) {
        norms[slice_i] = norm;
        dots[slice_i] = 0.0f;
        ties[slice_i] = 0u;
    }
}

__kernel void renorm_apply_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global float* norms,
    const __global float* dots,
    const __global uint* ties,
    __global uchar* out,
    const uint g_off,
    const uint x_off,
    const uint numel,
    const uint axis_len,
    const uint inner,
    const uint p_mode,
    const float p_val,
    const float maxnorm,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    uint slice_i = (gid / inner) % axis_len;
    float norm = norms[slice_i];
    float g = load_elem(grad_out, (ulong)g_off + (ulong)gid, dtype_code);
    if (isnan(norm) || norm <= maxnorm) {
        store_elem(out, (ulong)gid, dtype_code, g);
        return;
    }
    float v = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    float dot_gx = dots[slice_i];
    float invnorm = 1.0f / (norm + RENORM_EPS);
    float scale = maxnorm * invnorm;

    float nb = 0.0f;
    if (p_mode == 1u) {
        nb = renorm_sign_f32(v) * dot_gx;
    } else if (p_mode == 2u) {
        nb = (norm == 0.0f) ? 0.0f : (dot_gx * (v / norm));
    } else if (p_mode == 3u) {
        uint t = ties[slice_i];
        if ((fabs(v) == norm || isnan(v)) && t > 0u) {
            nb = renorm_sign_f32(v) * (dot_gx / (float)t);
        }
    } else {
        if (v != 0.0f && norm != 0.0f) {
            nb = renorm_sign_f32(v) * pow(fabs(v) / norm, p_val - 1.0f) * dot_gx;
        }
    }
    float dx = scale * (g - invnorm * nb);
    store_elem(out, (ulong)gid, dtype_code, dx);
}
"#
);

// ============================================================================
// 4. `hardshrink` & `hardshrink_backward`
// ============================================================================

/// Elementwise `hardshrink` forward and backward kernels covering F32/F16/BF16/FP8 plus
/// pure-bit IEEE-754 F64 kernels requiring zero `cl_khr_fp64` extension.
pub(crate) const HARDSHRINK_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void hardshrink_fwd(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const float lambd,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float v = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    float res = (v >= -lambd && v <= lambd) ? 0.0f : v;
    store_elem(out, (ulong)gid, dtype_code, res);
}

__kernel void hardshrink_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* out,
    const uint g_off,
    const uint x_off,
    const uint numel,
    const float lambd,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float v = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    float g = load_elem(grad_out, (ulong)g_off + (ulong)gid, dtype_code);
    float res = (v >= -lambd && v <= lambd) ? 0.0f : g;
    store_elem(out, (ulong)gid, dtype_code, res);
}

// Pure-ulong IEEE-754 F64 hardshrink (lambd >= 0 and non-NaN): |v| <= lambd iff
// (bits & 0x7FFFFFFFFFFFFFFFUL) <= lambd_abs_bits (NaN has abs_bits > 0x7FF0000000000000UL,
// so NaN is always preserved cleanly without requiring cl_khr_fp64).
__kernel void hardshrink_f64_bits_fwd(
    const __global ulong* x,
    __global ulong* out,
    const uint x_off,
    const uint numel,
    const ulong lambd_abs_bits
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    ulong bits = x[(ulong)x_off + (ulong)gid];
    ulong abs_bits = bits & 0x7FFFFFFFFFFFFFFFUL;
    out[(ulong)gid] = (abs_bits <= lambd_abs_bits) ? 0UL : bits;
}

__kernel void hardshrink_f64_bits_bwd(
    const __global ulong* grad_out,
    const __global ulong* x,
    __global ulong* out,
    const uint g_off,
    const uint x_off,
    const uint numel,
    const ulong lambd_abs_bits
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    ulong x_bits = x[(ulong)x_off + (ulong)gid];
    ulong abs_bits = x_bits & 0x7FFFFFFFFFFFFFFFUL;
    ulong g_bits = grad_out[(ulong)g_off + (ulong)gid];
    out[(ulong)gid] = (abs_bits <= lambd_abs_bits) ? 0UL : g_bits;
}
"#
);

// ============================================================================
// 5. `unfold1d_view_backward` (Race-Free Gather-by-Input-Index Kernel)
// ============================================================================

/// Race-free, atomic-free gather-by-input-index kernel for `unfold1d_view_backward`.
/// Each work-item owns ONE unique `dx` output element `(o, i, j)` and sums over the
/// contributing windows `w in [w_start, w_end]`, avoiding all overlapping-window write races
/// across `F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, and `Complex64`.
pub(crate) const UNFOLD1D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unfold1d_bwd_gather(
    const __global uchar* grad_out,
    __global uchar* out,
    const uint g_off,
    const uint in_numel,
    const uint in_dim_len,
    const uint inner,
    const uint num_windows,
    const uint win_size,
    const uint step,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= in_numel) return;

    uint j = gid % inner;
    uint tmp = gid / inner;
    uint i = tmp % in_dim_len;
    uint o = tmp / in_dim_len;

    uint w_start = (i >= win_size) ? (((i - win_size) / step) + 1u) : 0u;
    uint w_lim = i / step;
    uint w_end = (w_lim < (num_windows - 1u)) ? w_lim : (num_windows - 1u);

    if (dtype_code == 14) {
        const __global float* g_f32 = (const __global float*)grad_out;
        __global float* dst = (__global float*)out;
        float acc_re = 0.0f;
        float acc_im = 0.0f;
        if (w_start <= w_end) {
            uint count = w_end - w_start + 1u;
            for (uint t = 0u; t < count; ++t) {
                uint w = w_start + t;
                uint k = i - w * step;
                ulong go_idx = (ulong)g_off
                    + (((ulong)o * (ulong)num_windows + (ulong)w) * (ulong)inner + (ulong)j)
                        * (ulong)win_size
                    + (ulong)k;
                acc_re += g_f32[2UL * go_idx];
                acc_im += g_f32[2UL * go_idx + 1UL];
            }
        }
        dst[2UL * (ulong)gid]       = acc_re;
        dst[2UL * (ulong)gid + 1UL] = acc_im;
    } else {
        float acc = 0.0f;
        if (w_start <= w_end) {
            uint count = w_end - w_start + 1u;
            for (uint t = 0u; t < count; ++t) {
                uint w = w_start + t;
                uint k = i - w * step;
                ulong go_idx = (ulong)g_off
                    + (((ulong)o * (ulong)num_windows + (ulong)w) * (ulong)inner + (ulong)j)
                        * (ulong)win_size
                    + (ulong)k;
                acc += load_elem(grad_out, go_idx, dtype_code);
            }
        }
        store_elem(out, (ulong)gid, dtype_code, acc);
    }
}
"#
);

/// Optional FP64/Complex128 gather kernel for `unfold1d_view_backward`, compiled ONLY when
/// `IgpuContext::supports_fp64()` is `true`.
pub(crate) const UNFOLD1D_BWD_FP64_SRC: &str = r#"
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void unfold1d_bwd_gather_fp64(
    const __global uchar* grad_out,
    __global uchar* out,
    const uint g_off,
    const uint in_numel,
    const uint in_dim_len,
    const uint inner,
    const uint num_windows,
    const uint win_size,
    const uint step,
    const int is_complex128
) {
    uint gid = get_global_id(0);
    if (gid >= in_numel) return;

    uint j = gid % inner;
    uint tmp = gid / inner;
    uint i = tmp % in_dim_len;
    uint o = tmp / in_dim_len;

    uint w_start = (i >= win_size) ? (((i - win_size) / step) + 1u) : 0u;
    uint w_lim = i / step;
    uint w_end = (w_lim < (num_windows - 1u)) ? w_lim : (num_windows - 1u);

    const __global double* g_f64 = (const __global double*)grad_out;
    __global double* dst = (__global double*)out;

    if (is_complex128 != 0) {
        double acc_re = 0.0;
        double acc_im = 0.0;
        if (w_start <= w_end) {
            uint count = w_end - w_start + 1u;
            for (uint t = 0u; t < count; ++t) {
                uint w = w_start + t;
                uint k = i - w * step;
                ulong go_idx = (ulong)g_off
                    + (((ulong)o * (ulong)num_windows + (ulong)w) * (ulong)inner + (ulong)j)
                        * (ulong)win_size
                    + (ulong)k;
                acc_re += g_f64[2UL * go_idx];
                acc_im += g_f64[2UL * go_idx + 1UL];
            }
        }
        dst[2UL * (ulong)gid]       = acc_re;
        dst[2UL * (ulong)gid + 1UL] = acc_im;
    } else {
        double acc = 0.0;
        if (w_start <= w_end) {
            uint count = w_end - w_start + 1u;
            for (uint t = 0u; t < count; ++t) {
                uint w = w_start + t;
                uint k = i - w * step;
                ulong go_idx = (ulong)g_off
                    + (((ulong)o * (ulong)num_windows + (ulong)w) * (ulong)inner + (ulong)j)
                        * (ulong)win_size
                    + (ulong)k;
                acc += g_f64[go_idx];
            }
        }
        dst[(ulong)gid] = acc;
    }
}
"#;
