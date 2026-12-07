//! Wave 10 Group 20 native OpenCL 1.2/3.0 iGPU kernels (`cpu_fallback_ops == 0`) for
//! `cdist` (fwd+bwd), `searchsorted`, `histc`, `histogram`, `isin`, `cummax`/`cummin` (fwd+bwd),
//! `logcumsumexp` (fwd+bwd), `CompFloatBinaryOp`, `frexp`, `ldexp`, `CompIntBinaryOp`, and
//! `bitwise_not` across `F32`/`F16`/`BF16` and `I8`/`U8`/`I32`/`I64`/`Bool`.

use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::comp_tensor_ops::{
    checked_out_bytes, ensure_comp_int_dtype, ensure_int_dtype, ensure_int_or_bool_dtype,
    ensure_real_scalar_dtype, f64_to_exact_i64, validate_cdist, validate_cdist_backward,
    validate_cumextremum_backward, validate_dim_or_scalar, validate_histc, validate_histogram,
    validate_logcumsumexp_backward, validate_searchsorted,
};
use crate::cpu::ensure_float_dtype;
use crate::dispatch_comp_tensor::{CompFloatBinaryOp, CompIntBinaryOp};
use crate::igpu::kernels::dtype_conv_header_str;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, pack_u32_8, require_igpu_buf, require_raw_mem, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::TensorView;

// ============================================================================
// Shared Unified Dtype Codes & Portable OpenCL C Preamble (No fp16/fp64 ext)
// ============================================================================

/// Unified OpenCL scalar dtype code matching `load_elem`/`store_elem` (`0..=2`) and
/// integer/bool helpers (`3..=7`, `10..=13`):
/// `0=F32, 1=F16, 2=BF16, 3=I32, 4=I8, 5=U8, 6=Bool, 7=I64, 10=I16, 11=U16, 12=U32, 13=U64`.
#[inline]
pub(crate) fn igpu_scalar_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::I32 => Ok(3),
        DType::I8 => Ok(4),
        DType::U8 => Ok(5),
        DType::Bool => Ok(6),
        DType::I64 => Ok(7),
        DType::I16 => Ok(10),
        DType::U16 => Ok(11),
        DType::U32 => Ok(12),
        DType::U64 => Ok(13),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU kernel requires F32/F16/BF16/I8/U8/I16/U16/I32/U32/I64/U64/Bool, got {other}"
        ))),
    }
}

#[inline]
pub(crate) fn is_igpu_native_scalar(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32
            | DType::F16
            | DType::BF16
            | DType::I8
            | DType::U8
            | DType::I16
            | DType::U16
            | DType::I32
            | DType::U32
            | DType::I64
            | DType::U64
            | DType::Bool
    )
}

macro_rules! comp_tensor_header_str {
    () => {
        concat!(
            dtype_conv_header_str!(),
            r#"
static inline long load_int_i64(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code == 7) {
        return ((const __global long*)buf)[idx];
    } else if (dtype_code == 13) {
        return (long)(((const __global ulong*)buf)[idx]);
    } else if (dtype_code == 3) {
        return (long)(((const __global int*)buf)[idx]);
    } else if (dtype_code == 12) {
        return (long)(ulong)(((const __global uint*)buf)[idx]);
    } else if (dtype_code == 10) {
        return (long)(((const __global short*)buf)[idx]);
    } else if (dtype_code == 11) {
        return (long)(((const __global ushort*)buf)[idx]);
    } else if (dtype_code == 4) {
        return (long)(((const __global char*)buf)[idx]);
    } else if (dtype_code == 5) {
        return (long)buf[idx];
    } else {
        return (buf[idx] != (uchar)0u) ? 1L : 0L;
    }
}

static inline void store_int_i64(__global uchar* buf, ulong idx, int dtype_code, long val) {
    if (dtype_code == 7) {
        ((__global long*)buf)[idx] = val;
    } else if (dtype_code == 13) {
        ((__global ulong*)buf)[idx] = (ulong)val;
    } else if (dtype_code == 3) {
        ((__global int*)buf)[idx] = (int)val;
    } else if (dtype_code == 12) {
        ((__global uint*)buf)[idx] = (uint)val;
    } else if (dtype_code == 10) {
        ((__global short*)buf)[idx] = (short)val;
    } else if (dtype_code == 11) {
        ((__global ushort*)buf)[idx] = (ushort)val;
    } else if (dtype_code == 4) {
        ((__global char*)buf)[idx] = (char)val;
    } else if (dtype_code == 5) {
        buf[idx] = (uchar)val;
    } else {
        buf[idx] = (val != 0L) ? (uchar)1u : (uchar)0u;
    }
}

static inline float load_any_f32(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code <= 2) {
        return load_elem(buf, idx, dtype_code);
    }
    if (dtype_code == 13) {
        return (float)(((const __global ulong*)buf)[idx]);
    }
    return (float)load_int_i64(buf, idx, dtype_code);
}

static inline void store_any_f32(__global uchar* buf, ulong idx, int dtype_code, float val) {
    if (dtype_code <= 2) {
        store_elem(buf, idx, dtype_code, val);
    } else if (dtype_code == 13) {
        ((__global ulong*)buf)[idx] = (val <= 0.0f || isnan(val)) ? 0UL : (ulong)val;
    } else {
        store_int_i64(buf, idx, dtype_code, (long)val);
    }
}

static inline float quantize_float_code(float v, int dtype_code) {
    if (dtype_code == 1) {
        return fire_f16_to_f32(fire_f32_to_f16(v));
    } else if (dtype_code == 2) {
        return fire_bf16_to_f32(fire_f32_to_bf16(v));
    }
    return v;
}

// Exact comparison between signed 64-bit `long` and non-NaN IEEE-754 `float` without casting `long` to `float`.
// Returns -1 if i < f, 0 if i == f, +1 if i > f.
static inline int cmp_i64_f32(long i, float f) {
    const float TWO_63 = as_float(0x5F000000u);
    const float NEG_TWO_63 = as_float(0xDF000000u);
    const long MIN_I64 = (-9223372036854775807L - 1L);
    if (f >= TWO_63) {
        return -1;
    }
    if (f < NEG_TWO_63) {
        return 1;
    }
    if (f == NEG_TWO_63) {
        return (i == MIN_I64) ? 0 : 1;
    }
    float fl = floor(f);
    long fl_i = (long)fl;
    if (fl == f) {
        return (i < fl_i) ? -1 : ((i > fl_i) ? 1 : 0);
    }
    return (i <= fl_i) ? -1 : 1;
}

// Exact comparison between unsigned 64-bit `ulong` and non-NaN IEEE-754 `float`.
static inline int cmp_u64_f32(ulong u, float f) {
    const float TWO_64 = as_float(0x5F800000u);
    if (f >= TWO_64) {
        return -1;
    }
    if (f < 0.0f) {
        return 1;
    }
    float fl = floor(f);
    ulong fl_u = (ulong)fl;
    if (fl == f) {
        return (u < fl_u) ? -1 : ((u > fl_u) ? 1 : 0);
    }
    return (u <= fl_u) ? -1 : 1;
}

static inline int cmp_int_f32_any(long raw, int code, float f) {
    if (code == 13) {
        return cmp_u64_f32((ulong)raw, f);
    }
    return cmp_i64_f32(raw, f);
}

static inline int cmp_int_any(long a, int a_code, long b, int b_code) {
    if (a_code == 13 && b_code == 13) {
        ulong ua = (ulong)a;
        ulong ub = (ulong)b;
        return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
    }
    if (a_code == 13) {
        if (b < 0L) return 1;
        ulong ua = (ulong)a;
        ulong ub = (ulong)b;
        return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
    }
    if (b_code == 13) {
        if (a < 0L) return -1;
        ulong ua = (ulong)a;
        ulong ub = (ulong)b;
        return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
    }
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}
"#
        )
    };
}

// ============================================================================
// OpenCL C Kernel Sources
// ============================================================================

const CDIST_FWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void cdist_fwd_float(
    const __global uchar* x1,
    const __global uchar* x2,
    __global uchar* out,
    const __global uint* batch_meta,
    const uint x1_off,
    const uint x2_off,
    const uint batch_rank,
    const uint batch_numel,
    const uint p_rows,
    const uint r_rows,
    const uint m_cols,
    const uint p_mode,
    const float p_val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong pr = (ulong)p_rows * (ulong)r_rows;
    ulong total = (ulong)batch_numel * pr;
    if (gid >= total) return;

    ulong b = gid / pr;
    ulong rem = gid % pr;
    ulong i = rem / (ulong)r_rows;
    ulong j = rem % (ulong)r_rows;

    ulong b1 = 0UL;
    ulong b2 = 0UL;
    if (batch_rank > 0u) {
        ulong tmp = b;
        for (int d = (int)batch_rank - 1; d >= 0; --d) {
            uint dim = batch_meta[d];
            ulong coord = tmp % (ulong)dim;
            tmp /= (ulong)dim;
            b1 += coord * (ulong)batch_meta[batch_rank + (uint)d];
            b2 += coord * (ulong)batch_meta[2u * batch_rank + (uint)d];
        }
    }

    ulong row1 = (ulong)x1_off + (b1 * (ulong)p_rows + i) * (ulong)m_cols;
    ulong row2 = (ulong)x2_off + (b2 * (ulong)r_rows + j) * (ulong)m_cols;

    float res = 0.0f;
    if (p_mode == 0u) {
        float cnt = 0.0f;
        for (uint k = 0u; k < m_cols; ++k) {
            float diff = load_elem(x1, row1 + (ulong)k, dtype_code)
                       - load_elem(x2, row2 + (ulong)k, dtype_code);
            if (isnan(diff)) {
                cnt = NAN;
                break;
            }
            if (diff != 0.0f) {
                cnt += 1.0f;
            }
        }
        res = cnt;
    } else if (p_mode == 1u) {
        float sum = 0.0f;
        for (uint k = 0u; k < m_cols; ++k) {
            float diff = load_elem(x1, row1 + (ulong)k, dtype_code)
                       - load_elem(x2, row2 + (ulong)k, dtype_code);
            sum += fabs(diff);
        }
        res = sum;
    } else if (p_mode == 3u) {
        float mv = 0.0f;
        for (uint k = 0u; k < m_cols; ++k) {
            float d = fabs(load_elem(x1, row1 + (ulong)k, dtype_code)
                         - load_elem(x2, row2 + (ulong)k, dtype_code));
            if (isnan(d)) {
                mv = NAN;
                break;
            }
            if (d > mv) {
                mv = d;
            }
        }
        res = mv;
    } else {
        float max_abs = 0.0f;
        int has_nan = 0;
        for (uint k = 0u; k < m_cols; ++k) {
            float d = fabs(load_elem(x1, row1 + (ulong)k, dtype_code)
                         - load_elem(x2, row2 + (ulong)k, dtype_code));
            if (isnan(d)) {
                has_nan = 1;
                break;
            }
            if (d > max_abs) {
                max_abs = d;
            }
        }
        if (has_nan != 0) {
            res = NAN;
        } else if (isinf(max_abs)) {
            res = INFINITY;
        } else if (max_abs == 0.0f) {
            res = 0.0f;
        } else if (p_mode == 2u) {
            float s = 0.0f;
            for (uint k = 0u; k < m_cols; ++k) {
                float r = fabs(load_elem(x1, row1 + (ulong)k, dtype_code)
                             - load_elem(x2, row2 + (ulong)k, dtype_code)) / max_abs;
                s += r * r;
            }
            res = max_abs * sqrt(s);
        } else {
            float s = 0.0f;
            for (uint k = 0u; k < m_cols; ++k) {
                float r = fabs(load_elem(x1, row1 + (ulong)k, dtype_code)
                             - load_elem(x2, row2 + (ulong)k, dtype_code)) / max_abs;
                if (r > 0.0f) {
                    s += pow(r, p_val);
                }
            }
            res = max_abs * pow(s, 1.0f / p_val);
        }
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

const CDIST_BWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline float cdist_bwd_contrib(
    float g,
    float diff,
    float d,
    uint p_mode,
    float p_val,
    int dtype_code
) {
    if (d == 0.0f) {
        return 0.0f;
    }
    float sgn = isnan(diff) ? NAN : ((diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f));
    if (p_mode == 1u) {
        return g * sgn;
    } else if (p_mode == 2u) {
        return g * diff / d;
    } else if (p_mode == 3u) {
        float abs_q = quantize_float_code(fabs(diff), dtype_code);
        if (abs_q == d && diff != 0.0f) {
            return g * sgn;
        } else if (isnan(diff) || isnan(d)) {
            return NAN;
        }
        return 0.0f;
    } else {
        if (diff == 0.0f) {
            return 0.0f;
        }
        return g * sgn * pow(fabs(diff) / d, p_val - 1.0f);
    }
}

__kernel void cdist_bwd_x1_float(
    const __global uchar* grad_out,
    const __global uchar* x1,
    const __global uchar* x2,
    const __global uchar* dist,
    __global uchar* gx1_out,
    const __global uint* batch_meta,
    const uint g_off,
    const uint x1_off,
    const uint x2_off,
    const uint d_off,
    const uint batch_rank,
    const uint batch_numel,
    const uint p_rows,
    const uint r_rows,
    const uint m_cols,
    const uint p_mode,
    const float p_val,
    const uint use_atomic_f32,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong pm = (ulong)p_rows * (ulong)m_cols;
    ulong total = (ulong)batch_numel * pm;
    if (gid >= total) return;

    ulong b = gid / pm;
    ulong rem = gid % pm;
    ulong i = rem / (ulong)m_cols;
    ulong k = rem % (ulong)m_cols;

    ulong b1 = 0UL;
    ulong b2 = 0UL;
    if (batch_rank > 0u) {
        ulong tmp = b;
        for (int d = (int)batch_rank - 1; d >= 0; --d) {
            uint dim = batch_meta[d];
            ulong coord = tmp % (ulong)dim;
            tmp /= (ulong)dim;
            b1 += coord * (ulong)batch_meta[batch_rank + (uint)d];
            b2 += coord * (ulong)batch_meta[2u * batch_rank + (uint)d];
        }
    }

    ulong x1_idx = (b1 * (ulong)p_rows + i) * (ulong)m_cols + k;
    float x1_val = load_elem(x1, (ulong)x1_off + x1_idx, dtype_code);
    ulong out_row = (b * (ulong)p_rows + i) * (ulong)r_rows;
    ulong x2_b_base = (ulong)x2_off + (b2 * (ulong)r_rows) * (ulong)m_cols;

    float acc = 0.0f;
    for (uint j = 0u; j < r_rows; ++j) {
        ulong out_pos = out_row + (ulong)j;
        float g = load_elem(grad_out, (ulong)g_off + out_pos, dtype_code);
        float d = load_elem(dist, (ulong)d_off + out_pos, dtype_code);
        if (d == 0.0f) continue;
        float x2_val = load_elem(x2, x2_b_base + (ulong)j * (ulong)m_cols + k, dtype_code);
        acc += cdist_bwd_contrib(g, x1_val - x2_val, d, p_mode, p_val, dtype_code);
    }

    if (use_atomic_f32 != 0u) {
        atomic_add_f32(((volatile __global float*)gx1_out) + x1_idx, acc);
    } else {
        store_elem(gx1_out, x1_idx, dtype_code, acc);
    }
}

__kernel void cdist_bwd_x2_float(
    const __global uchar* grad_out,
    const __global uchar* x1,
    const __global uchar* x2,
    const __global uchar* dist,
    __global uchar* gx2_out,
    const __global uint* batch_meta,
    const uint g_off,
    const uint x1_off,
    const uint x2_off,
    const uint d_off,
    const uint batch_rank,
    const uint batch_numel,
    const uint p_rows,
    const uint r_rows,
    const uint m_cols,
    const uint p_mode,
    const float p_val,
    const uint use_atomic_f32,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong rm = (ulong)r_rows * (ulong)m_cols;
    ulong total = (ulong)batch_numel * rm;
    if (gid >= total) return;

    ulong b = gid / rm;
    ulong rem = gid % rm;
    ulong j = rem / (ulong)m_cols;
    ulong k = rem % (ulong)m_cols;

    ulong b1 = 0UL;
    ulong b2 = 0UL;
    if (batch_rank > 0u) {
        ulong tmp = b;
        for (int d = (int)batch_rank - 1; d >= 0; --d) {
            uint dim = batch_meta[d];
            ulong coord = tmp % (ulong)dim;
            tmp /= (ulong)dim;
            b1 += coord * (ulong)batch_meta[batch_rank + (uint)d];
            b2 += coord * (ulong)batch_meta[2u * batch_rank + (uint)d];
        }
    }

    ulong x2_idx = (b2 * (ulong)r_rows + j) * (ulong)m_cols + k;
    float x2_val = load_elem(x2, (ulong)x2_off + x2_idx, dtype_code);
    ulong out_b_base = b * (ulong)p_rows * (ulong)r_rows;
    ulong x1_b_base = (ulong)x1_off + (b1 * (ulong)p_rows) * (ulong)m_cols;

    float acc = 0.0f;
    for (uint i = 0u; i < p_rows; ++i) {
        ulong out_pos = out_b_base + (ulong)i * (ulong)r_rows + j;
        float g = load_elem(grad_out, (ulong)g_off + out_pos, dtype_code);
        float d = load_elem(dist, (ulong)d_off + out_pos, dtype_code);
        if (d == 0.0f) continue;
        float x1_val = load_elem(x1, x1_b_base + (ulong)i * (ulong)m_cols + k, dtype_code);
        acc -= cdist_bwd_contrib(g, x1_val - x2_val, d, p_mode, p_val, dtype_code);
    }

    if (use_atomic_f32 != 0u) {
        atomic_add_f32(((volatile __global float*)gx2_out) + x2_idx, acc);
    } else {
        store_elem(gx2_out, x2_idx, dtype_code, acc);
    }
}
"#
);

const SEARCHSORTED_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void searchsorted_any(
    const __global uchar* boundaries,
    const __global uchar* values,
    __global uchar* out,
    const uint b_off,
    const uint v_off,
    const uint seq_len,
    const uint vals_per_row,
    const uint total_vals,
    const uint is_1d,
    const uint right,
    const uint out_int32,
    const int b_dtype,
    const int v_dtype
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_vals) return;

    ulong row_idx = (is_1d != 0u) ? 0UL : (gid / (ulong)vals_per_row);
    ulong row_base = (ulong)b_off + row_idx * (ulong)seq_len;

    uint lo = 0u;
    uint hi = seq_len;

    if (b_dtype >= 3 && v_dtype >= 3) {
        long val = load_int_i64(values, (ulong)v_off + gid, v_dtype);
        while (lo < hi) {
            uint mid = lo + ((hi - lo) >> 1u);
            long bv = load_int_i64(boundaries, row_base + (ulong)mid, b_dtype);
            int c = cmp_int_any(bv, b_dtype, val, v_dtype);
            if ((right != 0u) ? (c <= 0) : (c < 0)) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
    } else if (b_dtype <= 2 && v_dtype <= 2) {
        float val = load_elem(values, (ulong)v_off + gid, v_dtype);
        if (isnan(val)) {
            lo = seq_len;
        } else {
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1u);
                float bv = load_elem(boundaries, row_base + (ulong)mid, b_dtype);
                if (isnan(bv)) {
                    hi = mid;
                } else if (right != 0u) {
                    if (bv <= val) {
                        lo = mid + 1u;
                    } else {
                        hi = mid;
                    }
                } else {
                    if (bv < val) {
                        lo = mid + 1u;
                    } else {
                        hi = mid;
                    }
                }
            }
        }
    } else if (b_dtype >= 3) {
        // Int/Bool boundaries vs Float values: exact cmp_int_f32_any (no 24-bit truncation).
        float val = load_elem(values, (ulong)v_off + gid, v_dtype);
        if (isnan(val)) {
            lo = seq_len;
        } else {
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1u);
                long bv = load_int_i64(boundaries, row_base + (ulong)mid, b_dtype);
                int c = cmp_int_f32_any(bv, b_dtype, val);
                if ((right != 0u) ? (c <= 0) : (c < 0)) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
        }
    } else {
        // Float boundaries vs Int/Bool values: exact -cmp_int_f32_any (no 24-bit truncation).
        long val = load_int_i64(values, (ulong)v_off + gid, v_dtype);
        while (lo < hi) {
            uint mid = lo + ((hi - lo) >> 1u);
            float bv = load_elem(boundaries, row_base + (ulong)mid, b_dtype);
            if (isnan(bv)) {
                hi = mid;
            } else {
                int c = -cmp_int_f32_any(val, v_dtype, bv);
                if ((right != 0u) ? (c <= 0) : (c < 0)) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
        }
    }

    if (out_int32 != 0u) {
        ((__global int*)out)[gid] = (int)lo;
    } else {
        ((__global long*)out)[gid] = (long)lo;
    }
}
"#
);

const HIST_MINMAX_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
#define HIST_MM_WG 64
__kernel void hist_minmax_stage1(
    const __global uchar* x,
    __global uint* partials,
    const uint x_off,
    const uint numel,
    const int dtype_code
) {
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    uint gid_grp = get_group_id(0);
    uint ngrps = get_num_groups(0);

    float lmin = INFINITY;
    float lmax = -INFINITY;
    uint has_fin = 0u;
    uint has_inf = 0u;

    ulong stride = (ulong)ngrps * (ulong)lsize;
    for (ulong idx = (ulong)gid_grp * (ulong)lsize + (ulong)lid; idx < (ulong)numel; idx += stride) {
        float v = load_any_f32(x, (ulong)x_off + idx, dtype_code);
        if (isnan(v)) continue;
        if (isinf(v)) {
            has_inf = 1u;
            continue;
        }
        has_fin = 1u;
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }

    __local float s_min[HIST_MM_WG];
    __local float s_max[HIST_MM_WG];
    __local uint s_fin[HIST_MM_WG];
    __local uint s_inf[HIST_MM_WG];

    s_min[lid] = lmin;
    s_max[lid] = lmax;
    s_fin[lid] = has_fin;
    s_inf[lid] = has_inf;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint off = lsize >> 1u; off > 0u; off >>= 1u) {
        if (lid < off) {
            if (s_fin[lid + off] != 0u) {
                if (s_fin[lid] == 0u || s_min[lid + off] < s_min[lid]) s_min[lid] = s_min[lid + off];
                if (s_fin[lid] == 0u || s_max[lid + off] > s_max[lid]) s_max[lid] = s_max[lid + off];
                s_fin[lid] = 1u;
            }
            s_inf[lid] |= s_inf[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        uint base = gid_grp * 4u;
        partials[base + 0u] = as_uint(s_min[0]);
        partials[base + 1u] = as_uint(s_max[0]);
        partials[base + 2u] = s_fin[0];
        partials[base + 3u] = s_inf[0];
    }
}

__kernel void hist_minmax_int_stage1(
    const __global uchar* x,
    __global long* partials,
    const uint x_off,
    const uint numel,
    const int dtype_code
) {
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    uint gid_grp = get_group_id(0);
    uint ngrps = get_num_groups(0);

    long lmin = 9223372036854775807L;
    long lmax = (-9223372036854775807L - 1L);
    uint has_any = 0u;

    ulong stride = (ulong)ngrps * (ulong)lsize;
    for (ulong idx = (ulong)gid_grp * (ulong)lsize + (ulong)lid; idx < (ulong)numel; idx += stride) {
        long v = load_int_i64(x, (ulong)x_off + idx, dtype_code);
        if (has_any == 0u) {
            lmin = v;
            lmax = v;
            has_any = 1u;
        } else {
            if (cmp_int_any(v, dtype_code, lmin, dtype_code) < 0) lmin = v;
            if (cmp_int_any(v, dtype_code, lmax, dtype_code) > 0) lmax = v;
        }
    }

    __local long s_min[HIST_MM_WG];
    __local long s_max[HIST_MM_WG];
    __local uint s_any[HIST_MM_WG];

    s_min[lid] = lmin;
    s_max[lid] = lmax;
    s_any[lid] = has_any;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint off = lsize >> 1u; off > 0u; off >>= 1u) {
        if (lid < off) {
            if (s_any[lid + off] != 0u) {
                if (s_any[lid] == 0u || cmp_int_any(s_min[lid + off], dtype_code, s_min[lid], dtype_code) < 0) s_min[lid] = s_min[lid + off];
                if (s_any[lid] == 0u || cmp_int_any(s_max[lid + off], dtype_code, s_max[lid], dtype_code) > 0) s_max[lid] = s_max[lid + off];
                s_any[lid] = 1u;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        uint base = gid_grp * 3u;
        partials[base + 0u] = s_min[0];
        partials[base + 1u] = s_max[0];
        partials[base + 2u] = (long)s_any[0];
    }
}
"#
);

const HISTC_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline int u128_mul_le(ulong a, ulong b, ulong c, ulong d) {
    ulong ab_hi = mul_hi(a, b);
    ulong ab_lo = a * b;
    ulong cd_hi = mul_hi(c, d);
    ulong cd_lo = c * d;
    return (ab_hi < cd_hi || (ab_hi == cd_hi && ab_lo <= cd_lo)) ? 1 : 0;
}

__kernel void histc_count_int(
    const __global uchar* x,
    volatile __global uint* counts,
    const uint x_off,
    const uint numel,
    const uint bins,
    const long lo_i,
    const long hi_i,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long v = load_int_i64(x, (ulong)x_off + gid, dtype_code);
    if (cmp_int_any(v, dtype_code, lo_i, dtype_code) < 0 || cmp_int_any(v, dtype_code, hi_i, dtype_code) > 0) return;
    uint b;
    if (lo_i == hi_i) {
        b = bins >> 1u;
    } else if (v == hi_i) {
        b = bins - 1u;
    } else {
        ulong off_u = (ulong)v - (ulong)lo_i;
        ulong span_u = (ulong)hi_i - (ulong)lo_i;
        ulong bins_u = (ulong)bins;
        if (off_u <= (0xFFFFFFFFFFFFFFFFUL / bins_u)) {
            ulong bi = (off_u * bins_u) / span_u;
            b = (bi >= bins_u) ? (bins - 1u) : (uint)bi;
        } else {
            uint left = 0u;
            uint right = bins;
            while (left + 1u < right) {
                uint mid = left + ((right - left) >> 1u);
                if (u128_mul_le((ulong)mid, span_u, off_u, bins_u) != 0) {
                    left = mid;
                } else {
                    right = mid;
                }
            }
            b = left;
        }
    }
    atomic_inc(&counts[b]);
}

__kernel void histc_count_any(
    const __global uchar* x,
    volatile __global uint* counts,
    const uint x_off,
    const uint numel,
    const uint bins,
    const float lo,
    const float hi,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_any_f32(x, (ulong)x_off + gid, dtype_code);
    if (isnan(v) || v < lo || v > hi) return;
    uint b;
    if (v == hi) {
        b = bins - 1u;
    } else {
        float scaled = ((v - lo) * (float)bins) / (hi - lo);
        int bi = (int)floor(scaled);
        if (bi < 0) {
            b = 0u;
        } else if ((uint)bi >= bins) {
            b = bins - 1u;
        } else {
            b = (uint)bi;
        }
    }
    atomic_inc(&counts[b]);
}

__kernel void histc_cast_counts(
    const __global uint* counts,
    __global uchar* out,
    const uint bins,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)bins) return;
    uint c = counts[gid];
    if (dtype_code <= 2) {
        store_elem(out, gid, dtype_code, (float)c);
    } else {
        store_int_i64(out, gid, dtype_code, (long)c);
    }
}
"#
);

const HISTOGRAM_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void hist_linspace_edges(
    __global uchar* edges,
    const uint num_bins,
    const float lo,
    const float hi,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid > (ulong)num_bins) return;
    float e;
    if (gid == 0UL) {
        e = lo;
    } else if (gid == (ulong)num_bins) {
        e = hi;
    } else {
        e = lo + (hi - lo) * ((float)gid / (float)num_bins);
    }
    store_elem(edges, gid, dtype_code, e);
}

__kernel void hist_validate_edges(
    const __global uchar* edges,
    volatile __global uint* err_flag,
    const uint e_off,
    const uint num_edges,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)num_edges) return;
    float cur = load_elem(edges, (ulong)e_off + gid, dtype_code);
    if (isnan(cur) || isinf(cur)) {
        atomic_or(err_flag, 1u);
        return;
    }
    if (gid > 0UL) {
        float prev = load_elem(edges, (ulong)e_off + gid - 1UL, dtype_code);
        if (cur < prev) {
            atomic_or(err_flag, 2u);
        }
    }
}

__kernel void hist_accum_edges(
    const __global uchar* x,
    const __global uchar* edges,
    const __global uchar* weight,
    volatile __global float* hist_f32,
    const uint x_off,
    const uint e_off,
    const uint w_off,
    const uint numel,
    const uint num_bins,
    const uint has_weight,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    float lo = load_elem(edges, (ulong)e_off, dtype_code);
    float hi = load_elem(edges, (ulong)e_off + (ulong)num_bins, dtype_code);
    if (isnan(v) || v < lo || v > hi) return;

    uint b;
    if (v == hi) {
        b = num_bins - 1u;
    } else {
        // Upper-bound search in edges[0..num_bins+1]: first u where edges[u] > v, then bin = u - 1.
        uint left = 0u;
        uint right = num_bins + 1u;
        while (left < right) {
            uint mid = left + ((right - left) >> 1u);
            float ev = load_elem(edges, (ulong)e_off + (ulong)mid, dtype_code);
            if (ev <= v) {
                left = mid + 1u;
            } else {
                right = mid;
            }
        }
        b = (left == 0u) ? 0u : ((left - 1u >= num_bins) ? (num_bins - 1u) : (left - 1u));
    }

    float w = (has_weight != 0u) ? load_elem(weight, (ulong)w_off + gid, dtype_code) : 1.0f;
    atomic_add_f32(&hist_f32[b], w);
}

__kernel void hist_apply_density(
    const __global float* hist_in_f32,
    __global uchar* hist_out,
    const __global uchar* edges,
    const uint e_off,
    const uint num_bins,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)num_bins) return;
    float total = 0.0f;
    for (uint k = 0u; k < num_bins; ++k) {
        total += hist_in_f32[k];
    }
    float e0 = load_elem(edges, (ulong)e_off + gid, dtype_code);
    float e1 = load_elem(edges, (ulong)e_off + gid + 1UL, dtype_code);
    float val = hist_in_f32[gid] / (total * (e1 - e0));
    store_elem(hist_out, gid, dtype_code, val);
}
"#
);

const ISIN_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void fill_u8_val(__global uchar* out, const uint numel, const uint val) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    out[gid] = (uchar)val;
}

__kernel void isin_any(
    const __global uchar* elements,
    const __global uchar* test_elements,
    __global uchar* out,
    const uint e_off,
    const uint t_off,
    const uint n,
    const uint m,
    const uint invert,
    const int e_dtype,
    const int t_dtype
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)n) return;

    uint found = 0u;
    if (e_dtype >= 3 && t_dtype >= 3) {
        long ev = load_int_i64(elements, (ulong)e_off + gid, e_dtype);
        for (uint j = 0u; j < m; ++j) {
            long tv = load_int_i64(test_elements, (ulong)t_off + (ulong)j, t_dtype);
            if (cmp_int_any(ev, e_dtype, tv, t_dtype) == 0) {
                found = 1u;
                break;
            }
        }
    } else if (e_dtype <= 2 && t_dtype <= 2) {
        float ev = load_elem(elements, (ulong)e_off + gid, e_dtype);
        if (!isnan(ev)) {
            for (uint j = 0u; j < m; ++j) {
                float tv = load_elem(test_elements, (ulong)t_off + (ulong)j, t_dtype);
                if (ev == tv) {
                    found = 1u;
                    break;
                }
            }
        }
    } else if (e_dtype >= 3) {
        long ev = load_int_i64(elements, (ulong)e_off + gid, e_dtype);
        for (uint j = 0u; j < m; ++j) {
            float tv = load_elem(test_elements, (ulong)t_off + (ulong)j, t_dtype);
            if (!isnan(tv) && cmp_int_f32_any(ev, e_dtype, tv) == 0) {
                found = 1u;
                break;
            }
        }
    } else {
        float ev = load_elem(elements, (ulong)e_off + gid, e_dtype);
        if (!isnan(ev)) {
            for (uint j = 0u; j < m; ++j) {
                long tv = load_int_i64(test_elements, (ulong)t_off + (ulong)j, t_dtype);
                if (cmp_int_f32_any(tv, t_dtype, ev) == 0) {
                    found = 1u;
                    break;
                }
            }
        }
    }
    out[gid] = (uchar)((found ^ (invert != 0u ? 1u : 0u)) != 0u ? 1u : 0u);
}
"#
);

const CUMEXTREMUM_FWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void cumextremum_fwd_any(
    const __global uchar* x,
    __global uchar* vals_out,
    __global long* idx_out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint is_max,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (gid >= total) return;

    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base_out = o * (ulong)axis_len * (ulong)inner + i;
    ulong base_in = (ulong)x_off + base_out;

    if (dtype_code <= 2) {
        float best = load_elem(x, base_in, dtype_code);
        long best_idx = 0L;
        store_elem(vals_out, base_out, dtype_code, best);
        idx_out[base_out] = 0L;
        for (uint k = 1u; k < axis_len; ++k) {
            ulong step = (ulong)k * (ulong)inner;
            float v = load_elem(x, base_in + step, dtype_code);
            if (!isnan(best)) {
                if (isnan(v)) {
                    best = v;
                    best_idx = (long)k;
                } else if ((is_max != 0u && v >= best) || (is_max == 0u && v <= best)) {
                    best = v;
                    best_idx = (long)k;
                }
            }
            store_elem(vals_out, base_out + step, dtype_code, best);
            idx_out[base_out + step] = best_idx;
        }
    } else {
        long best = load_int_i64(x, base_in, dtype_code);
        long best_idx = 0L;
        store_int_i64(vals_out, base_out, dtype_code, best);
        idx_out[base_out] = 0L;
        for (uint k = 1u; k < axis_len; ++k) {
            ulong step = (ulong)k * (ulong)inner;
            long v = load_int_i64(x, base_in + step, dtype_code);
            int c = cmp_int_any(v, dtype_code, best, dtype_code);
            if ((is_max != 0u && c >= 0) || (is_max == 0u && c <= 0)) {
                best = v;
                best_idx = (long)k;
            }
            store_int_i64(vals_out, base_out + step, dtype_code, best);
            idx_out[base_out + step] = best_idx;
        }
    }
}
"#
);

const CUMEXTREMUM_BWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void cumextremum_bwd_f32acc(
    const __global uchar* grad_values,
    const __global uchar* indices,
    __global float* grad_acc,
    volatile __global uint* oob_flag,
    const uint g_off,
    const uint i_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (gid >= total) return;

    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base_out = o * (ulong)axis_len * (ulong)inner + i;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = base_out + (ulong)k * (ulong)inner;
        long idx = load_index(indices, (ulong)i_off + pos, idx_is_i64);
        if (idx < 0L || idx >= (long)axis_len) {
            atomic_or(oob_flag, 1u);
            continue;
        }
        float g = load_elem(grad_values, (ulong)g_off + pos, dtype_code);
        ulong dst = base_out + (ulong)idx * (ulong)inner;
        grad_acc[dst] += g;
    }
}
"#
);

const LOGCUMSUMEXP_FWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void logcumsumexp_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (gid >= total) return;

    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base_out = o * (ulong)axis_len * (ulong)inner + i;
    ulong base_in = (ulong)x_off + base_out;

    float m = load_elem(x, base_in, dtype_code);
    float s_m1 = 0.0f;
    store_elem(out, base_out, dtype_code, m);

    for (uint k = 1u; k < axis_len; ++k) {
        ulong step = (ulong)k * (ulong)inner;
        float v = load_elem(x, base_in + step, dtype_code);
        float y;
        if (isnan(m) || isnan(v)) {
            m = NAN;
            y = NAN;
        } else if (m == INFINITY || v == INFINITY) {
            m = INFINITY;
            y = INFINITY;
        } else if (v == -INFINITY) {
            y = (m == -INFINITY) ? -INFINITY : (m + log1p(s_m1));
        } else if (m == -INFINITY) {
            m = v;
            s_m1 = 0.0f;
            y = v;
        } else if (v > m) {
            s_m1 = (1.0f + s_m1) * exp(m - v);
            m = v;
            y = m + log1p(s_m1);
        } else {
            s_m1 += exp(v - m);
            y = m + log1p(s_m1);
        }
        store_elem(out, base_out + step, dtype_code, y);
    }
}
"#
);

const LOGCUMSUMEXP_BWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void logcumsumexp_bwd_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* out_fwd,
    __global uchar* grad_in,
    const uint g_off,
    const uint x_off,
    const uint o_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (gid >= total) return;

    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base_out = o * (ulong)axis_len * (ulong)inner + i;

    float acc_m = -INFINITY;
    float acc_s = 0.0f;
    uint saw_pos_inf_nz = 0u;
    uint saw_neg_inf_nz = 0u;

    for (int k = (int)axis_len - 1; k >= 0; --k) {
        ulong pos = base_out + (ulong)k * (ulong)inner;
        float g = load_elem(grad_out, (ulong)g_off + pos, dtype_code);
        float xv = load_elem(x, (ulong)x_off + pos, dtype_code);
        float yv = load_elem(out_fwd, (ulong)o_off + pos, dtype_code);

        if (isnan(g) || isnan(yv)) {
            acc_m = NAN;
            acc_s = NAN;
        } else if (!isnan(acc_m)) {
            float e = -yv;
            if (e == -INFINITY) {
                if (isinf(g)) {
                    acc_m = NAN;
                    acc_s = NAN;
                }
                if (g != 0.0f) {
                    saw_pos_inf_nz = 1u;
                }
            } else if (g != 0.0f) {
                if (e == INFINITY) {
                    saw_neg_inf_nz = 1u;
                }
                if (acc_s == 0.0f || acc_m == -INFINITY) {
                    acc_m = e;
                    acc_s = g;
                } else if (e == INFINITY) {
                    if (acc_m == INFINITY) {
                        acc_s += g;
                    } else {
                        acc_m = INFINITY;
                        acc_s = g;
                    }
                } else if (acc_m == INFINITY) {
                    // Finite term negligible next to +inf shift.
                } else if (e > acc_m) {
                    acc_s = acc_s * exp(acc_m - e) + g;
                    acc_m = e;
                } else {
                    acc_s += g * exp(e - acc_m);
                }
            }
        }

        float gi;
        if (isnan(acc_m) || isnan(acc_s) || isnan(xv)
            || (xv == INFINITY && saw_pos_inf_nz != 0u)
            || (xv == -INFINITY && saw_neg_inf_nz != 0u)) {
            gi = NAN;
        } else if (acc_s == 0.0f) {
            gi = 0.0f;
        } else if (xv == -INFINITY && acc_m < INFINITY) {
            gi = 0.0f;
        } else {
            gi = acc_s * exp(xv + acc_m);
        }
        store_elem(grad_in, pos, dtype_code, gi);
    }
}
"#
);

const COMP_FLOAT_BIN_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline float fire_nextafter_f32(float a, float b) {
    if (isnan(a) || isnan(b)) return NAN;
    if (a == b) return b;
    uint ab = as_uint(a);
    if (a == 0.0f) {
        return (b > 0.0f) ? as_float(1u) : as_float(0x80000001u);
    }
    int away = ((a > 0.0f && b > a) || (a < 0.0f && b < a)) ? 1 : 0;
    return as_float(away != 0 ? (ab + 1u) : (ab - 1u));
}

static inline ushort fire_nextafter_u16(ushort a_bits, ushort b_bits, ushort exp_inf, ushort qnan) {
    ushort a_abs = (ushort)(a_bits & (ushort)0x7FFFu);
    ushort b_abs = (ushort)(b_bits & (ushort)0x7FFFu);
    if (a_abs > exp_inf || b_abs > exp_inf) return qnan;
    if (a_bits == b_bits || (a_abs == (ushort)0u && b_abs == (ushort)0u)) return b_bits;
    if (a_abs == (ushort)0u) {
        return ((b_bits & (ushort)0x8000u) != (ushort)0u) ? (ushort)0x8001u : (ushort)0x0001u;
    }
    int a_neg = ((a_bits & (ushort)0x8000u) != (ushort)0u) ? 1 : 0;
    int b_neg = ((b_bits & (ushort)0x8000u) != (ushort)0u) ? 1 : 0;
    int a_gt_b;
    if (a_neg != b_neg) {
        a_gt_b = (a_neg == 0) ? 1 : 0;
    } else if (a_neg != 0) {
        a_gt_b = (a_abs < b_abs) ? 1 : 0;
    } else {
        a_gt_b = (a_abs > b_abs) ? 1 : 0;
    }
    int away = ((a_neg == 0 && a_gt_b == 0) || (a_neg != 0 && a_gt_b != 0)) ? 1 : 0;
    return (ushort)(away != 0 ? (a_bits + (ushort)1u) : (a_bits - (ushort)1u));
}

static inline void eval_store_comp_float_bin(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    ulong pos_a,
    ulong pos_b,
    ulong out_pos,
    uint op_code,
    int dtype_code
) {
    if (op_code == 2u) {
        // Nextafter exact in input dtype (F32 / F16 / BF16)
        if (dtype_code == 0) {
            float av = ((const __global float*)a)[pos_a];
            float bv = ((const __global float*)b)[pos_b];
            ((__global float*)out)[out_pos] = fire_nextafter_f32(av, bv);
        } else if (dtype_code == 1) {
            ushort ab = ((const __global ushort*)a)[pos_a];
            ushort bb = ((const __global ushort*)b)[pos_b];
            ((__global ushort*)out)[out_pos] = fire_nextafter_u16(ab, bb, (ushort)0x7C00u, (ushort)0x7E00u);
        } else {
            ushort ab = ((const __global ushort*)a)[pos_a];
            ushort bb = ((const __global ushort*)b)[pos_b];
            ((__global ushort*)out)[out_pos] = fire_nextafter_u16(ab, bb, (ushort)0x7F80u, (ushort)0x7FC0u);
        }
        return;
    }
    float av = load_elem(a, pos_a, dtype_code);
    float bv = load_elem(b, pos_b, dtype_code);
    float res;
    if (op_code == 0u) {
        if (isinf(av) || isinf(bv)) {
            res = INFINITY;
        } else if (isnan(av) || isnan(bv)) {
            res = NAN;
        } else {
            res = hypot(av, bv);
        }
    } else if (op_code == 1u) {
        res = as_float((as_uint(av) & 0x7FFFFFFFu) | (as_uint(bv) & 0x80000000u));
    } else {
        // Heaviside
        if (isnan(av)) {
            res = NAN;
        } else if (av < 0.0f) {
            res = 0.0f;
        } else if (av > 0.0f) {
            res = 1.0f;
        } else {
            res = bv;
        }
    }
    store_elem(out, out_pos, dtype_code, res);
}

__kernel void comp_float_bin_dense(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    eval_store_comp_float_bin(a, b, out, (ulong)a_off + gid, (ulong)b_off + gid, gid, op_code, dtype_code);
}

__kernel void comp_float_bin_bcast(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint ast[8] = {as0, as1, as2, as3, as4, as5, as6, as7};
    uint bst[8] = {bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7};

    ulong rem = gid;
    ulong pos_a = (ulong)a_off;
    ulong pos_b = (ulong)b_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong coord = rem % (ulong)dims[i];
        rem /= (ulong)dims[i];
        pos_a += coord * (ulong)ast[i];
        pos_b += coord * (ulong)bst[i];
    }
    eval_store_comp_float_bin(a, b, out, pos_a, pos_b, gid, op_code, dtype_code);
}
"#
);

const FREXP_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void frexp_float(
    const __global uchar* x,
    __global uchar* mant_out,
    __global int* exp_out,
    const uint x_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;

    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    uint bits = as_uint(v);
    uint sign = bits & 0x80000000u;
    int exp = (int)((bits >> 23u) & 0xFFu);
    uint frac = bits & 0x007FFFFFu;

    float mant;
    int out_exp;
    if (exp == 0xFF || (exp == 0 && frac == 0u)) {
        mant = v;
        out_exp = 0;
    } else if (exp == 0) {
        // Subnormal: multiply by 2^24 to normalize.
        float scaled = v * 16777216.0f;
        uint sbits = as_uint(scaled);
        int sexp = (int)((sbits >> 23u) & 0xFFu);
        uint sfrac = sbits & 0x007FFFFFu;
        mant = as_float(sign | (126u << 23u) | sfrac);
        out_exp = sexp - 126 - 24;
    } else {
        mant = as_float(sign | (126u << 23u) | frac);
        out_exp = exp - 126;
    }
    store_elem(mant_out, gid, dtype_code, mant);
    exp_out[gid] = out_exp;
}
"#
);

const LDEXP_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline float fire_ldexp_f32(float x, long e) {
    if (isnan(x) || isinf(x) || x == 0.0f || e == 0L) return x;
    uint bits = as_uint(x);
    uint sign = bits & 0x80000000u;
    int k = (int)((bits >> 23u) & 0xFFu);
    if (k == 0) {
        // Normalize subnormal losslessly by multiplying by 2^24.
        x *= 16777216.0f;
        bits = as_uint(x);
        k = (int)((bits >> 23u) & 0xFFu) - 24;
    }
    uint frac = bits & 0x007FFFFFu;
    if (e > 512L) e = 512L;
    if (e < -512L) e = -512L;
    int new_k = k + (int)e;
    if (new_k >= 255) {
        return as_float(sign | 0x7F800000u);
    }
    if (new_k >= 1) {
        return as_float(sign | ((uint)new_k << 23u) | frac);
    }
    if (new_k < -25) {
        return as_float(sign);
    }
    // Single subnormal rounding: place in guaranteed normal range `new_k + 26 in 1..=26`,
    // then perform exactly one multiply by 2^-26.
    float norm = as_float(sign | ((uint)(new_k + 26) << 23u) | frac);
    return norm * as_float((uint)(127 - 26) << 23u);
}

__kernel void ldexp_dense(
    const __global uchar* x,
    const __global uchar* exp_buf,
    __global uchar* out,
    const uint x_off,
    const uint e_off,
    const uint numel,
    const int x_dtype,
    const int e_dtype
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float xv = load_elem(x, (ulong)x_off + gid, x_dtype);
    long ev = load_int_i64(exp_buf, (ulong)e_off + gid, e_dtype);
    if (e_dtype == 13) {
        ulong ue = (ulong)ev;
        ev = (ue > 512UL) ? 512L : (long)ue;
    }
    store_elem(out, gid, x_dtype, fire_ldexp_f32(xv, ev));
}

__kernel void ldexp_bcast(
    const __global uchar* x,
    const __global uchar* exp_buf,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint x_off,
    const uint e_off,
    const int x_dtype,
    const int e_dtype,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3,
    const uint xs4, const uint xs5, const uint xs6, const uint xs7,
    const uint es0, const uint es1, const uint es2, const uint es3,
    const uint es4, const uint es5, const uint es6, const uint es7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint xst[8] = {xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7};
    uint est[8] = {es0, es1, es2, es3, es4, es5, es6, es7};

    ulong rem = gid;
    ulong pos_x = (ulong)x_off;
    ulong pos_e = (ulong)e_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong coord = rem % (ulong)dims[i];
        rem /= (ulong)dims[i];
        pos_x += coord * (ulong)xst[i];
        pos_e += coord * (ulong)est[i];
    }
    float xv = load_elem(x, pos_x, x_dtype);
    long ev = load_int_i64(exp_buf, pos_e, e_dtype);
    if (e_dtype == 13) {
        ulong ue = (ulong)ev;
        ev = (ue > 512UL) ? 512L : (long)ue;
    }
    store_elem(out, gid, x_dtype, fire_ldexp_f32(xv, ev));
}
"#
);

const COMP_INT_BIN_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline ulong fire_abs_to_u64(long v, int dtype_code) {
    if (dtype_code == 4) {
        char c = (char)v;
        return (c < (char)0) ? (ulong)(-(int)c) : (ulong)(int)c;
    } else if (dtype_code == 5) {
        return (ulong)(uchar)v;
    } else if (dtype_code == 10) {
        short s = (short)v;
        return (s < (short)0) ? (ulong)(-(int)s) : (ulong)(int)s;
    } else if (dtype_code == 11) {
        return (ulong)(ushort)v;
    } else if (dtype_code == 3) {
        int x = (int)v;
        return (x < 0) ? (ulong)(-(long)x) : (ulong)(long)x;
    } else if (dtype_code == 12) {
        return (ulong)(uint)v;
    } else if (dtype_code == 13) {
        return (ulong)v;
    } else {
        return (v < 0L) ? (0UL - (ulong)v) : (ulong)v;
    }
}

static inline ulong fire_gcd_u64(ulong a, ulong b) {
    while (b != 0UL) {
        ulong t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline long eval_comp_int_bin(long a, long b, uint op_code, int dtype_code) {
    if (op_code == 0u) {
        return (long)fire_gcd_u64(fire_abs_to_u64(a, dtype_code), fire_abs_to_u64(b, dtype_code));
    } else if (op_code == 1u) {
        ulong ua = fire_abs_to_u64(a, dtype_code);
        ulong ub = fire_abs_to_u64(b, dtype_code);
        if (ua == 0UL || ub == 0UL) return 0L;
        ulong g = fire_gcd_u64(ua, ub);
        return (long)((ua / g) * ub);
    } else if (op_code == 2u) {
        return (dtype_code == 6) ? (((a != 0L) && (b != 0L)) ? 1L : 0L) : (a & b);
    } else if (op_code == 3u) {
        return (dtype_code == 6) ? (((a != 0L) || (b != 0L)) ? 1L : 0L) : (a | b);
    } else if (op_code == 4u) {
        return (dtype_code == 6) ? (((a != 0L) != (b != 0L)) ? 1L : 0L) : (a ^ b);
    } else if (op_code == 5u) {
        // BitwiseLeftShift (cast to unsigned before shift to avoid UB)
        if (dtype_code == 4) {
            if (b < 0L || b >= 8L) return 0L;
            return (long)(char)((uchar)((char)a) << (uint)b);
        } else if (dtype_code == 5) {
            if (b < 0L || b >= 8L) return 0L;
            return (long)(uchar)(((uchar)a) << (uint)b);
        } else if (dtype_code == 10) {
            if (b < 0L || b >= 16L) return 0L;
            return (long)(short)((ushort)((short)a) << (uint)b);
        } else if (dtype_code == 11) {
            if (b < 0L || b >= 16L) return 0L;
            return (long)(ushort)(((ushort)a) << (uint)b);
        } else if (dtype_code == 3) {
            if (b < 0L || b >= 32L) return 0L;
            return (long)(int)(((uint)(int)a) << (uint)b);
        } else if (dtype_code == 12) {
            if (b < 0L || b >= 32L) return 0L;
            return (long)(ulong)(((uint)a) << (uint)b);
        } else if (dtype_code == 13) {
            if ((ulong)b >= 64UL) return 0L;
            return (long)(((ulong)a) << (uint)(ulong)b);
        } else {
            if (b < 0L || b >= 64L) return 0L;
            return (long)(((ulong)a) << (uint)b);
        }
    } else if (op_code == 6u) {
        // BitwiseRightShift (arithmetic on signed I8/I16/I32/I64 clamping <0 or >=bitwidth to bitwidth-1; logical on U8/U16/U32/U64)
        if (dtype_code == 4) {
            char x = (char)a;
            if (b < 0L || b >= 8L) return (x < (char)0) ? -1L : 0L;
            return (long)(char)(x >> (int)b);
        } else if (dtype_code == 5) {
            if (b < 0L || b >= 8L) return 0L;
            return (long)(uchar)(((uchar)a) >> (uint)b);
        } else if (dtype_code == 10) {
            short x = (short)a;
            if (b < 0L || b >= 16L) return (x < (short)0) ? -1L : 0L;
            return (long)(short)(x >> (int)b);
        } else if (dtype_code == 11) {
            if (b < 0L || b >= 16L) return 0L;
            return (long)(ushort)(((ushort)a) >> (uint)b);
        } else if (dtype_code == 3) {
            int x = (int)a;
            if (b < 0L || b >= 32L) return (x < 0) ? -1L : 0L;
            return (long)(x >> (int)b);
        } else if (dtype_code == 12) {
            if (b < 0L || b >= 32L) return 0L;
            return (long)(ulong)(((uint)a) >> (uint)b);
        } else if (dtype_code == 13) {
            if ((ulong)b >= 64UL) return 0L;
            return (long)(((ulong)a) >> (uint)(ulong)b);
        } else {
            if (b < 0L || b >= 64L) return (a < 0L) ? -1L : 0L;
            return a >> (int)b;
        }
    } else {
        // Exact two's-complement wrapping subtraction (`a.wrapping_sub(b)`) via unsigned arithmetic.
        return (long)((ulong)a - (ulong)b);
    }
}

__kernel void comp_int_bin_dense(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long av = load_int_i64(a, (ulong)a_off + gid, dtype_code);
    long bv = load_int_i64(b, (ulong)b_off + gid, dtype_code);
    store_int_i64(out, gid, dtype_code, eval_comp_int_bin(av, bv, op_code, dtype_code));
}

__kernel void comp_int_bin_bcast(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint ast[8] = {as0, as1, as2, as3, as4, as5, as6, as7};
    uint bst[8] = {bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7};

    ulong rem = gid;
    ulong pos_a = (ulong)a_off;
    ulong pos_b = (ulong)b_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong coord = rem % (ulong)dims[i];
        rem /= (ulong)dims[i];
        pos_a += coord * (ulong)ast[i];
        pos_b += coord * (ulong)bst[i];
    }
    long av = load_int_i64(a, pos_a, dtype_code);
    long bv = load_int_i64(b, pos_b, dtype_code);
    store_int_i64(out, gid, dtype_code, eval_comp_int_bin(av, bv, op_code, dtype_code));
}
"#
);

const BITWISE_NOT_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void bitwise_not_any(
    const __global uchar* a,
    __global uchar* out,
    const uint a_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long v = load_int_i64(a, (ulong)a_off + gid, dtype_code);
    long res = (dtype_code == 6) ? ((v == 0L) ? 1L : 0L) : (~v);
    store_int_i64(out, gid, dtype_code, res);
}
"#
);

// ============================================================================
// Opcode Mapping Helpers
// ============================================================================

#[inline]
fn cdist_p_mode_and_val(p: f64) -> (u32, f32) {
    if p == 0.0 {
        (0, 0.0)
    } else if p == 1.0 {
        (1, 1.0)
    } else if p == 2.0 {
        (2, 2.0)
    } else if p.is_infinite() {
        (3, f32::INFINITY)
    } else {
        (4, p as f32)
    }
}

#[inline]
fn comp_float_op_code(op: CompFloatBinaryOp) -> u32 {
    match op {
        CompFloatBinaryOp::Hypot => 0,
        CompFloatBinaryOp::Copysign => 1,
        CompFloatBinaryOp::Nextafter => 2,
        CompFloatBinaryOp::Heaviside => 3,
    }
}

#[inline]
fn comp_int_op_code(op: CompIntBinaryOp) -> u32 {
    match op {
        CompIntBinaryOp::Gcd => 0,
        CompIntBinaryOp::Lcm => 1,
        CompIntBinaryOp::BitwiseAnd => 2,
        CompIntBinaryOp::BitwiseOr => 3,
        CompIntBinaryOp::BitwiseXor => 4,
        CompIntBinaryOp::BitwiseLeftShift => 5,
        CompIntBinaryOp::BitwiseRightShift => 6,
    }
}

// ============================================================================
// IgpuContext Native Wave 10 Group 20 Implementations
// ============================================================================

impl IgpuContext {
    /// Packs `[batch_dims..., b1_strides..., b2_strides...]` as little-endian `u32` metadata on device.
    fn upload_cdist_batch_meta(
        &self,
        out_batch: &Shape,
        b1_strides: &[usize],
        b2_strides: &[usize],
    ) -> FireResult<Option<IgpuBuffer>> {
        let br = out_batch.rank();
        if br == 0 {
            return Ok(None);
        }
        let mut bytes = Vec::with_capacity(br * 3 * 4);
        for &d in out_batch.dims() {
            bytes.extend_from_slice(&to_u32(d, "cdist batch dim")?.to_le_bytes());
        }
        for &s in b1_strides {
            bytes.extend_from_slice(&to_u32(s, "cdist b1 batch stride")?.to_le_bytes());
        }
        for &s in b2_strides {
            bytes.extend_from_slice(&to_u32(s, "cdist b2 batch stride")?.to_le_bytes());
        }
        Ok(Some(self.pool.alloc_from_bytes(&bytes)?))
    }

    /// Runs `cdist` forward natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_cdist(
        &self,
        x1: TensorView<'_>,
        x2: TensorView<'_>,
        p: f64,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let spec = validate_cdist(&x1, &x2, p, "cdist")?;
        let dtype_code = float_dtype_code(x1.dtype)?;
        let out_numel = spec.out_shape.checked_numel()?;
        if out_numel == 0 || spec.m_cols == 0 {
            let out = self
                .pool
                .alloc_zeroed(checked_out_bytes(out_numel, x1.dtype, "cdist")?)?;
            return Ok((spec.out_shape, out, 0, true));
        }

        let (x1_mem, x1_off, _x1_tmp) = self.ensure_contiguous_igpu(x1)?;
        let (x2_mem, x2_off, _x2_tmp) = self.ensure_contiguous_igpu(x2)?;
        let meta_opt = self.upload_cdist_batch_meta(
            &spec.out_batch,
            spec.b1_strides.as_slice(),
            spec.b2_strides.as_slice(),
        )?;
        let meta_mem = match meta_opt.as_ref() {
            Some(buf) => require_raw_mem(buf)?,
            None => x1_mem,
        };

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x1.dtype, "cdist")?)?;
        let out_mem = require_raw_mem(&out)?;

        let br_u32 = to_u32(spec.out_batch.rank(), "cdist batch_rank")?;
        let bn_u32 = to_u32(spec.batch_numel, "cdist batch_numel")?;
        let p_u32 = to_u32(spec.p_rows, "cdist P")?;
        let r_u32 = to_u32(spec.r_rows, "cdist R")?;
        let m_u32 = to_u32(spec.m_cols, "cdist M")?;
        let (p_mode, p_val) = cdist_p_mode_and_val(p);

        let (cu, hit) = self.launch_cached_kernel(
            "cdist_fwd_float",
            CDIST_FWD_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x1_mem)?;
                ctx.set_arg_mem(k, 1, x2_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, meta_mem)?;
                ctx.set_arg_u32(k, 4, x1_off)?;
                ctx.set_arg_u32(k, 5, x2_off)?;
                ctx.set_arg_u32(k, 6, br_u32)?;
                ctx.set_arg_u32(k, 7, bn_u32)?;
                ctx.set_arg_u32(k, 8, p_u32)?;
                ctx.set_arg_u32(k, 9, r_u32)?;
                ctx.set_arg_u32(k, 10, m_u32)?;
                ctx.set_arg_u32(k, 11, p_mode)?;
                ctx.set_arg_f32(k, 12, p_val)?;
                ctx.set_arg_i32(k, 13, dtype_code)
            },
        )?;
        Ok((spec.out_shape, out, cu, hit))
    }

    /// Runs `cdist` backward `(grad_x1, grad_x2)` natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_cdist_backward(
        &self,
        grad_out: TensorView<'_>,
        x1: TensorView<'_>,
        x2: TensorView<'_>,
        dist: TensorView<'_>,
        p: f64,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let spec = validate_cdist_backward(&grad_out, &x1, &x2, &dist, p)?;
        let dtype_code = float_dtype_code(x1.dtype)?;
        let x1_numel = x1.shape.checked_numel()?;
        let x2_numel = x2.shape.checked_numel()?;
        let out_numel = spec.out_shape.checked_numel()?;
        if out_numel == 0 || spec.m_cols == 0 || p == 0.0 {
            let gx1 =
                self.pool
                    .alloc_zeroed(checked_out_bytes(x1_numel, x1.dtype, "cdist_backward")?)?;
            let gx2 =
                self.pool
                    .alloc_zeroed(checked_out_bytes(x2_numel, x2.dtype, "cdist_backward")?)?;
            return Ok((gx1, gx2, 0, true));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x1_mem, x1_off, _x1_tmp) = self.ensure_contiguous_igpu(x1)?;
        let (x2_mem, x2_off, _x2_tmp) = self.ensure_contiguous_igpu(x2)?;
        let (d_mem, d_off, _d_tmp) = self.ensure_contiguous_igpu(dist)?;
        let meta_opt = self.upload_cdist_batch_meta(
            &spec.out_batch,
            spec.b1_strides.as_slice(),
            spec.b2_strides.as_slice(),
        )?;
        let meta_mem = match meta_opt.as_ref() {
            Some(buf) => require_raw_mem(buf)?,
            None => x1_mem,
        };

        let br_u32 = to_u32(spec.out_batch.rank(), "cdist_bwd batch_rank")?;
        let bn_u32 = to_u32(spec.batch_numel, "cdist_bwd batch_numel")?;
        let p_u32 = to_u32(spec.p_rows, "cdist_bwd P")?;
        let r_u32 = to_u32(spec.r_rows, "cdist_bwd R")?;
        let m_u32 = to_u32(spec.m_cols, "cdist_bwd M")?;
        let (p_mode, p_val) = cdist_p_mode_and_val(p);

        let x1_bcast = spec.b1_shape.checked_numel()? != spec.batch_numel;
        let x2_bcast = spec.b2_shape.checked_numel()? != spec.batch_numel;

        let gx1_work = spec.batch_numel * spec.p_rows * spec.m_cols;
        let gx1_raw = if x1_bcast {
            self.pool
                .alloc_zeroed(checked_out_bytes(x1_numel, DType::F32, "cdist_backward")?)?
        } else {
            self.pool
                .alloc_uninit(checked_out_bytes(x1_numel, x1.dtype, "cdist_backward")?)?
        };
        let gx1_mem = require_raw_mem(&gx1_raw)?;
        let (cu1, hit1) = self.launch_cached_kernel(
            "cdist_bwd_x1_float",
            CDIST_BWD_SRC,
            &[gx1_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x1_mem)?;
                ctx.set_arg_mem(k, 2, x2_mem)?;
                ctx.set_arg_mem(k, 3, d_mem)?;
                ctx.set_arg_mem(k, 4, gx1_mem)?;
                ctx.set_arg_mem(k, 5, meta_mem)?;
                ctx.set_arg_u32(k, 6, g_off)?;
                ctx.set_arg_u32(k, 7, x1_off)?;
                ctx.set_arg_u32(k, 8, x2_off)?;
                ctx.set_arg_u32(k, 9, d_off)?;
                ctx.set_arg_u32(k, 10, br_u32)?;
                ctx.set_arg_u32(k, 11, bn_u32)?;
                ctx.set_arg_u32(k, 12, p_u32)?;
                ctx.set_arg_u32(k, 13, r_u32)?;
                ctx.set_arg_u32(k, 14, m_u32)?;
                ctx.set_arg_u32(k, 15, p_mode)?;
                ctx.set_arg_f32(k, 16, p_val)?;
                ctx.set_arg_u32(k, 17, u32::from(x1_bcast))?;
                ctx.set_arg_i32(k, 18, dtype_code)
            },
        )?;
        let gx1 = if x1_bcast && x1.dtype != DType::F32 {
            let (casted, _, _) = self.cast_f32_to_dtype(&gx1_raw, x1_numel, x1.dtype)?;
            casted
        } else {
            gx1_raw
        };

        let gx2_work = spec.batch_numel * spec.r_rows * spec.m_cols;
        let gx2_raw = if x2_bcast {
            self.pool
                .alloc_zeroed(checked_out_bytes(x2_numel, DType::F32, "cdist_backward")?)?
        } else {
            self.pool
                .alloc_uninit(checked_out_bytes(x2_numel, x2.dtype, "cdist_backward")?)?
        };
        let gx2_mem = require_raw_mem(&gx2_raw)?;
        let (cu2, hit2) = self.launch_cached_kernel(
            "cdist_bwd_x2_float",
            CDIST_BWD_SRC,
            &[gx2_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x1_mem)?;
                ctx.set_arg_mem(k, 2, x2_mem)?;
                ctx.set_arg_mem(k, 3, d_mem)?;
                ctx.set_arg_mem(k, 4, gx2_mem)?;
                ctx.set_arg_mem(k, 5, meta_mem)?;
                ctx.set_arg_u32(k, 6, g_off)?;
                ctx.set_arg_u32(k, 7, x1_off)?;
                ctx.set_arg_u32(k, 8, x2_off)?;
                ctx.set_arg_u32(k, 9, d_off)?;
                ctx.set_arg_u32(k, 10, br_u32)?;
                ctx.set_arg_u32(k, 11, bn_u32)?;
                ctx.set_arg_u32(k, 12, p_u32)?;
                ctx.set_arg_u32(k, 13, r_u32)?;
                ctx.set_arg_u32(k, 14, m_u32)?;
                ctx.set_arg_u32(k, 15, p_mode)?;
                ctx.set_arg_f32(k, 16, p_val)?;
                ctx.set_arg_u32(k, 17, u32::from(x2_bcast))?;
                ctx.set_arg_i32(k, 18, dtype_code)
            },
        )?;
        let gx2 = if x2_bcast && x2.dtype != DType::F32 {
            let (casted, _, _) = self.cast_f32_to_dtype(&gx2_raw, x2_numel, x2.dtype)?;
            casted
        } else {
            gx2_raw
        };

        Ok((gx1, gx2, cu1 + cu2, hit1 && hit2))
    }

    /// Runs `searchsorted` natively on OpenCL iGPU for `F32`/`F16`/`BF16` and `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_searchsorted(
        &self,
        boundaries: TensorView<'_>,
        values: TensorView<'_>,
        right: bool,
        out_int32: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let spec = validate_searchsorted(&boundaries, &values, out_int32)?;
        let b_code = igpu_scalar_dtype_code(boundaries.dtype)?;
        let v_code = igpu_scalar_dtype_code(values.dtype)?;
        let total_vals = values.shape.checked_numel()?;
        if total_vals == 0 || spec.seq_len == 0 {
            let out = self.pool.alloc_zeroed(checked_out_bytes(
                total_vals,
                spec.out_dtype,
                "searchsorted",
            )?)?;
            return Ok((out, 0, true));
        }

        let (b_mem, b_off, _b_tmp) = self.ensure_contiguous_igpu(boundaries)?;
        let (v_mem, v_off, _v_tmp) = self.ensure_contiguous_igpu(values)?;
        let out = self.pool.alloc_uninit(checked_out_bytes(
            total_vals,
            spec.out_dtype,
            "searchsorted",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let seq_u32 = to_u32(spec.seq_len, "searchsorted seq_len")?;
        let vpr_u32 = to_u32(spec.vals_per_row.max(1), "searchsorted vals_per_row")?;
        let tot_u32 = to_u32(total_vals, "searchsorted total_vals")?;

        let (cu, hit) = self.launch_cached_kernel(
            "searchsorted_any",
            SEARCHSORTED_SRC,
            &[total_vals],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, b_mem)?;
                ctx.set_arg_mem(k, 1, v_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, b_off)?;
                ctx.set_arg_u32(k, 4, v_off)?;
                ctx.set_arg_u32(k, 5, seq_u32)?;
                ctx.set_arg_u32(k, 6, vpr_u32)?;
                ctx.set_arg_u32(k, 7, tot_u32)?;
                ctx.set_arg_u32(k, 8, u32::from(spec.boundaries_is_1d))?;
                ctx.set_arg_u32(k, 9, u32::from(right))?;
                ctx.set_arg_u32(k, 10, u32::from(out_int32))?;
                ctx.set_arg_i32(k, 11, b_code)?;
                ctx.set_arg_i32(k, 12, v_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Computes `[lo, hi]` auto-range natively on OpenCL iGPU via work-group min-max reduction.
    fn compute_igpu_auto_range(
        &self,
        x_mem: crate::igpu::ffi::ClMem,
        x_off: u32,
        numel: usize,
        dtype_code: i32,
        degenerate_pad: f32,
        op: &str,
    ) -> FireResult<(f32, f32, u64, bool)> {
        if numel == 0 {
            return Ok((0.0, 1.0, 0, true));
        }
        let wg = self.reduce_wg_size(numel);
        let num_groups = numel.div_ceil(wg * 4).clamp(1, 64);
        let partials = self.pool.alloc_zeroed(num_groups * 16)?;
        let part_mem = require_raw_mem(&partials)?;
        let n_u32 = to_u32(numel, "hist_minmax numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "hist_minmax_stage1",
            HIST_MINMAX_SRC,
            &[num_groups * wg],
            Some(&[wg]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, part_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_i32(k, 4, dtype_code)
            },
        )?;
        let bytes = partials.read_to_host_bytes()?;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let mut has_fin = false;
        let mut has_inf = false;
        for g in 0..num_groups {
            let base = g * 16;
            if base + 16 > bytes.len() {
                return Err(FireError::BackendError(format!(
                    "{op}: short read from iGPU minmax partials"
                )));
            }
            let g_min = f32::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ]);
            let g_max = f32::from_le_bytes([
                bytes[base + 4],
                bytes[base + 5],
                bytes[base + 6],
                bytes[base + 7],
            ]);
            let g_fin = u32::from_le_bytes([
                bytes[base + 8],
                bytes[base + 9],
                bytes[base + 10],
                bytes[base + 11],
            ]);
            let g_inf = u32::from_le_bytes([
                bytes[base + 12],
                bytes[base + 13],
                bytes[base + 14],
                bytes[base + 15],
            ]);
            if g_inf != 0 {
                has_inf = true;
            }
            if g_fin != 0 {
                if !has_fin || g_min < lo {
                    lo = g_min;
                }
                if !has_fin || g_max > hi {
                    hi = g_max;
                }
                has_fin = true;
            }
        }
        if has_inf {
            return Err(FireError::InvalidArgument(format!(
                "{op}: input contains non-finite value, cannot infer finite histogram range"
            )));
        }
        if !has_fin {
            return Err(FireError::InvalidArgument(format!(
                "{op}: input contains only NaN values, cannot infer finite histogram range"
            )));
        }
        if lo == hi {
            Ok((lo - degenerate_pad, hi + degenerate_pad, cu, hit))
        } else {
            Ok((lo, hi, cu, hit))
        }
    }

    /// Computes exact 64-bit integer `[lo_i, hi_i]` min/max on OpenCL iGPU without `f32` truncation.
    fn compute_igpu_auto_range_int(
        &self,
        x_mem: crate::igpu::ffi::ClMem,
        x_off: u32,
        numel: usize,
        dtype_code: i32,
    ) -> FireResult<(i64, i64, u64, bool)> {
        let wg = self.reduce_wg_size(numel);
        let num_groups = numel.div_ceil(wg * 4).clamp(1, 64);
        let partials = self.pool.alloc_zeroed(num_groups * 24)?;
        let part_mem = require_raw_mem(&partials)?;
        let n_u32 = to_u32(numel, "hist_minmax_int numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "hist_minmax_int_stage1",
            HIST_MINMAX_SRC,
            &[num_groups * wg],
            Some(&[wg]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, part_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_i32(k, 4, dtype_code)
            },
        )?;
        let bytes = partials.read_to_host_bytes()?;
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        let mut has_any = false;
        for g in 0..num_groups {
            let base = g * 24;
            if base + 24 > bytes.len() {
                return Err(FireError::BackendError(
                    "histc: short read from iGPU integer minmax partials".into(),
                ));
            }
            let g_min = i64::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
                bytes[base + 4],
                bytes[base + 5],
                bytes[base + 6],
                bytes[base + 7],
            ]);
            let g_max = i64::from_le_bytes([
                bytes[base + 8],
                bytes[base + 9],
                bytes[base + 10],
                bytes[base + 11],
                bytes[base + 12],
                bytes[base + 13],
                bytes[base + 14],
                bytes[base + 15],
            ]);
            let g_any = i64::from_le_bytes([
                bytes[base + 16],
                bytes[base + 17],
                bytes[base + 18],
                bytes[base + 19],
                bytes[base + 20],
                bytes[base + 21],
                bytes[base + 22],
                bytes[base + 23],
            ]);
            if g_any != 0 {
                if dtype_code == 13 {
                    let g_min_u = g_min as u64;
                    let g_max_u = g_max as u64;
                    if !has_any || g_min_u < (lo as u64) {
                        lo = g_min;
                    }
                    if !has_any || g_max_u > (hi as u64) {
                        hi = g_max;
                    }
                } else {
                    if !has_any || g_min < lo {
                        lo = g_min;
                    }
                    if !has_any || g_max > hi {
                        hi = g_max;
                    }
                }
                has_any = true;
            }
        }
        Ok((lo, hi, cu, hit))
    }

    /// Runs `histc` natively on OpenCL iGPU (`cpu_fallback_ops == 0`) for `F32`/`F16`/`BF16`
    /// and integer dtypes (`I8`/`U8`/`I32`/`I64`) without `I32`/`I64` -> `f32` truncation.
    pub(crate) fn run_histc(
        &self,
        input: TensorView<'_>,
        bins: usize,
        min: f64,
        max: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_histc(&input, bins, min, max)?;
        let dtype_code = igpu_scalar_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        if numel == 0 {
            let out = self
                .pool
                .alloc_zeroed(checked_out_bytes(bins, input.dtype, "histc")?)?;
            return Ok((out, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let mut total_cu = 0u64;
        let mut all_hit = true;
        let counts = self
            .pool
            .alloc_zeroed(checked_out_bytes(bins, DType::I32, "histc")?)?;
        let counts_mem = require_raw_mem(&counts)?;
        let n_u32 = to_u32(numel, "histc numel")?;
        let bins_u32 = to_u32(bins, "histc bins")?;

        if input.dtype.is_integer() {
            let exact_int_bounds = if min == max {
                let (lo_i, hi_i, cu, hit) =
                    self.compute_igpu_auto_range_int(x_mem, x_off, numel, dtype_code)?;
                total_cu += cu;
                all_hit &= hit;
                Some((lo_i, hi_i))
            } else if input.dtype == DType::U64 {
                if min >= 0.0
                    && max >= 0.0
                    && min.fract() == 0.0
                    && max.fract() == 0.0
                    && max < 18_446_744_073_709_551_616.0
                {
                    Some(((min as u64) as i64, (max as u64) as i64))
                } else {
                    None
                }
            } else if let (Some(lo_i), Some(hi_i)) = (f64_to_exact_i64(min), f64_to_exact_i64(max))
            {
                Some((lo_i, hi_i))
            } else {
                None
            };

            if let Some((lo_i, hi_i)) = exact_int_bounds {
                let (cu1, hit1) = self.launch_cached_kernel(
                    "histc_count_int",
                    HISTC_SRC,
                    &[numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, counts_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, n_u32)?;
                        ctx.set_arg_u32(k, 4, bins_u32)?;
                        ctx.set_arg_i64(k, 5, lo_i)?;
                        ctx.set_arg_i64(k, 6, hi_i)?;
                        ctx.set_arg_i32(k, 7, dtype_code)
                    },
                )?;
                total_cu += cu1;
                all_hit &= hit1;
            } else if matches!(input.dtype, DType::I8 | DType::U8 | DType::I16 | DType::U16)
                && f32_range_fits(min, max)
            {
                let (cu1, hit1) = self.launch_cached_kernel(
                    "histc_count_any",
                    HISTC_SRC,
                    &[numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, counts_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, n_u32)?;
                        ctx.set_arg_u32(k, 4, bins_u32)?;
                        ctx.set_arg_f32(k, 5, min as f32)?;
                        ctx.set_arg_f32(k, 6, max as f32)?;
                        ctx.set_arg_i32(k, 7, dtype_code)
                    },
                )?;
                total_cu += cu1;
                all_hit &= hit1;
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "histc iGPU: range [{min}, {max}] requires CPU f64 precision for {}",
                    input.dtype
                )));
            }
        } else {
            let (lo, hi) = if min == max {
                let (l, h, cu, hit) =
                    self.compute_igpu_auto_range(x_mem, x_off, numel, dtype_code, 1.0, "histc")?;
                total_cu += cu;
                all_hit &= hit;
                (l, h)
            } else {
                if !f32_range_fits(min, max) {
                    return Err(FireError::InvalidArgument(format!(
                        "histc iGPU: range [{min}, {max}] overflows f32 precision"
                    )));
                }
                (min as f32, max as f32)
            };

            let (cu1, hit1) = self.launch_cached_kernel(
                "histc_count_any",
                HISTC_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, counts_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, bins_u32)?;
                    ctx.set_arg_f32(k, 5, lo)?;
                    ctx.set_arg_f32(k, 6, hi)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            total_cu += cu1;
            all_hit &= hit1;
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(bins, input.dtype, "histc")?)?;
        let out_mem = require_raw_mem(&out)?;
        let (cu2, hit2) =
            self.launch_cached_kernel("histc_cast_counts", HISTC_SRC, &[bins], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, counts_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, bins_u32)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            })?;
        total_cu += cu2;
        all_hit &= hit2;
        Ok((out, total_cu, all_hit))
    }

    /// Runs `histogram` natively on OpenCL iGPU (`cpu_fallback_ops == 0`) for `F32`/`F16`/`BF16`.
    pub(crate) fn run_histogram(
        &self,
        input: TensorView<'_>,
        bin_edges: Option<TensorView<'_>>,
        num_bins: usize,
        range: Option<(f64, f64)>,
        weight: Option<TensorView<'_>>,
        density: bool,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let b_count =
            validate_histogram(&input, bin_edges.as_ref(), num_bins, range, weight.as_ref())?;
        let dtype_code = float_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        let b_u32 = to_u32(b_count, "histogram num_bins")?;
        let mut total_cu = 0u64;
        let mut all_hit = true;

        let x_contig = if numel > 0 {
            Some(self.ensure_contiguous_igpu(input)?)
        } else {
            None
        };

        // 1. Build or validate+copy `edges_buf` (`[b_count + 1]` contiguous in `input.dtype`).
        let edges_buf = if let Some(ev) = bin_edges {
            let (e_mem, e_off, e_tmp) = self.ensure_contiguous_igpu(ev)?;
            let err_buf = self.pool.alloc_zeroed(4)?;
            let err_mem = require_raw_mem(&err_buf)?;
            let n_edges_u32 = to_u32(b_count + 1, "histogram num_edges")?;
            let (cu, hit) = self.launch_cached_kernel(
                "hist_validate_edges",
                HISTOGRAM_SRC,
                &[b_count + 1],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, e_mem)?;
                    ctx.set_arg_mem(k, 1, err_mem)?;
                    ctx.set_arg_u32(k, 2, e_off)?;
                    ctx.set_arg_u32(k, 3, n_edges_u32)?;
                    ctx.set_arg_i32(k, 4, dtype_code)
                },
            )?;
            total_cu += cu;
            all_hit &= hit;
            let flag_bytes = err_buf.read_to_host_bytes()?;
            let flag = if flag_bytes.len() >= 4 {
                u32::from_le_bytes([flag_bytes[0], flag_bytes[1], flag_bytes[2], flag_bytes[3]])
            } else {
                0
            };
            if (flag & 1u32) != 0 {
                return Err(FireError::InvalidArgument(
                    "histogram: bin_edges must be finite".into(),
                ));
            }
            if (flag & 2u32) != 0 {
                return Err(FireError::InvalidArgument(
                    "histogram: bin_edges must be monotonically increasing".into(),
                ));
            }
            if let Some(owned) = e_tmp {
                owned
            } else {
                let Some((copied, cu_c, hit_c)) = self.materialize_contiguous(ev)? else {
                    return Err(FireError::BackendError(
                        "histogram: failed to materialize bin_edges on iGPU".into(),
                    ));
                };
                total_cu += cu_c;
                all_hit &= hit_c;
                copied
            }
        } else {
            let (lo, hi) = match range {
                Some((rmin, rmax)) => {
                    let (lo64, hi64) = if rmin == rmax {
                        (rmin - 0.5, rmax + 0.5)
                    } else {
                        (rmin, rmax)
                    };
                    if !f32_range_fits(lo64, hi64) {
                        return Err(FireError::InvalidArgument(format!(
                            "histogram iGPU: range [{rmin}, {rmax}] overflows f32 precision"
                        )));
                    }
                    (lo64 as f32, hi64 as f32)
                }
                None => {
                    if let Some((xm, xoff, _)) = x_contig.as_ref() {
                        let (l, h, cu, hit) = self.compute_igpu_auto_range(
                            *xm,
                            *xoff,
                            numel,
                            dtype_code,
                            0.5,
                            "histogram",
                        )?;
                        total_cu += cu;
                        all_hit &= hit;
                        (l, h)
                    } else {
                        (0.0f32, 1.0f32)
                    }
                }
            };
            let eb = self.pool.alloc_uninit(checked_out_bytes(
                b_count + 1,
                input.dtype,
                "histogram",
            )?)?;
            let eb_mem = require_raw_mem(&eb)?;
            let (cu, hit) = self.launch_cached_kernel(
                "hist_linspace_edges",
                HISTOGRAM_SRC,
                &[b_count + 1],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, eb_mem)?;
                    ctx.set_arg_u32(k, 1, b_u32)?;
                    ctx.set_arg_f32(k, 2, lo)?;
                    ctx.set_arg_f32(k, 3, hi)?;
                    ctx.set_arg_i32(k, 4, dtype_code)
                },
            )?;
            total_cu += cu;
            all_hit &= hit;
            eb
        };
        let edges_mem = require_raw_mem(&edges_buf)?;

        // 2. Accumulate weighted/unweighted bin counts in F32.
        let hist_f32 =
            self.pool
                .alloc_zeroed(checked_out_bytes(b_count, DType::F32, "histogram")?)?;
        let hist_f32_mem = require_raw_mem(&hist_f32)?;

        if let Some((x_mem, x_off, _x_tmp)) = x_contig {
            let w_contig = match weight {
                Some(wv) => Some(self.ensure_contiguous_igpu(wv)?),
                None => None,
            };
            let (w_mem, w_off, has_w) = match w_contig.as_ref() {
                Some((wm, woff, _)) => (*wm, *woff, 1u32),
                None => (x_mem, 0u32, 0u32),
            };
            let n_u32 = to_u32(numel, "histogram numel")?;
            let (cu, hit) = self.launch_cached_kernel(
                "hist_accum_edges",
                HISTOGRAM_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, edges_mem)?;
                    ctx.set_arg_mem(k, 2, w_mem)?;
                    ctx.set_arg_mem(k, 3, hist_f32_mem)?;
                    ctx.set_arg_u32(k, 4, x_off)?;
                    ctx.set_arg_u32(k, 5, 0)?;
                    ctx.set_arg_u32(k, 6, w_off)?;
                    ctx.set_arg_u32(k, 7, n_u32)?;
                    ctx.set_arg_u32(k, 8, b_u32)?;
                    ctx.set_arg_u32(k, 9, has_w)?;
                    ctx.set_arg_i32(k, 10, dtype_code)
                },
            )?;
            total_cu += cu;
            all_hit &= hit;
        }

        // 3. Apply density normalization (with fused target dtype store) or cast counts to dtype.
        let hist_out = if density {
            let out =
                self.pool
                    .alloc_uninit(checked_out_bytes(b_count, input.dtype, "histogram")?)?;
            let out_mem = require_raw_mem(&out)?;
            let (cu, hit) = self.launch_cached_kernel(
                "hist_apply_density",
                HISTOGRAM_SRC,
                &[b_count],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, hist_f32_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_mem(k, 2, edges_mem)?;
                    ctx.set_arg_u32(k, 3, 0)?;
                    ctx.set_arg_u32(k, 4, b_u32)?;
                    ctx.set_arg_i32(k, 5, dtype_code)
                },
            )?;
            total_cu += cu;
            all_hit &= hit;
            out
        } else if input.dtype == DType::F32 {
            hist_f32
        } else {
            let (casted, cu, hit) = self.cast_f32_to_dtype(&hist_f32, b_count, input.dtype)?;
            total_cu += cu;
            all_hit &= hit;
            casted
        };
        Ok((hist_out, edges_buf, total_cu, all_hit))
    }

    /// Runs `isin` natively on OpenCL iGPU for `F32`/`F16`/`BF16` and `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_isin(
        &self,
        elements: TensorView<'_>,
        test_elements: TensorView<'_>,
        invert: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_real_scalar_dtype(elements.dtype, "isin")?;
        ensure_real_scalar_dtype(test_elements.dtype, "isin")?;
        let e_code = igpu_scalar_dtype_code(elements.dtype)?;
        let t_code = igpu_scalar_dtype_code(test_elements.dtype)?;
        let n = elements.shape.checked_numel()?;
        if n == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let m = test_elements.shape.checked_numel()?;
        if m == 0 {
            if !invert {
                return Ok((self.pool.alloc_zeroed(n)?, 0, true));
            }
            let out = self.pool.alloc_uninit(n)?;
            let out_mem = require_raw_mem(&out)?;
            let n_u32 = to_u32(n, "isin fill numel")?;
            let (cu, hit) =
                self.launch_cached_kernel("fill_u8_val", ISIN_SRC, &[n], None, |ctx, k| {
                    ctx.set_arg_mem(k, 0, out_mem)?;
                    ctx.set_arg_u32(k, 1, n_u32)?;
                    ctx.set_arg_u32(k, 2, 1u32)
                })?;
            return Ok((out, cu, hit));
        }
        let (e_mem, e_off, _e_tmp) = self.ensure_contiguous_igpu(elements)?;
        let (t_mem, t_off, _t_tmp) = self.ensure_contiguous_igpu(test_elements)?;
        let out = self.pool.alloc_uninit(n)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(n, "isin n")?;
        let m_u32 = to_u32(m, "isin m")?;
        let (cu, hit) = self.launch_cached_kernel("isin_any", ISIN_SRC, &[n], None, |ctx, k| {
            ctx.set_arg_mem(k, 0, e_mem)?;
            ctx.set_arg_mem(k, 1, t_mem)?;
            ctx.set_arg_mem(k, 2, out_mem)?;
            ctx.set_arg_u32(k, 3, e_off)?;
            ctx.set_arg_u32(k, 4, t_off)?;
            ctx.set_arg_u32(k, 5, n_u32)?;
            ctx.set_arg_u32(k, 6, m_u32)?;
            ctx.set_arg_u32(k, 7, u32::from(invert))?;
            ctx.set_arg_i32(k, 8, e_code)?;
            ctx.set_arg_i32(k, 9, t_code)
        })?;
        Ok((out, cu, hit))
    }

    /// Runs `cummax`/`cummin` forward natively on OpenCL iGPU for float and int/bool dtypes.
    pub(crate) fn run_cummax_or_cummin(
        &self,
        input: TensorView<'_>,
        dim: usize,
        is_max: bool,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = if is_max { "cummax" } else { "cummin" };
        ensure_real_scalar_dtype(input.dtype, op)?;
        validate_dim_or_scalar(input.shape, dim, op)?;
        let dtype_code = igpu_scalar_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        if numel == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let (outer, axis_len, inner) = if input.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let dims = input.shape.dims();
            (
                dims[..dim].iter().copied().product(),
                dims[dim],
                dims[dim + 1..].iter().copied().product(),
            )
        };
        let slices = outer * inner;

        let vals_out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, input.dtype, op)?)?;
        let idx_out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, DType::I64, op)?)?;
        let v_mem = require_raw_mem(&vals_out)?;
        let i_mem = require_raw_mem(&idx_out)?;

        let o_u32 = to_u32(outer, "cumextremum outer")?;
        let a_u32 = to_u32(axis_len, "cumextremum axis_len")?;
        let in_u32 = to_u32(inner, "cumextremum inner")?;

        let (cu, hit) = self.launch_cached_kernel(
            "cumextremum_fwd_any",
            CUMEXTREMUM_FWD_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, v_mem)?;
                ctx.set_arg_mem(k, 2, i_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, o_u32)?;
                ctx.set_arg_u32(k, 5, a_u32)?;
                ctx.set_arg_u32(k, 6, in_u32)?;
                ctx.set_arg_u32(k, 7, u32::from(is_max))?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        Ok((vals_out, idx_out, cu, hit))
    }

    /// Runs `cummax`/`cummin` backward natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_cumextremum_backward(
        &self,
        grad_values: TensorView<'_>,
        indices: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_cumextremum_backward(&grad_values, &indices, dim)?;
        let dtype_code = float_dtype_code(grad_values.dtype)?;
        let idx_i64 = index_is_i64(indices.dtype, "cumextremum_backward")?;
        let numel = grad_values.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_values)?;
        let (i_mem, i_off, _i_tmp) = self.ensure_contiguous_igpu(indices)?;
        let (outer, axis_len, inner) = if grad_values.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let dims = grad_values.shape.dims();
            (
                dims[..dim].iter().copied().product(),
                dims[dim],
                dims[dim + 1..].iter().copied().product(),
            )
        };
        let slices = outer * inner;

        let grad_acc = self.pool.alloc_zeroed(checked_out_bytes(
            numel,
            DType::F32,
            "cumextremum_backward",
        )?)?;
        let acc_mem = require_raw_mem(&grad_acc)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let o_u32 = to_u32(outer, "cumextremum_bwd outer")?;
        let a_u32 = to_u32(axis_len, "cumextremum_bwd axis_len")?;
        let in_u32 = to_u32(inner, "cumextremum_bwd inner")?;

        let (mut cu, mut hit) = self.launch_cached_kernel(
            "cumextremum_bwd_f32acc",
            CUMEXTREMUM_BWD_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, i_mem)?;
                ctx.set_arg_mem(k, 2, acc_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, g_off)?;
                ctx.set_arg_u32(k, 5, i_off)?;
                ctx.set_arg_u32(k, 6, o_u32)?;
                ctx.set_arg_u32(k, 7, a_u32)?;
                ctx.set_arg_u32(k, 8, in_u32)?;
                ctx.set_arg_i32(k, 9, idx_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        let oob_bytes = oob_buf.read_to_host_bytes()?;
        if oob_bytes.len() >= 4
            && u32::from_le_bytes([oob_bytes[0], oob_bytes[1], oob_bytes[2], oob_bytes[3]]) != 0
        {
            return Err(FireError::OutOfBounds(format!(
                "cumextremum_backward: index out of bounds for dim {dim} of size {axis_len}"
            )));
        }

        if grad_values.dtype == DType::F32 {
            Ok((grad_acc, cu, hit))
        } else {
            let (casted, c_cu, c_hit) =
                self.cast_f32_to_dtype(&grad_acc, numel, grad_values.dtype)?;
            cu += c_cu;
            hit &= c_hit;
            Ok((casted, cu, hit))
        }
    }

    /// Runs `logcumsumexp` forward natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_logcumsumexp(
        &self,
        input: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_float_dtype(input.dtype, "logcumsumexp")?;
        validate_dim_or_scalar(input.shape, dim, "logcumsumexp")?;
        let dtype_code = float_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let (outer, axis_len, inner) = if input.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let dims = input.shape.dims();
            (
                dims[..dim].iter().copied().product(),
                dims[dim],
                dims[dim + 1..].iter().copied().product(),
            )
        };
        let slices = outer * inner;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, input.dtype, "logcumsumexp")?)?;
        let out_mem = require_raw_mem(&out)?;
        let o_u32 = to_u32(outer, "logcumsumexp outer")?;
        let a_u32 = to_u32(axis_len, "logcumsumexp axis_len")?;
        let in_u32 = to_u32(inner, "logcumsumexp inner")?;

        let (cu, hit) = self.launch_cached_kernel(
            "logcumsumexp_fwd_float",
            LOGCUMSUMEXP_FWD_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, o_u32)?;
                ctx.set_arg_u32(k, 4, a_u32)?;
                ctx.set_arg_u32(k, 5, in_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `logcumsumexp` backward natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_logcumsumexp_backward(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        out_fwd: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_logcumsumexp_backward(&grad_out, &input, &out_fwd, dim)?;
        let dtype_code = float_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let (o_mem, o_off, _o_tmp) = self.ensure_contiguous_igpu(out_fwd)?;
        let (outer, axis_len, inner) = if input.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let dims = input.shape.dims();
            (
                dims[..dim].iter().copied().product(),
                dims[dim],
                dims[dim + 1..].iter().copied().product(),
            )
        };
        let slices = outer * inner;

        let grad_in = self.pool.alloc_uninit(checked_out_bytes(
            numel,
            input.dtype,
            "logcumsumexp_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;
        let out_u32 = to_u32(outer, "logcumsumexp_bwd outer")?;
        let ax_u32 = to_u32(axis_len, "logcumsumexp_bwd axis_len")?;
        let in_u32 = to_u32(inner, "logcumsumexp_bwd inner")?;

        let (cu, hit) = self.launch_cached_kernel(
            "logcumsumexp_bwd_float",
            LOGCUMSUMEXP_BWD_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, o_mem)?;
                ctx.set_arg_mem(k, 3, gi_mem)?;
                ctx.set_arg_u32(k, 4, g_off)?;
                ctx.set_arg_u32(k, 5, x_off)?;
                ctx.set_arg_u32(k, 6, o_off)?;
                ctx.set_arg_u32(k, 7, out_u32)?;
                ctx.set_arg_u32(k, 8, ax_u32)?;
                ctx.set_arg_u32(k, 9, in_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    /// Runs broadcasted `CompFloatBinaryOp` (`Hypot`, `Copysign`, `Nextafter`, `Heaviside`)
    /// natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_comp_float_binary(
        &self,
        op: CompFloatBinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op:?}: dtype mismatch ({} vs {})",
                a.dtype, b.dtype
            )));
        }
        let dtype_code = float_dtype_code(a.dtype)?;
        let out_shape = Shape::broadcast(a.shape, b.shape)?;
        let a_strides = a.strides.expand(a.shape, &out_shape)?;
        let b_strides = b.strides.expand(b.shape, &out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let elem_size = a.dtype.byte_size();
        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, &out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, &out_shape, &b_strides, elem_size, b_buf.len())?;

        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, a.dtype, "comp_float_binary")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "comp_float_binary numel")?;
        let code = comp_float_op_code(op);

        let dense_same = a.shape == &out_shape
            && b.shape == &out_shape
            && a.is_contiguous()
            && b.is_contiguous();
        if dense_same {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "comp_float_binary a_off")?;
            let b_off = to_u32(b.offset, "comp_float_binary b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "comp_float_bin_dense",
                COMP_FLOAT_BIN_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, code)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "comp_float_binary a_off")?;
            let b_off = to_u32(b.offset, "comp_float_binary b_off")?;
            let rank = to_u32(out_shape.rank(), "comp_float_binary rank")?;
            let dims8 = pack_u32_8(out_shape.dims(), "comp_float_binary dims")?;
            let as8 = pack_u32_8(a_strides.as_slice(), "comp_float_binary a_strides")?;
            let bs8 = pack_u32_8(b_strides.as_slice(), "comp_float_binary b_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "comp_float_bin_bcast",
                COMP_FLOAT_BIN_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, a_off)?;
                    ctx.set_arg_u32(k, 6, b_off)?;
                    ctx.set_arg_u32(k, 7, code)?;
                    ctx.set_arg_i32(k, 8, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (9 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (17 + i) as u32, as8[i])?;
                        ctx.set_arg_u32(k, (25 + i) as u32, bs8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (a_mat, _, _) =
            self.strided_copy_any(a_buf, elem_size, a.offset, &out_shape, &a_strides)?;
        let (b_mat, _, _) =
            self.strided_copy_any(b_buf, elem_size, b.offset, &out_shape, &b_strides)?;
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu, hit) = self.launch_cached_kernel(
            "comp_float_bin_dense",
            COMP_FLOAT_BIN_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, code)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `frexp` natively on OpenCL iGPU for `F32`/`F16`/`BF16`, returning `(mantissa, exp [I32])`.
    pub(crate) fn run_frexp(
        &self,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let mant = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, "frexp")?)?;
        let exp_buf = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, DType::I32, "frexp")?)?;
        let m_mem = require_raw_mem(&mant)?;
        let e_mem = require_raw_mem(&exp_buf)?;
        let n_u32 = to_u32(numel, "frexp numel")?;

        let (cu, hit) =
            self.launch_cached_kernel("frexp_float", FREXP_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, m_mem)?;
                ctx.set_arg_mem(k, 2, e_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, n_u32)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            })?;
        Ok((mant, exp_buf, cu, hit))
    }

    /// Runs broadcasted `ldexp(x, exp)` natively on OpenCL iGPU for `x` in `F32`/`F16`/`BF16`
    /// and `exp` in `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_ldexp(
        &self,
        x: TensorView<'_>,
        exp: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let x_code = float_dtype_code(x.dtype)?;
        ensure_int_or_bool_dtype(exp.dtype, "ldexp")?;
        let e_code = igpu_scalar_dtype_code(exp.dtype)?;
        let out_shape = Shape::broadcast(x.shape, exp.shape)?;
        let x_strides = x.strides.expand(x.shape, &out_shape)?;
        let e_strides = exp.strides.expand(exp.shape, &out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        let e_buf = require_igpu_buf(&exp)?;
        validate_view_bounds(
            x.offset,
            &out_shape,
            &x_strides,
            x.dtype.byte_size(),
            x_buf.len(),
        )?;
        validate_view_bounds(
            exp.offset,
            &out_shape,
            &e_strides,
            exp.dtype.byte_size(),
            e_buf.len(),
        )?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, "ldexp")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "ldexp numel")?;

        let dense_same = x.shape == &out_shape
            && exp.shape == &out_shape
            && x.is_contiguous()
            && exp.is_contiguous();
        if dense_same {
            let x_mem = require_raw_mem(x_buf)?;
            let e_mem = require_raw_mem(e_buf)?;
            let x_off = to_u32(x.offset, "ldexp x_off")?;
            let e_off = to_u32(exp.offset, "ldexp e_off")?;
            let (cu, hit) =
                self.launch_cached_kernel("ldexp_dense", LDEXP_SRC, &[numel], None, |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, e_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, e_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_i32(k, 6, x_code)?;
                    ctx.set_arg_i32(k, 7, e_code)
                })?;
            return Ok((out_shape, out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let x_mem = require_raw_mem(x_buf)?;
            let e_mem = require_raw_mem(e_buf)?;
            let x_off = to_u32(x.offset, "ldexp x_off")?;
            let e_off = to_u32(exp.offset, "ldexp e_off")?;
            let rank = to_u32(out_shape.rank(), "ldexp rank")?;
            let dims8 = pack_u32_8(out_shape.dims(), "ldexp dims")?;
            let xs8 = pack_u32_8(x_strides.as_slice(), "ldexp x_strides")?;
            let es8 = pack_u32_8(e_strides.as_slice(), "ldexp e_strides")?;
            let (cu, hit) =
                self.launch_cached_kernel("ldexp_bcast", LDEXP_SRC, &[numel], None, |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, e_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, e_off)?;
                    ctx.set_arg_i32(k, 7, x_code)?;
                    ctx.set_arg_i32(k, 8, e_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (9 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (17 + i) as u32, xs8[i])?;
                        ctx.set_arg_u32(k, (25 + i) as u32, es8[i])?;
                    }
                    Ok(())
                })?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mat, _, _) =
            self.strided_copy_any(x_buf, x.dtype.byte_size(), x.offset, &out_shape, &x_strides)?;
        let (e_mat, _, _) = self.strided_copy_any(
            e_buf,
            exp.dtype.byte_size(),
            exp.offset,
            &out_shape,
            &e_strides,
        )?;
        let x_mem = require_raw_mem(&x_mat)?;
        let e_mem = require_raw_mem(&e_mat)?;
        let (cu, hit) =
            self.launch_cached_kernel("ldexp_dense", LDEXP_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, e_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_i32(k, 6, x_code)?;
                ctx.set_arg_i32(k, 7, e_code)
            })?;
        Ok((out_shape, out, cu, hit))
    }

    /// Shared launcher for broadcasted integer/bitwise binary ops (`code 0..=6`) and wrapping
    /// integer subtraction (`code 7`).
    fn run_comp_int_bin_code(
        &self,
        code: u32,
        op_name: &str,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = igpu_scalar_dtype_code(a.dtype)?;
        let out_shape = Shape::broadcast(a.shape, b.shape)?;
        let a_strides = a.strides.expand(a.shape, &out_shape)?;
        let b_strides = b.strides.expand(b.shape, &out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let elem_size = a.dtype.byte_size();
        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, &out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, &out_shape, &b_strides, elem_size, b_buf.len())?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, a.dtype, op_name)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "comp_int_binary numel")?;

        let dense_same = a.shape == &out_shape
            && b.shape == &out_shape
            && a.is_contiguous()
            && b.is_contiguous();
        if dense_same {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "comp_int_binary a_off")?;
            let b_off = to_u32(b.offset, "comp_int_binary b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "comp_int_bin_dense",
                COMP_INT_BIN_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, code)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "comp_int_binary a_off")?;
            let b_off = to_u32(b.offset, "comp_int_binary b_off")?;
            let rank = to_u32(out_shape.rank(), "comp_int_binary rank")?;
            let dims8 = pack_u32_8(out_shape.dims(), "comp_int_binary dims")?;
            let as8 = pack_u32_8(a_strides.as_slice(), "comp_int_binary a_strides")?;
            let bs8 = pack_u32_8(b_strides.as_slice(), "comp_int_binary b_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "comp_int_bin_bcast",
                COMP_INT_BIN_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, a_off)?;
                    ctx.set_arg_u32(k, 6, b_off)?;
                    ctx.set_arg_u32(k, 7, code)?;
                    ctx.set_arg_i32(k, 8, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (9 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (17 + i) as u32, as8[i])?;
                        ctx.set_arg_u32(k, (25 + i) as u32, bs8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (a_mat, _, _) =
            self.strided_copy_any(a_buf, elem_size, a.offset, &out_shape, &a_strides)?;
        let (b_mat, _, _) =
            self.strided_copy_any(b_buf, elem_size, b.offset, &out_shape, &b_strides)?;
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu, hit) = self.launch_cached_kernel(
            "comp_int_bin_dense",
            COMP_INT_BIN_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, code)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs broadcasted `CompIntBinaryOp` natively on OpenCL iGPU across `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_comp_int_binary(
        &self,
        op: CompIntBinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op:?}: dtype mismatch ({} vs {})",
                a.dtype, b.dtype
            )));
        }
        ensure_comp_int_dtype(op, a.dtype)?;
        self.run_comp_int_bin_code(comp_int_op_code(op), "comp_int_binary", a, b)
    }

    /// Runs broadcasted exact two's-complement wrapping subtraction (`a.wrapping_sub(b)`)
    /// natively on OpenCL iGPU across `I8`/`U8`/`I32`/`I64` (`cpu_fallback_ops == 0`).
    pub(crate) fn run_int_sub_wrap(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "int_sub_wrap: dtype mismatch ({} vs {})",
                a.dtype, b.dtype
            )));
        }
        ensure_int_dtype(a.dtype, "int_sub_wrap")?;
        self.run_comp_int_bin_code(7, "int_sub_wrap", a, b)
    }

    /// Runs `bitwise_not` natively on OpenCL iGPU across `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_bitwise_not(&self, a: TensorView<'_>) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_int_or_bool_dtype(a.dtype, "bitwise_not")?;
        let dtype_code = igpu_scalar_dtype_code(a.dtype)?;
        let numel = a.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (a_mem, a_off, _a_tmp) = self.ensure_contiguous_igpu(a)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, a.dtype, "bitwise_not")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "bitwise_not numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "bitwise_not_any",
            BITWISE_NOT_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, a_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_i32(k, 4, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }
}

/// Returns `true` iff `[lo, hi]` and its span `hi - lo` fit losslessly in finite positive `f32`.
#[inline]
pub(crate) fn f32_range_fits(lo: f64, hi: f64) -> bool {
    if lo.abs() > f64::from(f32::MAX) || hi.abs() > f64::from(f32::MAX) {
        return false;
    }
    let lo32 = lo as f32;
    let hi32 = hi as f32;
    lo32.is_finite() && hi32.is_finite() && (hi32 - lo32).is_finite() && (hi32 - lo32) > 0.0
}

/// Returns `true` iff `histc(dtype, min, max)` can execute natively on OpenCL iGPU without
/// `I32`/`I64` -> `f32` truncation or `f64` -> `f32` range bound overflow.
#[inline]
pub(crate) fn is_igpu_native_histc(dtype: DType, min: f64, max: f64) -> bool {
    if crate::dispatch_ext::is_igpu_native_float(dtype) {
        return min == max || f32_range_fits(min, max);
    }
    if dtype.is_integer() {
        if min == max {
            return true;
        }
        if dtype == DType::U64 {
            return min >= 0.0
                && max >= 0.0
                && min.fract() == 0.0
                && max.fract() == 0.0
                && max < 18_446_744_073_709_551_616.0;
        }
        if f64_to_exact_i64(min).is_some() && f64_to_exact_i64(max).is_some() {
            return true;
        }
        return matches!(dtype, DType::I8 | DType::U8 | DType::I16 | DType::U16)
            && f32_range_fits(min, max);
    }
    false
}

/// Returns `true` iff `histogram`'s optional explicit `range` fits in finite `f32` bounds.
#[inline]
pub(crate) fn is_igpu_native_histogram_range(range: Option<(f64, f64)>) -> bool {
    match range {
        None => true,
        Some((rmin, rmax)) => {
            let (lo, hi) = if rmin == rmax {
                (rmin - 0.5, rmax + 0.5)
            } else {
                (rmin, rmax)
            };
            f32_range_fits(lo, hi)
        }
    }
}

/// Checks if two dtypes can be compared natively in `searchsorted`/`isin` on OpenCL iGPU
/// without losing `I64`/`I32` precision (both int/bool -> exact `long`; both float -> exact `float`;
/// mixed int/float -> exact `cmp_i64_f32` without casting integers to `float`).
#[inline]
pub(crate) fn is_igpu_native_compare_pair(a: DType, b: DType) -> bool {
    is_igpu_native_scalar(a) && is_igpu_native_scalar(b)
}
