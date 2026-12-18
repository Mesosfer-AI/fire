use crate::igpu::kernels::dtype_conv_header_str;

/// Generic dtype-agnostic strided scatter kernel for any element width `1..=16` bytes
/// and arbitrary tensor rank (`meta = [dims[0..rank], src_strides[0..rank], dst_strides[0..rank]]`).
pub(crate) const STRIDED_SCATTER_BYTES_SRC: &str = r#"
__kernel void w14_strided_scatter_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const __global uint* meta,
    const uint numel,
    const uint elem_bytes,
    const uint rank,
    const uint src_off,
    const uint dst_off
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;

    ulong rem = gid;
    ulong s_idx = (ulong)src_off;
    ulong d_idx = (ulong)dst_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        ulong dim = (ulong)meta[d];
        ulong coord = rem % dim;
        rem /= dim;
        s_idx += coord * (ulong)meta[rank + (uint)d];
        d_idx += coord * (ulong)meta[2u * rank + (uint)d];
    }

    if (elem_bytes == 4u) {
        ((__global uint*)dst)[d_idx] = ((const __global uint*)src)[s_idx];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[d_idx] = ((const __global ushort*)src)[s_idx];
    } else if (elem_bytes == 1u) {
        dst[d_idx] = src[s_idx];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[d_idx] = ((const __global ulong*)src)[s_idx];
    } else if (elem_bytes == 16u) {
        const __global ulong* sp = (const __global ulong*)src;
        __global ulong* dp = (__global ulong*)dst;
        dp[d_idx * 2UL] = sp[s_idx * 2UL];
        dp[d_idx * 2UL + 1UL] = sp[s_idx * 2UL + 1UL];
    } else {
        ulong sb = s_idx * (ulong)elem_bytes;
        ulong db = d_idx * (ulong)elem_bytes;
        for (uint k = 0u; k < elem_bytes; ++k) {
            dst[db + (ulong)k] = src[sb + (ulong)k];
        }
    }
}
"#;

/// Portable OpenCL 1.2/3.0 `conv_tbc` forward and backward kernels (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`).
pub(crate) const CONV_TBC_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_conv_tbc_fwd(
    const __global uchar* inp,
    const __global uchar* weight,
    const __global uchar* bias,
    __global uchar* out,
    const uint in_off,
    const uint w_off,
    const uint b_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)T_out * (ulong)B * (ulong)C_out;
    if (gid >= total) return;

    uint co = (uint)(gid % (ulong)C_out);
    ulong tmp = gid / (ulong)C_out;
    uint bi = (uint)(tmp % (ulong)B);
    uint to = (uint)(tmp / (ulong)B);

    float acc = w14_load_f32(bias, (ulong)b_off + (ulong)co, dtype_code);
    for (uint kw = 0u; kw < KW; ++kw) {
        long ti = (long)to + (long)kw - (long)pad;
        if (ti < 0L || ti >= (long)T_in) continue;
        ulong x_base = (ulong)in_off + (((ulong)ti * (ulong)B + (ulong)bi) * (ulong)C_in);
        ulong w_base = (ulong)w_off + (ulong)kw * (ulong)C_in * (ulong)C_out + (ulong)co;
        for (uint ci = 0u; ci < C_in; ++ci) {
            float xv = w14_load_f32(inp, x_base + (ulong)ci, dtype_code);
            float wv = w14_load_f32(weight, w_base + (ulong)ci * (ulong)C_out, dtype_code);
            acc = fma(xv, wv, acc);
        }
    }
    w14_store_f32(out, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_dx(
    const __global uchar* grad_out,
    const __global uchar* weight,
    __global uchar* grad_in,
    const uint go_off,
    const uint w_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)T_in * (ulong)B * (ulong)C_in;
    if (gid >= total) return;

    uint ci = (uint)(gid % (ulong)C_in);
    ulong tmp = gid / (ulong)C_in;
    uint bi = (uint)(tmp % (ulong)B);
    uint ti = (uint)(tmp / (ulong)B);

    float acc = 0.0f;
    for (uint kw = 0u; kw < KW; ++kw) {
        long to = (long)ti + (long)pad - (long)kw;
        if (to < 0L || to >= (long)T_out) continue;
        ulong go_base = (ulong)go_off + (((ulong)to * (ulong)B + (ulong)bi) * (ulong)C_out);
        ulong w_base = (ulong)w_off + ((ulong)kw * (ulong)C_in + (ulong)ci) * (ulong)C_out;
        for (uint co = 0u; co < C_out; ++co) {
            float gv = w14_load_f32(grad_out, go_base + (ulong)co, dtype_code);
            float wv = w14_load_f32(weight, w_base + (ulong)co, dtype_code);
            acc = fma(gv, wv, acc);
        }
    }
    w14_store_f32(grad_in, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_dw(
    const __global uchar* grad_out,
    const __global uchar* inp,
    __global uchar* grad_w,
    const uint go_off,
    const uint in_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)KW * (ulong)C_in * (ulong)C_out;
    if (gid >= total) return;

    uint co = (uint)(gid % (ulong)C_out);
    ulong tmp = gid / (ulong)C_out;
    uint ci = (uint)(tmp % (ulong)C_in);
    uint kw = (uint)(tmp / (ulong)C_in);

    float acc = 0.0f;
    for (uint to = 0u; to < T_out; ++to) {
        long ti = (long)to + (long)kw - (long)pad;
        if (ti < 0L || ti >= (long)T_in) continue;
        ulong x_t = (ulong)in_off + (ulong)ti * (ulong)B * (ulong)C_in + (ulong)ci;
        ulong g_t = (ulong)go_off + (ulong)to * (ulong)B * (ulong)C_out + (ulong)co;
        for (uint bi = 0u; bi < B; ++bi) {
            float xv = w14_load_f32(inp, x_t + (ulong)bi * (ulong)C_in, dtype_code);
            float gv = w14_load_f32(grad_out, g_t + (ulong)bi * (ulong)C_out, dtype_code);
            acc = fma(xv, gv, acc);
        }
    }
    w14_store_f32(grad_w, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_db(
    const __global uchar* grad_out,
    __global uchar* grad_b,
    const uint go_off,
    const uint T_out,
    const uint B,
    const uint C_out,
    const int dtype_code
) {
    ulong co = (ulong)get_global_id(0);
    if (co >= (ulong)C_out) return;

    ulong tb = (ulong)T_out * (ulong)B;
    float acc = 0.0f;
    for (ulong idx = 0UL; idx < tb; ++idx) {
        acc += w14_load_f32(grad_out, (ulong)go_off + idx * (ulong)C_out + co, dtype_code);
    }
    w14_store_f32(grad_b, co, dtype_code, acc);
}
"#
);

/// Optional native `cl_khr_fp64` `conv_tbc` kernels (compiled ONLY when `supports_fp64()`).
pub(crate) const CONV_TBC_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
__kernel void w14_conv_tbc_fwd_fp64(
    const __global uchar* inp,
    const __global uchar* weight,
    const __global uchar* bias,
    __global uchar* out,
    const uint in_off,
    const uint w_off,
    const uint b_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)T_out * (ulong)B * (ulong)C_out;
    if (gid >= total) return;

    uint co = (uint)(gid % (ulong)C_out);
    ulong tmp = gid / (ulong)C_out;
    uint bi = (uint)(tmp % (ulong)B);
    uint to = (uint)(tmp / (ulong)B);

    double acc = w14_load_f64(bias, (ulong)b_off + (ulong)co, dtype_code);
    for (uint kw = 0u; kw < KW; ++kw) {
        long ti = (long)to + (long)kw - (long)pad;
        if (ti < 0L || ti >= (long)T_in) continue;
        ulong x_base = (ulong)in_off + (((ulong)ti * (ulong)B + (ulong)bi) * (ulong)C_in);
        ulong w_base = (ulong)w_off + (ulong)kw * (ulong)C_in * (ulong)C_out + (ulong)co;
        for (uint ci = 0u; ci < C_in; ++ci) {
            double xv = w14_load_f64(inp, x_base + (ulong)ci, dtype_code);
            double wv = w14_load_f64(weight, w_base + (ulong)ci * (ulong)C_out, dtype_code);
            acc = fma(xv, wv, acc);
        }
    }
    w14_store_f64(out, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_dx_fp64(
    const __global uchar* grad_out,
    const __global uchar* weight,
    __global uchar* grad_in,
    const uint go_off,
    const uint w_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)T_in * (ulong)B * (ulong)C_in;
    if (gid >= total) return;

    uint ci = (uint)(gid % (ulong)C_in);
    ulong tmp = gid / (ulong)C_in;
    uint bi = (uint)(tmp % (ulong)B);
    uint ti = (uint)(tmp / (ulong)B);

    double acc = 0.0;
    for (uint kw = 0u; kw < KW; ++kw) {
        long to = (long)ti + (long)pad - (long)kw;
        if (to < 0L || to >= (long)T_out) continue;
        ulong go_base = (ulong)go_off + (((ulong)to * (ulong)B + (ulong)bi) * (ulong)C_out);
        ulong w_base = (ulong)w_off + ((ulong)kw * (ulong)C_in + (ulong)ci) * (ulong)C_out;
        for (uint co = 0u; co < C_out; ++co) {
            double gv = w14_load_f64(grad_out, go_base + (ulong)co, dtype_code);
            double wv = w14_load_f64(weight, w_base + (ulong)co, dtype_code);
            acc = fma(gv, wv, acc);
        }
    }
    w14_store_f64(grad_in, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_dw_fp64(
    const __global uchar* grad_out,
    const __global uchar* inp,
    __global uchar* grad_w,
    const uint go_off,
    const uint in_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)KW * (ulong)C_in * (ulong)C_out;
    if (gid >= total) return;

    uint co = (uint)(gid % (ulong)C_out);
    ulong tmp = gid / (ulong)C_out;
    uint ci = (uint)(tmp % (ulong)C_in);
    uint kw = (uint)(tmp / (ulong)C_in);

    double acc = 0.0;
    for (uint to = 0u; to < T_out; ++to) {
        long ti = (long)to + (long)kw - (long)pad;
        if (ti < 0L || ti >= (long)T_in) continue;
        ulong x_t = (ulong)in_off + (ulong)ti * (ulong)B * (ulong)C_in + (ulong)ci;
        ulong g_t = (ulong)go_off + (ulong)to * (ulong)B * (ulong)C_out + (ulong)co;
        for (uint bi = 0u; bi < B; ++bi) {
            double xv = w14_load_f64(inp, x_t + (ulong)bi * (ulong)C_in, dtype_code);
            double gv = w14_load_f64(grad_out, g_t + (ulong)bi * (ulong)C_out, dtype_code);
            acc = fma(xv, gv, acc);
        }
    }
    w14_store_f64(grad_w, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_db_fp64(
    const __global uchar* grad_out,
    __global uchar* grad_b,
    const uint go_off,
    const uint T_out,
    const uint B,
    const uint C_out,
    const int dtype_code
) {
    ulong co = (ulong)get_global_id(0);
    if (co >= (ulong)C_out) return;

    ulong tb = (ulong)T_out * (ulong)B;
    double acc = 0.0;
    for (ulong idx = 0UL; idx < tb; ++idx) {
        acc += w14_load_f64(grad_out, (ulong)go_off + idx * (ulong)C_out + co, dtype_code);
    }
    w14_store_f64(grad_b, co, dtype_code, acc);
}
"#
);

/// Portable OpenCL 1.2/3.0 `fractional_max_pool2d` / `3d` forward + backward kernels.
/// Matches PyTorch `ATen/native/FractionalMaxPool{2,3}d.cpp` exact sample axis order
/// and PyTorch 2.14.1 last-NaN tie-breaking:
/// - 2D: `samples[p * 2 + 0]` -> `W`, `samples[p * 2 + 1]` -> `H`
/// - 3D: `samples[p * 3 + 0]` -> `D`, `samples[p * 3 + 1]` -> `H`, `samples[p * 3 + 2]` -> `W`
pub(crate) const FRAC_POOL_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
static inline uint w14_frac_start_f32(
    float u_val,
    uint in_sz,
    uint out_sz,
    uint pool_sz,
    uint oi
) {
    uint max_start = in_sz - pool_sz;
    if (out_sz <= 1u || oi + 1u >= out_sz) {
        return max_start;
    }
    float alpha = (float)max_start / (float)(out_sz - 1u);
    long offset = (long)(u_val * alpha);
    long v = (long)(((float)oi + u_val) * alpha) - offset;
    if (v < 0L) return 0u;
    if (v > (long)max_start) return max_start;
    return (uint)v;
}

__kernel void w14_frac_max_pool2d_fwd(
    const __global uchar* inp,
    const __global uchar* rand_samples,
    __global uchar* out,
    __global long* indices,
    volatile __global uint* err_flag,
    const uint in_off,
    const uint rs_off,
    const uint planes,
    const uint H_in,
    const uint W_in,
    const uint H_out,
    const uint W_out,
    const uint KH,
    const uint KW,
    const int dtype_code,
    const int rs_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)planes * out_hw;
    if (gid >= total) return;

    ulong p = gid / out_hw;
    ulong rem = gid % out_hw;
    uint oh = (uint)(rem / (ulong)W_out);
    uint ow = (uint)(rem % (ulong)W_out);

    float u_w = w14_load_f32(rand_samples, (ulong)rs_off + p * 2UL, rs_code);
    float u_h = w14_load_f32(rand_samples, (ulong)rs_off + p * 2UL + 1UL, rs_code);
    if (!isfinite(u_w) || u_w < 0.0f || u_w >= 1.0f || !isfinite(u_h) || u_h < 0.0f || u_h >= 1.0f) {
        atomic_or(err_flag, 1u);
        return;
    }

    uint h0 = w14_frac_start_f32(u_h, H_in, H_out, KH, oh);
    uint w0 = w14_frac_start_f32(u_w, W_in, W_out, KW, ow);

    ulong in_plane = (ulong)in_off + p * (ulong)H_in * (ulong)W_in;
    float best_val = -INFINITY;
    long best_idx = (long)((ulong)h0 * (ulong)W_in + (ulong)w0);
    int is_first = 1;

    for (uint ih = h0; ih < h0 + KH; ++ih) {
        ulong row_base = (ulong)ih * (ulong)W_in;
        for (uint iw = w0; iw < w0 + KW; ++iw) {
            ulong flat = row_base + (ulong)iw;
            float v = w14_load_f32(inp, in_plane + flat, dtype_code);
            if (is_first != 0 || v > best_val || isnan(v)) {
                best_val = v;
                best_idx = (long)flat;
                is_first = 0;
            }
        }
    }
    w14_store_f32(out, gid, dtype_code, best_val);
    indices[gid] = best_idx;
}

__kernel void w14_frac_max_pool3d_fwd(
    const __global uchar* inp,
    const __global uchar* rand_samples,
    __global uchar* out,
    __global long* indices,
    volatile __global uint* err_flag,
    const uint in_off,
    const uint rs_off,
    const uint planes,
    const uint D_in,
    const uint H_in,
    const uint W_in,
    const uint D_out,
    const uint H_out,
    const uint W_out,
    const uint KD,
    const uint KH,
    const uint KW,
    const int dtype_code,
    const int rs_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong out_dhw = (ulong)D_out * out_hw;
    ulong total = (ulong)planes * out_dhw;
    if (gid >= total) return;

    ulong p = gid / out_dhw;
    ulong rem = gid % out_dhw;
    uint od = (uint)(rem / out_hw);
    ulong rem2 = rem % out_hw;
    uint oh = (uint)(rem2 / (ulong)W_out);
    uint ow = (uint)(rem2 % (ulong)W_out);

    float u_d = w14_load_f32(rand_samples, (ulong)rs_off + p * 3UL, rs_code);
    float u_h = w14_load_f32(rand_samples, (ulong)rs_off + p * 3UL + 1UL, rs_code);
    float u_w = w14_load_f32(rand_samples, (ulong)rs_off + p * 3UL + 2UL, rs_code);
    if (!isfinite(u_d) || u_d < 0.0f || u_d >= 1.0f
        || !isfinite(u_h) || u_h < 0.0f || u_h >= 1.0f
        || !isfinite(u_w) || u_w < 0.0f || u_w >= 1.0f) {
        atomic_or(err_flag, 1u);
        return;
    }

    uint d0 = w14_frac_start_f32(u_d, D_in, D_out, KD, od);
    uint h0 = w14_frac_start_f32(u_h, H_in, H_out, KH, oh);
    uint w0 = w14_frac_start_f32(u_w, W_in, W_out, KW, ow);

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong in_plane = (ulong)in_off + p * (ulong)D_in * in_hw;
    float best_val = -INFINITY;
    long best_idx = (long)((ulong)d0 * in_hw + (ulong)h0 * (ulong)W_in + (ulong)w0);
    int is_first = 1;

    for (uint id = d0; id < d0 + KD; ++id) {
        ulong d_base = (ulong)id * in_hw;
        for (uint ih = h0; ih < h0 + KH; ++ih) {
            ulong h_base = d_base + (ulong)ih * (ulong)W_in;
            for (uint iw = w0; iw < w0 + KW; ++iw) {
                ulong flat = h_base + (ulong)iw;
                float v = w14_load_f32(inp, in_plane + flat, dtype_code);
                if (is_first != 0 || v > best_val || isnan(v)) {
                    best_val = v;
                    best_idx = (long)flat;
                    is_first = 0;
                }
            }
        }
    }
    w14_store_f32(out, gid, dtype_code, best_val);
    indices[gid] = best_idx;
}

__kernel void w14_frac_max_pool_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* indices,
    volatile __global float* grad_in_f32,
    volatile __global uint* err_flag,
    const uint go_off,
    const uint idx_off,
    const uint planes,
    const uint in_spatial,
    const uint out_spatial,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)out_spatial;
    if (gid >= total) return;

    ulong p = gid / (ulong)out_spatial;
    long idx = load_index(indices, (ulong)idx_off + gid, idx_is_i64);
    if (idx < 0L || idx >= (long)in_spatial) {
        atomic_or(err_flag, 1u);
        return;
    }
    float g = w14_load_f32(grad_out, (ulong)go_off + gid, dtype_code);
    atomic_add_f32(grad_in_f32 + p * (ulong)in_spatial + (ulong)idx, g);
}

__kernel void w14_cast_f32_to_w14(
    const __global float* src_f32,
    __global uchar* dst,
    const uint numel,
    const int dst_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    w14_store_f32(dst, gid, dst_code, src_f32[gid]);
}
"#
);

/// Optional native `cl_khr_fp64` `fractional_max_pool2d`/`3d` forward + zero-atomic backward kernels
/// (compiled ONLY when `supports_fp64()`).
pub(crate) const FRAC_POOL_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
static inline uint w14_frac_start_f64(
    double u_val,
    uint in_sz,
    uint out_sz,
    uint pool_sz,
    uint oi
) {
    uint max_start = in_sz - pool_sz;
    if (out_sz <= 1u || oi + 1u >= out_sz) {
        return max_start;
    }
    double alpha = (double)max_start / (double)(out_sz - 1u);
    long offset = (long)(u_val * alpha);
    long v = (long)(((double)oi + u_val) * alpha) - offset;
    if (v < 0L) return 0u;
    if (v > (long)max_start) return max_start;
    return (uint)v;
}

__kernel void w14_frac_max_pool2d_fwd_fp64(
    const __global uchar* inp,
    const __global uchar* rand_samples,
    __global uchar* out,
    __global long* indices,
    volatile __global uint* err_flag,
    const uint in_off,
    const uint rs_off,
    const uint planes,
    const uint H_in,
    const uint W_in,
    const uint H_out,
    const uint W_out,
    const uint KH,
    const uint KW,
    const int dtype_code,
    const int rs_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)planes * out_hw;
    if (gid >= total) return;

    ulong p = gid / out_hw;
    ulong rem = gid % out_hw;
    uint oh = (uint)(rem / (ulong)W_out);
    uint ow = (uint)(rem % (ulong)W_out);

    double u_w = w14_load_f64(rand_samples, (ulong)rs_off + p * 2UL, rs_code);
    double u_h = w14_load_f64(rand_samples, (ulong)rs_off + p * 2UL + 1UL, rs_code);
    if (!isfinite(u_w) || u_w < 0.0 || u_w >= 1.0 || !isfinite(u_h) || u_h < 0.0 || u_h >= 1.0) {
        atomic_or(err_flag, 1u);
        return;
    }

    uint h0 = w14_frac_start_f64(u_h, H_in, H_out, KH, oh);
    uint w0 = w14_frac_start_f64(u_w, W_in, W_out, KW, ow);

    ulong in_plane = (ulong)in_off + p * (ulong)H_in * (ulong)W_in;
    double best_val = -(double)INFINITY;
    long best_idx = (long)((ulong)h0 * (ulong)W_in + (ulong)w0);
    int is_first = 1;

    for (uint ih = h0; ih < h0 + KH; ++ih) {
        ulong row_base = (ulong)ih * (ulong)W_in;
        for (uint iw = w0; iw < w0 + KW; ++iw) {
            ulong flat = row_base + (ulong)iw;
            double v = w14_load_f64(inp, in_plane + flat, dtype_code);
            if (is_first != 0 || v > best_val || isnan(v)) {
                best_val = v;
                best_idx = (long)flat;
                is_first = 0;
            }
        }
    }
    w14_store_f64(out, gid, dtype_code, best_val);
    indices[gid] = best_idx;
}

__kernel void w14_frac_max_pool3d_fwd_fp64(
    const __global uchar* inp,
    const __global uchar* rand_samples,
    __global uchar* out,
    __global long* indices,
    volatile __global uint* err_flag,
    const uint in_off,
    const uint rs_off,
    const uint planes,
    const uint D_in,
    const uint H_in,
    const uint W_in,
    const uint D_out,
    const uint H_out,
    const uint W_out,
    const uint KD,
    const uint KH,
    const uint KW,
    const int dtype_code,
    const int rs_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong out_dhw = (ulong)D_out * out_hw;
    ulong total = (ulong)planes * out_dhw;
    if (gid >= total) return;

    ulong p = gid / out_dhw;
    ulong rem = gid % out_dhw;
    uint od = (uint)(rem / out_hw);
    ulong rem2 = rem % out_hw;
    uint oh = (uint)(rem2 / (ulong)W_out);
    uint ow = (uint)(rem2 % (ulong)W_out);

    double u_d = w14_load_f64(rand_samples, (ulong)rs_off + p * 3UL, rs_code);
    double u_h = w14_load_f64(rand_samples, (ulong)rs_off + p * 3UL + 1UL, rs_code);
    double u_w = w14_load_f64(rand_samples, (ulong)rs_off + p * 3UL + 2UL, rs_code);
    if (!isfinite(u_d) || u_d < 0.0 || u_d >= 1.0
        || !isfinite(u_h) || u_h < 0.0 || u_h >= 1.0
        || !isfinite(u_w) || u_w < 0.0 || u_w >= 1.0) {
        atomic_or(err_flag, 1u);
        return;
    }

    uint d0 = w14_frac_start_f64(u_d, D_in, D_out, KD, od);
    uint h0 = w14_frac_start_f64(u_h, H_in, H_out, KH, oh);
    uint w0 = w14_frac_start_f64(u_w, W_in, W_out, KW, ow);

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong in_plane = (ulong)in_off + p * (ulong)D_in * in_hw;
    double best_val = -(double)INFINITY;
    long best_idx = (long)((ulong)d0 * in_hw + (ulong)h0 * (ulong)W_in + (ulong)w0);
    int is_first = 1;

    for (uint id = d0; id < d0 + KD; ++id) {
        ulong d_base = (ulong)id * in_hw;
        for (uint ih = h0; ih < h0 + KH; ++ih) {
            ulong h_base = d_base + (ulong)ih * (ulong)W_in;
            for (uint iw = w0; iw < w0 + KW; ++iw) {
                ulong flat = h_base + (ulong)iw;
                double v = w14_load_f64(inp, in_plane + flat, dtype_code);
                if (is_first != 0 || v > best_val || isnan(v)) {
                    best_val = v;
                    best_idx = (long)flat;
                    is_first = 0;
                }
            }
        }
    }
    w14_store_f64(out, gid, dtype_code, best_val);
    indices[gid] = best_idx;
}

// Race-free, zero-atomic plane-parallel FP64 backward scatter-add.
__kernel void w14_frac_max_pool_bwd_fp64(
    const __global uchar* grad_out,
    const __global uchar* indices,
    __global double* grad_in,
    volatile __global uint* err_flag,
    const uint go_off,
    const uint idx_off,
    const uint planes,
    const uint in_spatial,
    const uint out_spatial,
    const int idx_is_i64
) {
    ulong p = (ulong)get_global_id(0);
    if (p >= (ulong)planes) return;

    const __global double* go_f64 = (const __global double*)grad_out;
    ulong in_base = p * (ulong)in_spatial;
    ulong out_base = p * (ulong)out_spatial;

    for (uint o = 0u; o < out_spatial; ++o) {
        long idx = load_index(indices, (ulong)idx_off + out_base + (ulong)o, idx_is_i64);
        if (idx < 0L || idx >= (long)in_spatial) {
            atomic_or(err_flag, 1u);
            return;
        }
        grad_in[in_base + (ulong)idx] += go_f64[(ulong)go_off + out_base + (ulong)o];
    }
}
"#
);

/// Portable OpenCL 1.2/3.0 `threshold` forward & backward kernels (`F32`/`F16`/`BF16`/`FP8`
/// plus exact bit-level IEEE-754 `F64` requiring zero `cl_khr_fp64`).
/// Propagates `NaN` via `(v <= thresh) ? val : v` (fwd) and `(v <= thresh) ? 0 : g` (bwd)
/// matching PyTorch 2.14.1.
pub(crate) const THRESHOLD_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_threshold_fwd(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const float thresh,
    const float val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = w14_load_f32(x, (ulong)x_off + gid, dtype_code);
    float res = (v <= thresh) ? val : v;
    w14_store_f32(out, gid, dtype_code, res);
}

__kernel void w14_threshold_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* out,
    const uint g_off,
    const uint x_off,
    const uint numel,
    const float thresh,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = w14_load_f32(x, (ulong)x_off + gid, dtype_code);
    float g = w14_load_f32(grad_out, (ulong)g_off + gid, dtype_code);
    float res = (v <= thresh) ? 0.0f : g;
    w14_store_f32(out, gid, dtype_code, res);
}

static inline int w14_f64_bits_le(ulong xb, ulong tb) {
    if ((xb & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) return 0;
    if ((tb & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) return 0;
    ulong xc = ((xb & 0x7FFFFFFFFFFFFFFFUL) == 0UL) ? 0UL : xb;
    ulong tc = ((tb & 0x7FFFFFFFFFFFFFFFUL) == 0UL) ? 0UL : tb;
    ulong xk = ((xc & 0x8000000000000000UL) != 0UL) ? (~xc) : (xc ^ 0x8000000000000000UL);
    ulong tk = ((tc & 0x8000000000000000UL) != 0UL) ? (~tc) : (tc ^ 0x8000000000000000UL);
    return (xk <= tk) ? 1 : 0;
}

__kernel void w14_threshold_f64_bits_fwd(
    const __global ulong* x,
    __global ulong* out,
    const uint x_off,
    const uint numel,
    const ulong thresh_bits,
    const ulong val_bits
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong xb = x[(ulong)x_off + gid];
    out[gid] = (w14_f64_bits_le(xb, thresh_bits) != 0) ? val_bits : xb;
}

__kernel void w14_threshold_f64_bits_bwd(
    const __global ulong* grad_out,
    const __global ulong* x,
    __global ulong* out,
    const uint g_off,
    const uint x_off,
    const uint numel,
    const ulong thresh_bits
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong xb = x[(ulong)x_off + gid];
    ulong gb = grad_out[(ulong)g_off + gid];
    out[gid] = (w14_f64_bits_le(xb, thresh_bits) != 0) ? 0UL : gb;
}
"#
);

/// Portable OpenCL 1.2/3.0 `rrelu` forward & backward kernels (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`).
pub(crate) const RRELU_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_rrelu_fwd(
    const __global uchar* x,
    const __global uchar* noise,
    __global uchar* out,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = w14_load_f32(x, (ulong)x_off + gid, x_code);
    float nv = w14_load_f32(noise, (ulong)n_off + gid, n_code);
    float res = (v <= 0.0f) ? (v * nv) : v;
    w14_store_f32(out, gid, x_code, res);
}

__kernel void w14_rrelu_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* noise,
    __global uchar* out,
    const uint g_off,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = w14_load_f32(x, (ulong)x_off + gid, x_code);
    float g = w14_load_f32(grad_out, (ulong)g_off + gid, x_code);
    float nv = w14_load_f32(noise, (ulong)n_off + gid, n_code);
    float res = (v > 0.0f) ? g : (g * nv);
    w14_store_f32(out, gid, x_code, res);
}
"#
);

/// Optional native `cl_khr_fp64` `rrelu` kernels (compiled ONLY when `supports_fp64()`).
pub(crate) const RRELU_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
__kernel void w14_rrelu_fwd_fp64(
    const __global uchar* x,
    const __global uchar* noise,
    __global uchar* out,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    double v = w14_load_f64(x, (ulong)x_off + gid, x_code);
    double nv = w14_load_f64(noise, (ulong)n_off + gid, n_code);
    double res = (v <= 0.0) ? (v * nv) : v;
    w14_store_f64(out, gid, x_code, res);
}

__kernel void w14_rrelu_bwd_fp64(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* noise,
    __global uchar* out,
    const uint g_off,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    double v = w14_load_f64(x, (ulong)x_off + gid, x_code);
    double g = w14_load_f64(grad_out, (ulong)g_off + gid, x_code);
    double nv = w14_load_f64(noise, (ulong)n_off + gid, n_code);
    double res = (v > 0.0) ? g : (g * nv);
    w14_store_f64(out, gid, x_code, res);
}
"#
);

/// On-device CSR/BSR `crow_indices` validator (`crow[0] == 0` when `require_ends != 0`,
/// `crow[num_rows] == nnz` when `require_ends != 0`, and `0 <= crow[r] <= crow[r+1] <= nnz`).
pub(crate) const VALIDATE_CROW_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void w14_validate_crow(
    const __global uchar* crow,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint num_rows,
    const uint nnz,
    const int crow_is_i64,
    const uint require_ends
) {
    ulong r = (ulong)get_global_id(0);
    if (num_rows == 0u) {
        if (r == 0UL) {
            long c0 = load_index(crow, (ulong)crow_off, crow_is_i64);
            if (c0 < 0L || c0 > (long)nnz) {
                atomic_or(err_flag, 1u);
            }
            if (require_ends != 0u && (c0 != 0L || nnz != 0u)) {
                atomic_or(err_flag, 1u);
            }
        }
        return;
    }
    if (r >= (ulong)num_rows) return;
    long start = load_index(crow, (ulong)crow_off + r, crow_is_i64);
    long end = load_index(crow, (ulong)crow_off + r + 1UL, crow_is_i64);
    if (start < 0L || end < start || end > (long)nnz) {
        atomic_or(err_flag, 1u);
    }
    if (require_ends != 0u) {
        if (r == 0UL && start != 0L) {
            atomic_or(err_flag, 1u);
        }
        if (r + 1UL == (ulong)num_rows && end != (long)nnz) {
            atomic_or(err_flag, 1u);
        }
    }
}

__kernel void w14_validate_active_cols(
    const __global uchar* crow,
    const __global uchar* col,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint num_rows,
    const uint nnz,
    const uint k_limit,
    const int crow_is_i64,
    const int col_is_i64
) {
    ulong p = (ulong)get_global_id(0);
    if (p >= (ulong)nnz) return;
    long c_first = load_index(crow, (ulong)crow_off, crow_is_i64);
    long c_last = load_index(crow, (ulong)crow_off + (ulong)num_rows, crow_is_i64);
    if ((long)p < c_first || (long)p >= c_last) return;
    long cb = load_index(col, (ulong)col_off + p, col_is_i64);
    if (cb < 0L || cb >= (long)k_limit) {
        atomic_or(err_flag, 2u);
    }
}
"#
);

/// Portable OpenCL 1.2/3.0 BSR SpMM kernel (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`).
pub(crate) const BSR_SPMM_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_bsr_spmm(
    const __global uchar* crow,
    const __global uchar* col,
    const __global uchar* vals,
    const __global uchar* dense_b,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint val_off,
    const uint b_off,
    const uint sb_r,
    const uint sb_c,
    const uint m_blocks,
    const uint k_blocks,
    const uint block_r,
    const uint block_c,
    const uint n_cols,
    const uint nnz_blocks,
    const int crow_is_i64,
    const int col_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong m_rows = (ulong)m_blocks * (ulong)block_r;
    ulong total = m_rows * (ulong)n_cols;
    if (gid >= total) return;

    ulong j = gid % (ulong)n_cols;
    ulong row = gid / (ulong)n_cols;
    ulong mb = row / (ulong)block_r;
    ulong br = row % (ulong)block_r;

    long start = load_index(crow, (ulong)crow_off + mb, crow_is_i64);
    long end = load_index(crow, (ulong)crow_off + mb + 1UL, crow_is_i64);
    if (start < 0L || end < start || end > (long)nnz_blocks) {
        atomic_or(err_flag, 1u);
        return;
    }

    float acc = 0.0f;
    ulong block_elems = (ulong)block_r * (ulong)block_c;
    for (long p = start; p < end; ++p) {
        long cb = load_index(col, (ulong)col_off + (ulong)p, col_is_i64);
        if (cb < 0L || cb >= (long)k_blocks) {
            atomic_or(err_flag, 2u);
            return;
        }
        ulong v_base = (ulong)val_off + (ulong)p * block_elems + br * (ulong)block_c;
        ulong k_base = (ulong)cb * (ulong)block_c;
        for (uint bc = 0u; bc < block_c; ++bc) {
            float av = w14_load_f32(vals, v_base + (ulong)bc, dtype_code);
            ulong b_pos = (ulong)b_off + (k_base + (ulong)bc) * (ulong)sb_r + j * (ulong)sb_c;
            float bv = w14_load_f32(dense_b, b_pos, dtype_code);
            acc = fma(av, bv, acc);
        }
    }
    w14_store_f32(out, gid, dtype_code, acc);
}
"#
);

/// Optional native `cl_khr_fp64` BSR SpMM kernel (compiled ONLY when `supports_fp64()`).
pub(crate) const BSR_SPMM_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
__kernel void w14_bsr_spmm_fp64(
    const __global uchar* crow,
    const __global uchar* col,
    const __global uchar* vals,
    const __global uchar* dense_b,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint val_off,
    const uint b_off,
    const uint sb_r,
    const uint sb_c,
    const uint m_blocks,
    const uint k_blocks,
    const uint block_r,
    const uint block_c,
    const uint n_cols,
    const uint nnz_blocks,
    const int crow_is_i64,
    const int col_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong m_rows = (ulong)m_blocks * (ulong)block_r;
    ulong total = m_rows * (ulong)n_cols;
    if (gid >= total) return;

    ulong j = gid % (ulong)n_cols;
    ulong row = gid / (ulong)n_cols;
    ulong mb = row / (ulong)block_r;
    ulong br = row % (ulong)block_r;

    long start = load_index(crow, (ulong)crow_off + mb, crow_is_i64);
    long end = load_index(crow, (ulong)crow_off + mb + 1UL, crow_is_i64);
    if (start < 0L || end < start || end > (long)nnz_blocks) {
        atomic_or(err_flag, 1u);
        return;
    }

    double acc = 0.0;
    ulong block_elems = (ulong)block_r * (ulong)block_c;
    for (long p = start; p < end; ++p) {
        long cb = load_index(col, (ulong)col_off + (ulong)p, col_is_i64);
        if (cb < 0L || cb >= (long)k_blocks) {
            atomic_or(err_flag, 2u);
            return;
        }
        ulong v_base = (ulong)val_off + (ulong)p * block_elems + br * (ulong)block_c;
        ulong k_base = (ulong)cb * (ulong)block_c;
        for (uint bc = 0u; bc < block_c; ++bc) {
            double av = w14_load_f64(vals, v_base + (ulong)bc, dtype_code);
            ulong b_pos = (ulong)b_off + (k_base + (ulong)bc) * (ulong)sb_r + j * (ulong)sb_c;
            double bv = w14_load_f64(dense_b, b_pos, dtype_code);
            acc = fma(av, bv, acc);
        }
    }
    w14_store_f64(out, gid, dtype_code, acc);
}
"#
);

/// Portable OpenCL 1.2/3.0 CSR Sampled AddMM kernel (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`).
/// Computes `out_vals[p] = beta * vals[p] + alpha * dot(mat1[row(p), :], mat2[:, col[p]])`
/// with `O(log M)` upper-bound binary search on `crow` and zero atomics.
pub(crate) const SAMPLED_ADDMM_CSR_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
static inline uint w14_csr_find_row(
    const __global uchar* crow,
    uint crow_off,
    uint m,
    int crow_is_i64,
    ulong p
) {
    uint lo = 0u;
    uint hi = m;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        long end_val = load_index(crow, (ulong)crow_off + (ulong)(mid + 1u), crow_is_i64);
        if (end_val <= (long)p) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__kernel void w14_sampled_addmm_csr(
    const __global uchar* crow,
    const __global uchar* col,
    const __global uchar* vals,
    const __global uchar* mat1,
    const __global uchar* mat2,
    __global uchar* out_vals,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint val_off,
    const uint m1_off,
    const uint m1_sr,
    const uint m1_sc,
    const uint m2_off,
    const uint m2_sr,
    const uint m2_sc,
    const uint m,
    const uint k,
    const uint n,
    const uint nnz,
    const float beta,
    const float alpha,
    const int crow_is_i64,
    const int col_is_i64,
    const int dtype_code
) {
    ulong p = (ulong)get_global_id(0);
    if (p >= (ulong)nnz) return;

    long c_first = load_index(crow, (ulong)crow_off, crow_is_i64);
    long c_last = load_index(crow, (ulong)crow_off + (ulong)m, crow_is_i64);
    if ((long)p < c_first || (long)p >= c_last) {
        w14_store_f32(out_vals, p, dtype_code, 0.0f);
        return;
    }

    uint row = w14_csr_find_row(crow, crow_off, m, crow_is_i64, p);
    if (row >= m) {
        atomic_or(err_flag, 1u);
        return;
    }
    long c = load_index(col, (ulong)col_off + p, col_is_i64);
    if (c < 0L || c >= (long)n) {
        atomic_or(err_flag, 2u);
        return;
    }

    float acc = 0.0f;
    ulong r_base = (ulong)m1_off + (ulong)row * (ulong)m1_sr;
    ulong c_base = (ulong)m2_off + (ulong)c * (ulong)m2_sc;
    for (uint t = 0u; t < k; ++t) {
        float a_val = w14_load_f32(mat1, r_base + (ulong)t * (ulong)m1_sc, dtype_code);
        float b_val = w14_load_f32(mat2, c_base + (ulong)t * (ulong)m2_sr, dtype_code);
        acc = fma(a_val, b_val, acc);
    }

    float base_term = (beta == 0.0f) ? 0.0f : (beta * w14_load_f32(vals, (ulong)val_off + p, dtype_code));
    float prod_term = (alpha == 0.0f) ? 0.0f : (alpha * acc);
    w14_store_f32(out_vals, p, dtype_code, base_term + prod_term);
}
"#
);

/// Optional native `cl_khr_fp64` CSR Sampled AddMM kernel (compiled ONLY when `supports_fp64()`).
pub(crate) const SAMPLED_ADDMM_CSR_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
static inline uint w14_csr_find_row_fp64(
    const __global uchar* crow,
    uint crow_off,
    uint m,
    int crow_is_i64,
    ulong p
) {
    uint lo = 0u;
    uint hi = m;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        long end_val = load_index(crow, (ulong)crow_off + (ulong)(mid + 1u), crow_is_i64);
        if (end_val <= (long)p) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__kernel void w14_sampled_addmm_csr_fp64(
    const __global uchar* crow,
    const __global uchar* col,
    const __global uchar* vals,
    const __global uchar* mat1,
    const __global uchar* mat2,
    __global uchar* out_vals,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint val_off,
    const uint m1_off,
    const uint m1_sr,
    const uint m1_sc,
    const uint m2_off,
    const uint m2_sr,
    const uint m2_sc,
    const uint m,
    const uint k,
    const uint n,
    const uint nnz,
    const float beta_f32,
    const float alpha_f32,
    const int crow_is_i64,
    const int col_is_i64,
    const int dtype_code
) {
    ulong p = (ulong)get_global_id(0);
    if (p >= (ulong)nnz) return;

    long c_first = load_index(crow, (ulong)crow_off, crow_is_i64);
    long c_last = load_index(crow, (ulong)crow_off + (ulong)m, crow_is_i64);
    if ((long)p < c_first || (long)p >= c_last) {
        w14_store_f64(out_vals, p, dtype_code, 0.0);
        return;
    }

    uint row = w14_csr_find_row_fp64(crow, crow_off, m, crow_is_i64, p);
    if (row >= m) {
        atomic_or(err_flag, 1u);
        return;
    }
    long c = load_index(col, (ulong)col_off + p, col_is_i64);
    if (c < 0L || c >= (long)n) {
        atomic_or(err_flag, 2u);
        return;
    }

    double beta = (double)beta_f32;
    double alpha = (double)alpha_f32;
    double acc = 0.0;
    ulong r_base = (ulong)m1_off + (ulong)row * (ulong)m1_sr;
    ulong c_base = (ulong)m2_off + (ulong)c * (ulong)m2_sc;
    for (uint t = 0u; t < k; ++t) {
        double a_val = w14_load_f64(mat1, r_base + (ulong)t * (ulong)m1_sc, dtype_code);
        double b_val = w14_load_f64(mat2, c_base + (ulong)t * (ulong)m2_sr, dtype_code);
        acc = fma(a_val, b_val, acc);
    }

    double base_term = (beta == 0.0) ? 0.0 : (beta * w14_load_f64(vals, (ulong)val_off + p, dtype_code));
    double prod_term = (alpha == 0.0) ? 0.0 : (alpha * acc);
    w14_store_f64(out_vals, p, dtype_code, base_term + prod_term);
}
"#
);

/// Portable OpenCL 1.2/3.0 `2:4` semi-structured sparse-dense MatMul kernel
/// (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`, zero `cl_khr_fp16` / zero `cl_khr_fp64`)
/// plus on-device `U8` metadata validator for zero-column outputs (`n == 0`).
pub(crate) const SEMI_STRUCTURED_2_4_MM_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_validate_semi_structured_2_4_meta(
    const __global uchar* meta,
    volatile __global uint* err_flag,
    const uint m_off,
    const uint m_sr,
    const uint m_sc,
    const uint m,
    const uint groups
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)m * (ulong)groups;
    if (gid >= total) return;
    ulong g = gid % (ulong)groups;
    ulong i = gid / (ulong)groups;
    uchar mb = meta[(ulong)m_off + i * (ulong)m_sr + g * (ulong)m_sc];
    uint upper = ((uint)mb) >> 4u;
    uint i0 = ((uint)mb) & 3u;
    uint i1 = (((uint)mb) >> 2u) & 3u;
    if (upper != 0u || i0 >= i1) {
        atomic_or(err_flag, 1u);
    }
}

__kernel void w14_semi_structured_2_4_mm(
    const __global uchar* comp,
    const __global uchar* meta,
    const __global uchar* rhs,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint c_off,
    const uint c_sr,
    const uint c_sc,
    const uint m_off,
    const uint m_sr,
    const uint m_sc,
    const uint r_off,
    const uint r_sr,
    const uint r_sc,
    const uint m,
    const uint groups,
    const uint n,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)m * (ulong)n;
    if (gid >= total) return;

    ulong j = gid % (ulong)n;
    ulong i = gid / (ulong)n;

    ulong c_row = (ulong)c_off + i * (ulong)c_sr;
    ulong m_row = (ulong)m_off + i * (ulong)m_sr;
    ulong r_col = (ulong)r_off + j * (ulong)r_sc;

    float acc = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
        uchar mb = meta[m_row + (ulong)g * (ulong)m_sc];
        uint upper = ((uint)mb) >> 4u;
        uint i0 = ((uint)mb) & 3u;
        uint i1 = (((uint)mb) >> 2u) & 3u;
        if (upper != 0u || i0 >= i1) {
            atomic_or(err_flag, 1u);
            return;
        }
        ulong g2 = (ulong)g * 2UL;
        float v0 = w14_load_f32(comp, c_row + g2 * (ulong)c_sc, dtype_code);
        float v1 = w14_load_f32(comp, c_row + (g2 + 1UL) * (ulong)c_sc, dtype_code);
        ulong g4 = (ulong)g * 4UL;
        float b0 = w14_load_f32(rhs, r_col + (g4 + (ulong)i0) * (ulong)r_sr, dtype_code);
        float b1 = w14_load_f32(rhs, r_col + (g4 + (ulong)i1) * (ulong)r_sr, dtype_code);
        acc = fma(v0, b0, acc);
        acc = fma(v1, b1, acc);
    }
    w14_store_f32(out, gid, dtype_code, acc);
}
"#
);

/// Optional native `cl_khr_fp64` `2:4` semi-structured sparse-dense MatMul kernel
/// (compiled ONLY when `supports_fp64()`).
pub(crate) const SEMI_STRUCTURED_2_4_MM_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
__kernel void w14_semi_structured_2_4_mm_fp64(
    const __global uchar* comp,
    const __global uchar* meta,
    const __global uchar* rhs,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint c_off,
    const uint c_sr,
    const uint c_sc,
    const uint m_off,
    const uint m_sr,
    const uint m_sc,
    const uint r_off,
    const uint r_sr,
    const uint r_sc,
    const uint m,
    const uint groups,
    const uint n,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)m * (ulong)n;
    if (gid >= total) return;

    ulong j = gid % (ulong)n;
    ulong i = gid / (ulong)n;

    ulong c_row = (ulong)c_off + i * (ulong)c_sr;
    ulong m_row = (ulong)m_off + i * (ulong)m_sr;
    ulong r_col = (ulong)r_off + j * (ulong)r_sc;

    double acc = 0.0;
    for (uint g = 0u; g < groups; ++g) {
        uchar mb = meta[m_row + (ulong)g * (ulong)m_sc];
        uint upper = ((uint)mb) >> 4u;
        uint i0 = ((uint)mb) & 3u;
        uint i1 = (((uint)mb) >> 2u) & 3u;
        if (upper != 0u || i0 >= i1) {
            atomic_or(err_flag, 1u);
            return;
        }
        ulong g2 = (ulong)g * 2UL;
        double v0 = w14_load_f64(comp, c_row + g2 * (ulong)c_sc, dtype_code);
        double v1 = w14_load_f64(comp, c_row + (g2 + 1UL) * (ulong)c_sc, dtype_code);
        ulong g4 = (ulong)g * 4UL;
        double b0 = w14_load_f64(rhs, r_col + (g4 + (ulong)i0) * (ulong)r_sr, dtype_code);
        double b1 = w14_load_f64(rhs, r_col + (g4 + (ulong)i1) * (ulong)r_sr, dtype_code);
        acc = fma(v0, b0, acc);
        acc = fma(v1, b1, acc);
    }
    w14_store_f64(out, gid, dtype_code, acc);
}
"#
);
