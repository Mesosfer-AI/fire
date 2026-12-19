use crate::igpu::kernels::dtype_conv_header_str;

/// Fills an `I32` device buffer with a constant scalar value (e.g. `-1` for empty EmbeddingBag max_indices).
pub(super) const FILL_I32_SPATIAL_SRC: &str = r#"
__kernel void fill_i32_spatial(
    __global int* out,
    const uint numel,
    const int val
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    out[gid] = val;
}
"#;

pub(super) const ADAPTIVE_AVG_POOL2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_avg_pool2d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint H,
    const uint W,
    const uint H_out,
    const uint W_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    ulong ih0 = (oh * (ulong)H) / (ulong)H_out;
    ulong ih1 = ((oh + 1UL) * (ulong)H + (ulong)H_out - 1UL) / (ulong)H_out;
    ulong iw0 = (ow * (ulong)W) / (ulong)W_out;
    ulong iw1 = ((ow + 1UL) * (ulong)W + (ulong)W_out - 1UL) / (ulong)W_out;

    ulong x_plane = (ulong)x_off + plane * (ulong)H * (ulong)W;
    float sum = 0.0f;
    for (ulong ih = ih0; ih < ih1; ++ih) {
        ulong row = x_plane + ih * (ulong)W;
        for (ulong iw = iw0; iw < iw1; ++iw) {
            sum += load_elem(x, row + iw, dtype_code);
        }
    }
    ulong count = (ih1 - ih0) * (iw1 - iw0);
    float res = (count > 0UL) ? (sum / (float)count) : 0.0f;
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(super) const ADAPTIVE_AVG_POOL2D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_avg_pool2d_bwd_float(
    const __global uchar* grad_out,
    __global uchar* grad_in,
    const uint go_off,
    const uint planes,
    const uint H,
    const uint W,
    const uint H_out,
    const uint W_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H * (ulong)W;
    if (gid >= total) return;
    ulong iw = gid % (ulong)W;
    ulong tmp = gid / (ulong)W;
    ulong ih = tmp % (ulong)H;
    ulong plane = tmp / (ulong)H;

    ulong oh_s = (ih * (ulong)H_out) / (ulong)H;
    ulong oh_e = ((ih + 1UL) * (ulong)H_out - 1UL) / (ulong)H;
    if (oh_e >= (ulong)H_out) oh_e = (ulong)H_out - 1UL;

    ulong ow_s = (iw * (ulong)W_out) / (ulong)W;
    ulong ow_e = ((iw + 1UL) * (ulong)W_out - 1UL) / (ulong)W;
    if (ow_e >= (ulong)W_out) ow_e = (ulong)W_out - 1UL;

    ulong go_plane = (ulong)go_off + plane * (ulong)H_out * (ulong)W_out;
    float acc = 0.0f;
    for (ulong oh = oh_s; oh <= oh_e; ++oh) {
        ulong ih0 = (oh * (ulong)H) / (ulong)H_out;
        ulong ih1 = ((oh + 1UL) * (ulong)H + (ulong)H_out - 1UL) / (ulong)H_out;
        ulong kh = ih1 - ih0;
        ulong go_row = go_plane + oh * (ulong)W_out;
        for (ulong ow = ow_s; ow <= ow_e; ++ow) {
            ulong iw0 = (ow * (ulong)W) / (ulong)W_out;
            ulong iw1 = ((ow + 1UL) * (ulong)W + (ulong)W_out - 1UL) / (ulong)W_out;
            ulong kw = iw1 - iw0;
            float denom = (float)(kh * kw);
            if (denom > 0.0f) {
                acc += load_elem(grad_out, go_row + ow, dtype_code) / denom;
            }
        }
    }
    store_elem(grad_in, gid, dtype_code, acc);
}
"#
);

pub(super) const ADAPTIVE_MAX_POOL2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_max_pool2d_fwd_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint planes,
    const uint H,
    const uint W,
    const uint H_out,
    const uint W_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    ulong ih0 = (oh * (ulong)H) / (ulong)H_out;
    ulong ih1 = ((oh + 1UL) * (ulong)H + (ulong)H_out - 1UL) / (ulong)H_out;
    ulong iw0 = (ow * (ulong)W) / (ulong)W_out;
    ulong iw1 = ((ow + 1UL) * (ulong)W + (ulong)W_out - 1UL) / (ulong)W_out;

    ulong x_plane = (ulong)x_off + plane * (ulong)H * (ulong)W;
    float best = -INFINITY;
    int best_idx = -1;
    int stop_nan = 0;
    for (ulong ih = ih0; ih < ih1 && stop_nan == 0; ++ih) {
        ulong row = x_plane + ih * (ulong)W;
        for (ulong iw = iw0; iw < iw1; ++iw) {
            float v = load_elem(x, row + iw, dtype_code);
            int flat_hw = (int)(ih * (ulong)W + iw);
            if (best_idx < 0) {
                best = v;
                best_idx = flat_hw;
                if (isnan(v)) {
                    stop_nan = 1;
                    break;
                }
            } else if (isnan(v)) {
                best = v;
                best_idx = flat_hw;
                stop_nan = 1;
                break;
            } else if (v > best) {
                best = v;
                best_idx = flat_hw;
            }
        }
    }
    store_elem(vals_out, gid, dtype_code, best);
    idxs_out[gid] = (best_idx < 0) ? 0 : best_idx;
}
"#
);

pub(super) const ADAPTIVE_MAX_POOL2D_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_max_pool2d_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* indices,
    __global float* grad_in_f32,
    volatile __global uint* oob_flag,
    const uint go_off,
    const uint idx_off,
    const uint total_out,
    const uint out_plane_size,
    const uint in_plane_size,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_out) return;
    ulong plane = gid / (ulong)out_plane_size;
    long spatial = load_index(indices, (ulong)idx_off + gid, 0);
    if (spatial < 0L || spatial >= (long)in_plane_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    ulong dst_pos = plane * (ulong)in_plane_size + (ulong)spatial;
    atomic_add_f32(&grad_in_f32[dst_pos], g);
}
"#
);

pub(super) const INTERP_NEAREST_ND_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline ulong nearest_src_idx(ulong dst, uint in_sz, uint out_sz) {
    if (out_sz == in_sz) return dst;
    if (out_sz == 2u * in_sz) return dst >> 1UL;
    float scale = (float)in_sz / (float)out_sz;
    long idx = (long)floor((float)dst * scale);
    if (idx < 0L) idx = 0L;
    if (idx >= (long)in_sz) idx = (long)in_sz - 1L;
    return (ulong)idx;
}

__kernel void interp_nearest_nd_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)D_out * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    ulong plane = tmp / (ulong)D_out;

    ulong id = nearest_src_idx(od, D_in, D_out);
    ulong ih = nearest_src_idx(oh, H_in, H_out);
    ulong iw = nearest_src_idx(ow, W_in, W_out);
    ulong src_pos = (ulong)x_off + (((plane * (ulong)D_in + id) * (ulong)H_in + ih) * (ulong)W_in + iw);
    float v = load_elem(x, src_pos, dtype_code);
    store_elem(out, gid, dtype_code, v);
}
"#
);

pub(super) const INTERP_NEAREST_ND_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline ulong nearest_src_idx_bwd(ulong dst, uint in_sz, uint out_sz) {
    if (out_sz == in_sz) return dst;
    if (out_sz == 2u * in_sz) return dst >> 1UL;
    float scale = (float)in_sz / (float)out_sz;
    long idx = (long)floor((float)dst * scale);
    if (idx < 0L) idx = 0L;
    if (idx >= (long)in_sz) idx = (long)in_sz - 1L;
    return (ulong)idx;
}

__kernel void interp_nearest_nd_bwd_f32(
    const __global uchar* grad_out,
    __global float* grad_in_f32,
    const uint go_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)D_out * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    ulong plane = tmp / (ulong)D_out;

    ulong id = nearest_src_idx_bwd(od, D_in, D_out);
    ulong ih = nearest_src_idx_bwd(oh, H_in, H_out);
    ulong iw = nearest_src_idx_bwd(ow, W_in, W_out);
    ulong dst_pos = (((plane * (ulong)D_in + id) * (ulong)H_in + ih) * (ulong)W_in + iw);
    float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    atomic_add_f32(&grad_in_f32[dst_pos], g);
}
"#
);

pub(super) const INTERP_LINEAR1D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void linear_idx_lambda(
    ulong dst, uint in_sz, uint out_sz, uint align_corners,
    ulong* i0, ulong* i1, float* w0, float* w1
) {
    if (out_sz == in_sz) {
        *i0 = dst;
        *i1 = dst;
        *w0 = 1.0f;
        *w1 = 0.0f;
        return;
    }
    float real_idx;
    if (align_corners != 0u) {
        float scale = (out_sz > 1u) ? ((float)(in_sz - 1u) / (float)(out_sz - 1u)) : 0.0f;
        real_idx = scale * (float)dst;
    } else {
        float scale = (float)in_sz / (float)out_sz;
        real_idx = scale * ((float)dst + 0.5f) - 0.5f;
        if (real_idx < 0.0f) real_idx = 0.0f;
    }
    long idx0 = (long)floor(real_idx);
    if (idx0 < 0L) idx0 = 0L;
    if (idx0 >= (long)in_sz) idx0 = (long)in_sz - 1L;
    float l1 = real_idx - (float)idx0;
    if (l1 < 0.0f) l1 = 0.0f;
    if (l1 > 1.0f) l1 = 1.0f;
    *i0 = (ulong)idx0;
    *i1 = (idx0 + 1L < (long)in_sz) ? (ulong)(idx0 + 1L) : (ulong)idx0;
    *w1 = l1;
    *w0 = 1.0f - l1;
}

__kernel void interp_linear1d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint L_in,
    const uint L_out,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)L_out;
    if (gid >= total) return;
    ulong ol = gid % (ulong)L_out;
    ulong plane = gid / (ulong)L_out;

    ulong i0, i1;
    float w0, w1;
    linear_idx_lambda(ol, L_in, L_out, align_corners, &i0, &i1, &w0, &w1);
    ulong base = (ulong)x_off + plane * (ulong)L_in;
    float v = w0 * load_elem(x, base + i0, dtype_code) + w1 * load_elem(x, base + i1, dtype_code);
    store_elem(out, gid, dtype_code, v);
}
"#
);

pub(super) const INTERP_LINEAR1D_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void linear_idx_lambda_bwd(
    ulong dst, uint in_sz, uint out_sz, uint align_corners,
    ulong* i0, ulong* i1, float* w0, float* w1
) {
    if (out_sz == in_sz) {
        *i0 = dst;
        *i1 = dst;
        *w0 = 1.0f;
        *w1 = 0.0f;
        return;
    }
    float real_idx;
    if (align_corners != 0u) {
        float scale = (out_sz > 1u) ? ((float)(in_sz - 1u) / (float)(out_sz - 1u)) : 0.0f;
        real_idx = scale * (float)dst;
    } else {
        float scale = (float)in_sz / (float)out_sz;
        real_idx = scale * ((float)dst + 0.5f) - 0.5f;
        if (real_idx < 0.0f) real_idx = 0.0f;
    }
    long idx0 = (long)floor(real_idx);
    if (idx0 < 0L) idx0 = 0L;
    if (idx0 >= (long)in_sz) idx0 = (long)in_sz - 1L;
    float l1 = real_idx - (float)idx0;
    if (l1 < 0.0f) l1 = 0.0f;
    if (l1 > 1.0f) l1 = 1.0f;
    *i0 = (ulong)idx0;
    *i1 = (idx0 + 1L < (long)in_sz) ? (ulong)(idx0 + 1L) : (ulong)idx0;
    *w1 = l1;
    *w0 = 1.0f - l1;
}

__kernel void interp_linear1d_bwd_f32(
    const __global uchar* grad_out,
    __global float* grad_in_f32,
    const uint go_off,
    const uint planes,
    const uint L_in,
    const uint L_out,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)L_out;
    if (gid >= total) return;
    ulong ol = gid % (ulong)L_out;
    ulong plane = gid / (ulong)L_out;

    ulong i0, i1;
    float w0, w1;
    linear_idx_lambda_bwd(ol, L_in, L_out, align_corners, &i0, &i1, &w0, &w1);
    float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    ulong base = plane * (ulong)L_in;
    atomic_add_f32(&grad_in_f32[base + i0], g * w0);
    atomic_add_f32(&grad_in_f32[base + i1], g * w1);
}
"#
);

pub(super) const INTERP_BILINEAR2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void bilinear_idx_lambda(
    ulong dst, uint in_sz, uint out_sz, uint align_corners,
    ulong* i0, ulong* i1, float* w0, float* w1
) {
    if (out_sz == in_sz) {
        *i0 = dst;
        *i1 = dst;
        *w0 = 1.0f;
        *w1 = 0.0f;
        return;
    }
    float real_idx;
    if (align_corners != 0u) {
        float scale = (out_sz > 1u) ? ((float)(in_sz - 1u) / (float)(out_sz - 1u)) : 0.0f;
        real_idx = scale * (float)dst;
    } else {
        float scale = (float)in_sz / (float)out_sz;
        real_idx = scale * ((float)dst + 0.5f) - 0.5f;
        if (real_idx < 0.0f) real_idx = 0.0f;
    }
    long idx0 = (long)floor(real_idx);
    if (idx0 < 0L) idx0 = 0L;
    if (idx0 >= (long)in_sz) idx0 = (long)in_sz - 1L;
    float l1 = real_idx - (float)idx0;
    if (l1 < 0.0f) l1 = 0.0f;
    if (l1 > 1.0f) l1 = 1.0f;
    *i0 = (ulong)idx0;
    *i1 = (idx0 + 1L < (long)in_sz) ? (ulong)(idx0 + 1L) : (ulong)idx0;
    *w1 = l1;
    *w0 = 1.0f - l1;
}

__kernel void interp_bilinear2d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint H_in, const uint W_in,
    const uint H_out, const uint W_out,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    ulong ih0, ih1, iw0, iw1;
    float h0, h1, w0, w1;
    bilinear_idx_lambda(oh, H_in, H_out, align_corners, &ih0, &ih1, &h0, &h1);
    bilinear_idx_lambda(ow, W_in, W_out, align_corners, &iw0, &iw1, &w0, &w1);

    ulong base = (ulong)x_off + plane * (ulong)H_in * (ulong)W_in;
    float v00 = load_elem(x, base + ih0 * (ulong)W_in + iw0, dtype_code);
    float v01 = load_elem(x, base + ih0 * (ulong)W_in + iw1, dtype_code);
    float v10 = load_elem(x, base + ih1 * (ulong)W_in + iw0, dtype_code);
    float v11 = load_elem(x, base + ih1 * (ulong)W_in + iw1, dtype_code);
    float res = (h0 * w0) * v00 + (h0 * w1) * v01 + (h1 * w0) * v10 + (h1 * w1) * v11;
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(super) const INTERP_BILINEAR2D_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void bilinear_idx_lambda_bwd(
    ulong dst, uint in_sz, uint out_sz, uint align_corners,
    ulong* i0, ulong* i1, float* w0, float* w1
) {
    if (out_sz == in_sz) {
        *i0 = dst;
        *i1 = dst;
        *w0 = 1.0f;
        *w1 = 0.0f;
        return;
    }
    float real_idx;
    if (align_corners != 0u) {
        float scale = (out_sz > 1u) ? ((float)(in_sz - 1u) / (float)(out_sz - 1u)) : 0.0f;
        real_idx = scale * (float)dst;
    } else {
        float scale = (float)in_sz / (float)out_sz;
        real_idx = scale * ((float)dst + 0.5f) - 0.5f;
        if (real_idx < 0.0f) real_idx = 0.0f;
    }
    long idx0 = (long)floor(real_idx);
    if (idx0 < 0L) idx0 = 0L;
    if (idx0 >= (long)in_sz) idx0 = (long)in_sz - 1L;
    float l1 = real_idx - (float)idx0;
    if (l1 < 0.0f) l1 = 0.0f;
    if (l1 > 1.0f) l1 = 1.0f;
    *i0 = (ulong)idx0;
    *i1 = (idx0 + 1L < (long)in_sz) ? (ulong)(idx0 + 1L) : (ulong)idx0;
    *w1 = l1;
    *w0 = 1.0f - l1;
}

__kernel void interp_bilinear2d_bwd_f32(
    const __global uchar* grad_out,
    __global float* grad_in_f32,
    const uint go_off,
    const uint planes,
    const uint H_in, const uint W_in,
    const uint H_out, const uint W_out,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    ulong ih0, ih1, iw0, iw1;
    float h0, h1, w0, w1;
    bilinear_idx_lambda_bwd(oh, H_in, H_out, align_corners, &ih0, &ih1, &h0, &h1);
    bilinear_idx_lambda_bwd(ow, W_in, W_out, align_corners, &iw0, &iw1, &w0, &w1);

    float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    ulong base = plane * (ulong)H_in * (ulong)W_in;
    atomic_add_f32(&grad_in_f32[base + ih0 * (ulong)W_in + iw0], g * h0 * w0);
    atomic_add_f32(&grad_in_f32[base + ih0 * (ulong)W_in + iw1], g * h0 * w1);
    atomic_add_f32(&grad_in_f32[base + ih1 * (ulong)W_in + iw0], g * h1 * w0);
    atomic_add_f32(&grad_in_f32[base + ih1 * (ulong)W_in + iw1], g * h1 * w1);
}
"#
);

pub(super) const INTERP_BICUBIC2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline float cubic_conv1(float x) {
    const float A = -0.75f;
    return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
}
static inline float cubic_conv2(float x) {
    const float A = -0.75f;
    return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
}
static inline void cubic_axis_coeffs(
    ulong dst, uint in_sz, uint out_sz, uint align_corners,
    ulong idx[4], float c[4]
) {
    float real_idx;
    if (align_corners != 0u) {
        float scale = (out_sz > 1u) ? ((float)(in_sz - 1u) / (float)(out_sz - 1u)) : 0.0f;
        real_idx = scale * (float)dst;
    } else {
        float scale = (float)in_sz / (float)out_sz;
        real_idx = scale * ((float)dst + 0.5f) - 0.5f;
    }
    long base_idx = (long)floor(real_idx);
    if (base_idx >= (long)in_sz) base_idx = (long)in_sz - 1L;
    float t = real_idx - (float)base_idx;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    c[0] = cubic_conv2(t + 1.0f);
    c[1] = cubic_conv1(t);
    c[2] = cubic_conv1(1.0f - t);
    c[3] = cubic_conv2(2.0f - t);
    for (int j = 0; j < 4; ++j) {
        long p = base_idx - 1L + (long)j;
        if (p < 0L) p = 0L;
        if (p >= (long)in_sz) p = (long)in_sz - 1L;
        idx[j] = (ulong)p;
    }
}

__kernel void interp_bicubic2d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint H_in, const uint W_in,
    const uint H_out, const uint W_out,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    ulong base = (ulong)x_off + plane * (ulong)H_in * (ulong)W_in;
    if (H_in == H_out && W_in == W_out) {
        store_elem(out, gid, dtype_code, load_elem(x, base + oh * (ulong)W_in + ow, dtype_code));
        return;
    }
    ulong iy[4], ix[4];
    float cy[4], cx[4];
    cubic_axis_coeffs(oh, H_in, H_out, align_corners, iy, cy);
    cubic_axis_coeffs(ow, W_in, W_out, align_corners, ix, cx);

    float acc = 0.0f;
    for (int jj = 0; jj < 4; ++jj) {
        ulong row = base + iy[jj] * (ulong)W_in;
        float row_acc = 0.0f;
        for (int ii = 0; ii < 4; ++ii) {
            row_acc += cx[ii] * load_elem(x, row + ix[ii], dtype_code);
        }
        acc += cy[jj] * row_acc;
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

pub(super) const INTERP_BICUBIC2D_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline float cubic_conv1_bwd(float x) {
    const float A = -0.75f;
    return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
}
static inline float cubic_conv2_bwd(float x) {
    const float A = -0.75f;
    return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
}
static inline void cubic_axis_coeffs_bwd(
    ulong dst, uint in_sz, uint out_sz, uint align_corners,
    ulong idx[4], float c[4]
) {
    float real_idx;
    if (align_corners != 0u) {
        float scale = (out_sz > 1u) ? ((float)(in_sz - 1u) / (float)(out_sz - 1u)) : 0.0f;
        real_idx = scale * (float)dst;
    } else {
        float scale = (float)in_sz / (float)out_sz;
        real_idx = scale * ((float)dst + 0.5f) - 0.5f;
    }
    long base_idx = (long)floor(real_idx);
    if (base_idx >= (long)in_sz) base_idx = (long)in_sz - 1L;
    float t = real_idx - (float)base_idx;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    c[0] = cubic_conv2_bwd(t + 1.0f);
    c[1] = cubic_conv1_bwd(t);
    c[2] = cubic_conv1_bwd(1.0f - t);
    c[3] = cubic_conv2_bwd(2.0f - t);
    for (int j = 0; j < 4; ++j) {
        long p = base_idx - 1L + (long)j;
        if (p < 0L) p = 0L;
        if (p >= (long)in_sz) p = (long)in_sz - 1L;
        idx[j] = (ulong)p;
    }
}

__kernel void interp_bicubic2d_bwd_f32(
    const __global uchar* grad_out,
    __global float* grad_in_f32,
    const uint go_off,
    const uint planes,
    const uint H_in, const uint W_in,
    const uint H_out, const uint W_out,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    ulong base = plane * (ulong)H_in * (ulong)W_in;
    if (H_in == H_out && W_in == W_out) {
        grad_in_f32[base + oh * (ulong)W_in + ow] = g;
        return;
    }
    ulong iy[4], ix[4];
    float cy[4], cx[4];
    cubic_axis_coeffs_bwd(oh, H_in, H_out, align_corners, iy, cy);
    cubic_axis_coeffs_bwd(ow, W_in, W_out, align_corners, ix, cx);

    for (int jj = 0; jj < 4; ++jj) {
        ulong row = base + iy[jj] * (ulong)W_in;
        for (int ii = 0; ii < 4; ++ii) {
            atomic_add_f32(&grad_in_f32[row + ix[ii]], g * cy[jj] * cx[ii]);
        }
    }
}
"#
);

pub(super) const INTERP_TRILINEAR3D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void tri_idx_lambda(
    ulong dst, uint in_sz, uint out_sz, uint align_corners,
    ulong* i0, ulong* i1, float* w0, float* w1
) {
    if (out_sz == in_sz) {
        *i0 = dst;
        *i1 = dst;
        *w0 = 1.0f;
        *w1 = 0.0f;
        return;
    }
    float real_idx;
    if (align_corners != 0u) {
        float scale = (out_sz > 1u) ? ((float)(in_sz - 1u) / (float)(out_sz - 1u)) : 0.0f;
        real_idx = scale * (float)dst;
    } else {
        float scale = (float)in_sz / (float)out_sz;
        real_idx = scale * ((float)dst + 0.5f) - 0.5f;
        if (real_idx < 0.0f) real_idx = 0.0f;
    }
    long idx0 = (long)floor(real_idx);
    if (idx0 < 0L) idx0 = 0L;
    if (idx0 >= (long)in_sz) idx0 = (long)in_sz - 1L;
    float l1 = real_idx - (float)idx0;
    if (l1 < 0.0f) l1 = 0.0f;
    if (l1 > 1.0f) l1 = 1.0f;
    *i0 = (ulong)idx0;
    *i1 = (idx0 + 1L < (long)in_sz) ? (ulong)(idx0 + 1L) : (ulong)idx0;
    *w1 = l1;
    *w0 = 1.0f - l1;
}

__kernel void interp_trilinear3d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)D_out * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    ulong plane = tmp / (ulong)D_out;

    ulong id0, id1, ih0, ih1, iw0, iw1;
    float d0, d1, h0, h1, w0, w1;
    tri_idx_lambda(od, D_in, D_out, align_corners, &id0, &id1, &d0, &d1);
    tri_idx_lambda(oh, H_in, H_out, align_corners, &ih0, &ih1, &h0, &h1);
    tri_idx_lambda(ow, W_in, W_out, align_corners, &iw0, &iw1, &w0, &w1);

    ulong hw_in = (ulong)H_in * (ulong)W_in;
    ulong base = (ulong)x_off + plane * (ulong)D_in * hw_in;
    float res =
        (d0 * h0 * w0) * load_elem(x, base + id0 * hw_in + ih0 * (ulong)W_in + iw0, dtype_code) +
        (d0 * h0 * w1) * load_elem(x, base + id0 * hw_in + ih0 * (ulong)W_in + iw1, dtype_code) +
        (d0 * h1 * w0) * load_elem(x, base + id0 * hw_in + ih1 * (ulong)W_in + iw0, dtype_code) +
        (d0 * h1 * w1) * load_elem(x, base + id0 * hw_in + ih1 * (ulong)W_in + iw1, dtype_code) +
        (d1 * h0 * w0) * load_elem(x, base + id1 * hw_in + ih0 * (ulong)W_in + iw0, dtype_code) +
        (d1 * h0 * w1) * load_elem(x, base + id1 * hw_in + ih0 * (ulong)W_in + iw1, dtype_code) +
        (d1 * h1 * w0) * load_elem(x, base + id1 * hw_in + ih1 * (ulong)W_in + iw0, dtype_code) +
        (d1 * h1 * w1) * load_elem(x, base + id1 * hw_in + ih1 * (ulong)W_in + iw1, dtype_code);
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(super) const INTERP_TRILINEAR3D_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void tri_idx_lambda_bwd(
    ulong dst, uint in_sz, uint out_sz, uint align_corners,
    ulong* i0, ulong* i1, float* w0, float* w1
) {
    if (out_sz == in_sz) {
        *i0 = dst;
        *i1 = dst;
        *w0 = 1.0f;
        *w1 = 0.0f;
        return;
    }
    float real_idx;
    if (align_corners != 0u) {
        float scale = (out_sz > 1u) ? ((float)(in_sz - 1u) / (float)(out_sz - 1u)) : 0.0f;
        real_idx = scale * (float)dst;
    } else {
        float scale = (float)in_sz / (float)out_sz;
        real_idx = scale * ((float)dst + 0.5f) - 0.5f;
        if (real_idx < 0.0f) real_idx = 0.0f;
    }
    long idx0 = (long)floor(real_idx);
    if (idx0 < 0L) idx0 = 0L;
    if (idx0 >= (long)in_sz) idx0 = (long)in_sz - 1L;
    float l1 = real_idx - (float)idx0;
    if (l1 < 0.0f) l1 = 0.0f;
    if (l1 > 1.0f) l1 = 1.0f;
    *i0 = (ulong)idx0;
    *i1 = (idx0 + 1L < (long)in_sz) ? (ulong)(idx0 + 1L) : (ulong)idx0;
    *w1 = l1;
    *w0 = 1.0f - l1;
}

__kernel void interp_trilinear3d_bwd_f32(
    const __global uchar* grad_out,
    __global float* grad_in_f32,
    const uint go_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)D_out * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    ulong plane = tmp / (ulong)D_out;

    ulong id0, id1, ih0, ih1, iw0, iw1;
    float d0, d1, h0, h1, w0, w1;
    tri_idx_lambda_bwd(od, D_in, D_out, align_corners, &id0, &id1, &d0, &d1);
    tri_idx_lambda_bwd(oh, H_in, H_out, align_corners, &ih0, &ih1, &h0, &h1);
    tri_idx_lambda_bwd(ow, W_in, W_out, align_corners, &iw0, &iw1, &w0, &w1);

    float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    ulong hw_in = (ulong)H_in * (ulong)W_in;
    ulong base = plane * (ulong)D_in * hw_in;
    atomic_add_f32(&grad_in_f32[base + id0 * hw_in + ih0 * (ulong)W_in + iw0], g * d0 * h0 * w0);
    atomic_add_f32(&grad_in_f32[base + id0 * hw_in + ih0 * (ulong)W_in + iw1], g * d0 * h0 * w1);
    atomic_add_f32(&grad_in_f32[base + id0 * hw_in + ih1 * (ulong)W_in + iw0], g * d0 * h1 * w0);
    atomic_add_f32(&grad_in_f32[base + id0 * hw_in + ih1 * (ulong)W_in + iw1], g * d0 * h1 * w1);
    atomic_add_f32(&grad_in_f32[base + id1 * hw_in + ih0 * (ulong)W_in + iw0], g * d1 * h0 * w0);
    atomic_add_f32(&grad_in_f32[base + id1 * hw_in + ih0 * (ulong)W_in + iw1], g * d1 * h0 * w1);
    atomic_add_f32(&grad_in_f32[base + id1 * hw_in + ih1 * (ulong)W_in + iw0], g * d1 * h1 * w0);
    atomic_add_f32(&grad_in_f32[base + id1 * hw_in + ih1 * (ulong)W_in + iw1], g * d1 * h1 * w1);
}
"#
);

pub(super) const UNFOLD_IM2COL_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unfold_im2col_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint N,
    const uint C,
    const uint H, const uint W,
    const uint K_h, const uint K_w,
    const uint H_out, const uint W_out,
    const uint dh, const uint dw,
    const uint ph, const uint pw,
    const uint sh, const uint sw,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong c_col_total = (ulong)C * (ulong)K_h * (ulong)K_w;
    ulong l_total = (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)N * c_col_total * l_total;
    if (gid >= total) return;

    ulong l_idx = gid % l_total;
    ulong tmp = gid / l_total;
    ulong c_col = tmp % c_col_total;
    ulong n = tmp / c_col_total;

    ulong ow = l_idx % (ulong)W_out;
    ulong oh = l_idx / (ulong)W_out;
    ulong kw = c_col % (ulong)K_w;
    ulong ctmp = c_col / (ulong)K_w;
    ulong kh = ctmp % (ulong)K_h;
    ulong c = ctmp / (ulong)K_h;

    long ih = (long)oh * (long)sh + (long)kh * (long)dh - (long)ph;
    long iw = (long)ow * (long)sw + (long)kw * (long)dw - (long)pw;
    float v = 0.0f;
    if (ih >= 0L && ih < (long)H && iw >= 0L && iw < (long)W) {
        ulong pos = (ulong)x_off + (((n * (ulong)C + c) * (ulong)H + (ulong)ih) * (ulong)W + (ulong)iw);
        v = load_elem(x, pos, dtype_code);
    }
    store_elem(out, gid, dtype_code, v);
}
"#
);

pub(super) const FOLD_COL2IM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void fold_col2im_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint N,
    const uint C,
    const uint H, const uint W,
    const uint K_h, const uint K_w,
    const uint H_out, const uint W_out,
    const uint dh, const uint dw,
    const uint ph, const uint pw,
    const uint sh, const uint sw,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C * (ulong)H * (ulong)W;
    if (gid >= total) return;

    ulong iw = gid % (ulong)W;
    ulong tmp = gid / (ulong)W;
    ulong ih = tmp % (ulong)H;
    tmp /= (ulong)H;
    ulong c = tmp % (ulong)C;
    ulong n = tmp / (ulong)C;

    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong c_col_total = (ulong)C * k_hw;
    ulong l_total = (ulong)H_out * (ulong)W_out;
    ulong x_base = (ulong)x_off + n * c_col_total * l_total;

    float acc = 0.0f;
    for (uint kh = 0u; kh < K_h; ++kh) {
        long nh = (long)ih + (long)ph - (long)kh * (long)dh;
        if (nh < 0L || (nh % (long)sh) != 0L) continue;
        long oh = nh / (long)sh;
        if (oh >= (long)H_out) continue;
        for (uint kw = 0u; kw < K_w; ++kw) {
            long nw = (long)iw + (long)pw - (long)kw * (long)dw;
            if (nw < 0L || (nw % (long)sw) != 0L) continue;
            long ow = nw / (long)sw;
            if (ow >= (long)W_out) continue;
            ulong c_col = (c * (ulong)K_h + (ulong)kh) * (ulong)K_w + (ulong)kw;
            ulong l_idx = (ulong)oh * (ulong)W_out + (ulong)ow;
            acc += load_elem(x, x_base + c_col * l_total + l_idx, dtype_code);
        }
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

pub(super) const EMBEDDING_BAG_VALIDATE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void embedding_bag_validate_idx_off(
    const __global uchar* indices,
    const __global uchar* offsets,
    volatile __global uint* err_flag,
    const uint idx_off,
    const uint off_off,
    const uint V,
    const uint num_bags,
    const uint num_indices,
    const uint is_2d,
    const int idx_is_i64,
    const int off_is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (is_2d == 0u && gid < (ulong)num_bags) {
        long s = load_index(offsets, (ulong)off_off + gid, off_is_i64);
        long e = (gid + 1UL < (ulong)num_bags)
            ? load_index(offsets, (ulong)off_off + gid + 1UL, off_is_i64)
            : (long)num_indices;
        if (s < 0L || e < s || e > (long)num_indices || (gid == 0UL && s != 0L)) {
            atomic_or(err_flag, 1u);
        }
    }
    if (gid < (ulong)num_indices) {
        long idx = load_index(indices, (ulong)idx_off + gid, idx_is_i64);
        if (idx < 0L || idx >= (long)V) {
            atomic_or(err_flag, 2u);
        }
    }
}
"#
);

pub(super) const EMBEDDING_BAG_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void embedding_bag_fwd_float(
    const __global uchar* weight,
    const __global uchar* indices,
    const __global uchar* offsets,
    const __global uchar* psw,
    __global uchar* out,
    __global int* max_indices,
    volatile __global uint* err_flag,
    const uint w_off,
    const uint idx_off,
    const uint off_off,
    const uint psw_off,
    const uint V,
    const uint D,
    const uint num_bags,
    const uint num_indices,
    const uint fixed_bag_len,
    const uint is_2d,
    const uint mode_code,
    const uint has_psw,
    const long padding_idx,
    const int idx_is_i64,
    const int off_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)num_bags * (ulong)D;
    if (gid >= total) return;
    ulong d = gid % (ulong)D;
    ulong b = gid / (ulong)D;

    long start;
    long end;
    if (is_2d != 0u) {
        start = (long)(b * (ulong)fixed_bag_len);
        end = start + (long)fixed_bag_len;
    } else {
        start = load_index(offsets, (ulong)off_off + b, off_is_i64);
        end = (b + 1UL < (ulong)num_bags)
            ? load_index(offsets, (ulong)off_off + b + 1UL, off_is_i64)
            : (long)num_indices;
        if (start < 0L || end < start || end > (long)num_indices || (b == 0UL && start != 0L)) {
            atomic_or(err_flag, 1u);
            return;
        }
    }

    if (mode_code == 2u) {
        // Max
        float best = 0.0f;
        int best_idx = -1;
        int has_any = 0;
        for (long p = start; p < end; ++p) {
            long idx = load_index(indices, (ulong)idx_off + (ulong)p, idx_is_i64);
            if (idx < 0L || idx >= (long)V) {
                atomic_or(err_flag, 2u);
                return;
            }
            if (idx == padding_idx) continue;
            float v = load_elem(weight, (ulong)w_off + (ulong)idx * (ulong)D + d, dtype_code);
            if (has_any == 0 || v > best) {
                best = v;
                best_idx = (int)idx;
                has_any = 1;
            }
        }
        store_elem(out, gid, dtype_code, best);
        max_indices[gid] = best_idx;
    } else {
        // Sum (0) or Mean (1)
        float acc = 0.0f;
        ulong count = 0UL;
        for (long p = start; p < end; ++p) {
            long idx = load_index(indices, (ulong)idx_off + (ulong)p, idx_is_i64);
            if (idx < 0L || idx >= (long)V) {
                atomic_or(err_flag, 2u);
                return;
            }
            if (idx == padding_idx) continue;
            float v = load_elem(weight, (ulong)w_off + (ulong)idx * (ulong)D + d, dtype_code);
            if (has_psw != 0u) {
                float s = load_elem(psw, (ulong)psw_off + (ulong)p, dtype_code);
                acc += v * s;
            } else {
                acc += v;
            }
            count += 1UL;
        }
        if (mode_code == 1u && count > 0UL) {
            acc /= (float)count;
        }
        store_elem(out, gid, dtype_code, acc);
    }
}
"#
);

pub(super) const EMBEDDING_BAG_BWD_WEIGHT_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void embedding_bag_bwd_weight_f32(
    const __global uchar* grad_out,
    const __global uchar* indices,
    const __global uchar* offsets,
    const __global uchar* psw,
    const __global int* max_indices,
    __global float* grad_w_f32,
    volatile __global uint* err_flag,
    const uint go_off,
    const uint idx_off,
    const uint off_off,
    const uint psw_off,
    const uint max_off,
    const uint V,
    const uint D,
    const uint num_bags,
    const uint num_indices,
    const uint fixed_bag_len,
    const uint is_2d,
    const uint mode_code,
    const uint has_psw,
    const long padding_idx,
    const int idx_is_i64,
    const int off_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)num_bags * (ulong)D;
    if (gid >= total) return;
    ulong d = gid % (ulong)D;
    ulong b = gid / (ulong)D;
    float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);

    long start;
    long end;
    if (is_2d != 0u) {
        start = (long)(b * (ulong)fixed_bag_len);
        end = start + (long)fixed_bag_len;
    } else {
        start = load_index(offsets, (ulong)off_off + b, off_is_i64);
        end = (b + 1UL < (ulong)num_bags)
            ? load_index(offsets, (ulong)off_off + b + 1UL, off_is_i64)
            : (long)num_indices;
        if (start < 0L || end < start || end > (long)num_indices || (b == 0UL && start != 0L)) {
            atomic_or(err_flag, 1u);
            return;
        }
    }

    if (mode_code == 2u) {
        for (long p = start; p < end; ++p) {
            long idx = load_index(indices, (ulong)idx_off + (ulong)p, idx_is_i64);
            if (idx < 0L || idx >= (long)V) {
                atomic_or(err_flag, 2u);
                return;
            }
        }
        int midx = max_indices[(ulong)max_off + gid];
        if (midx == -1) return;
        if (midx < 0 || (long)midx >= (long)V) {
            atomic_or(err_flag, 2u);
            return;
        }
        if ((long)midx != padding_idx) {
            atomic_add_f32(&grad_w_f32[(ulong)midx * (ulong)D + d], g);
        }
        return;
    }

    if (mode_code == 1u) {
        ulong count = 0UL;
        for (long p = start; p < end; ++p) {
            long idx = load_index(indices, (ulong)idx_off + (ulong)p, idx_is_i64);
            if (idx < 0L || idx >= (long)V) {
                atomic_or(err_flag, 2u);
                return;
            }
            if (idx != padding_idx) count += 1UL;
        }
        if (count == 0UL) return;
        float g_scaled = g / (float)count;
        for (long p = start; p < end; ++p) {
            long idx = load_index(indices, (ulong)idx_off + (ulong)p, idx_is_i64);
            if (idx < 0L || idx >= (long)V) {
                atomic_or(err_flag, 2u);
                return;
            }
            if (idx == padding_idx) continue;
            atomic_add_f32(&grad_w_f32[(ulong)idx * (ulong)D + d], g_scaled);
        }
    } else {
        for (long p = start; p < end; ++p) {
            long idx = load_index(indices, (ulong)idx_off + (ulong)p, idx_is_i64);
            if (idx < 0L || idx >= (long)V) {
                atomic_or(err_flag, 2u);
                return;
            }
            if (idx == padding_idx) continue;
            float contrib = (has_psw != 0u)
                ? (g * load_elem(psw, (ulong)psw_off + (ulong)p, dtype_code))
                : g;
            atomic_add_f32(&grad_w_f32[(ulong)idx * (ulong)D + d], contrib);
        }
    }
}
"#
);

pub(super) const EMBEDDING_BAG_BWD_PSW_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void embedding_bag_bwd_psw_float(
    const __global uchar* grad_out,
    const __global uchar* weight,
    const __global uchar* indices,
    const __global uchar* offsets,
    __global uchar* grad_psw,
    volatile __global uint* err_flag,
    const uint go_off,
    const uint w_off,
    const uint idx_off,
    const uint off_off,
    const uint V,
    const uint D,
    const uint num_bags,
    const uint num_indices,
    const uint fixed_bag_len,
    const uint is_2d,
    const long padding_idx,
    const int idx_is_i64,
    const int off_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (is_2d == 0u && gid < (ulong)num_bags) {
        long s = load_index(offsets, (ulong)off_off + gid, off_is_i64);
        long e = (gid + 1UL < (ulong)num_bags)
            ? load_index(offsets, (ulong)off_off + gid + 1UL, off_is_i64)
            : (long)num_indices;
        if (s < 0L || e < s || e > (long)num_indices || (gid == 0UL && s != 0L)) {
            atomic_or(err_flag, 1u);
            return;
        }
    }
    if (gid >= (ulong)num_indices) return;
    ulong p = gid;

    long idx = load_index(indices, (ulong)idx_off + p, idx_is_i64);
    if (idx < 0L || idx >= (long)V) {
        atomic_or(err_flag, 2u);
        return;
    }
    if (idx == padding_idx) {
        store_elem(grad_psw, p, dtype_code, 0.0f);
        return;
    }

    ulong b;
    if (is_2d != 0u) {
        b = p / (ulong)fixed_bag_len;
    } else {
        long first_off = load_index(offsets, (ulong)off_off, off_is_i64);
        if (first_off != 0L) {
            atomic_or(err_flag, 1u);
            return;
        }
        // upper_bound(offsets, p) - 1
        ulong lo = 0UL;
        ulong hi = (ulong)num_bags;
        while (lo < hi) {
            ulong mid = lo + ((hi - lo) >> 1UL);
            long v = load_index(offsets, (ulong)off_off + mid, off_is_i64);
            if (v <= (long)p) {
                lo = mid + 1UL;
            } else {
                hi = mid;
            }
        }
        b = (lo > 0UL) ? (lo - 1UL) : 0UL;
        long bs = load_index(offsets, (ulong)off_off + b, off_is_i64);
        long be = (b + 1UL < (ulong)num_bags)
            ? load_index(offsets, (ulong)off_off + b + 1UL, off_is_i64)
            : (long)num_indices;
        if (bs < 0L || be < bs || be > (long)num_indices) {
            atomic_or(err_flag, 1u);
            return;
        }
    }

    ulong go_base = (ulong)go_off + b * (ulong)D;
    ulong w_base = (ulong)w_off + (ulong)idx * (ulong)D;
    float dot = 0.0f;
    for (uint d = 0u; d < D; ++d) {
        dot += load_elem(grad_out, go_base + (ulong)d, dtype_code)
             * load_elem(weight, w_base + (ulong)d, dtype_code);
    }
    store_elem(grad_psw, p, dtype_code, dot);
}
"#
);

pub(super) const CSR_SPMM_VALIDATE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void csr_spmm_validate_indices(
    const __global uchar* crow,
    const __global uchar* col,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint M,
    const uint K,
    const uint nnz,
    const int crow_is_i64,
    const int col_is_i64
) {
    ulong row = (ulong)get_global_id(0);
    if (row >= (ulong)M) return;
    long start = load_index(crow, (ulong)crow_off + row, crow_is_i64);
    long end = load_index(crow, (ulong)crow_off + row + 1UL, crow_is_i64);
    if (start < 0L || end < start || end > (long)nnz) {
        atomic_or(err_flag, 1u);
        return;
    }
    for (long p = start; p < end; ++p) {
        long c = load_index(col, (ulong)col_off + (ulong)p, col_is_i64);
        if (c < 0L || c >= (long)K) {
            atomic_or(err_flag, 2u);
            return;
        }
    }
}
"#
);

pub(super) const CSR_SPMM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void csr_spmm_float(
    const __global uchar* crow,
    const __global uchar* col,
    const __global uchar* values,
    const __global uchar* dense_b,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint val_off,
    const uint b_off,
    const uint sb_r,
    const uint sb_c,
    const uint M,
    const uint K,
    const uint N,
    const uint nnz,
    const int crow_is_i64,
    const int col_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)M * (ulong)N;
    if (gid >= total) return;
    ulong j = gid % (ulong)N;
    ulong row = gid / (ulong)N;

    long start = load_index(crow, (ulong)crow_off + row, crow_is_i64);
    long end = load_index(crow, (ulong)crow_off + row + 1UL, crow_is_i64);
    if (start < 0L || end < start || end > (long)nnz) {
        atomic_or(err_flag, 1u);
        return;
    }

    float acc = 0.0f;
    for (long p = start; p < end; ++p) {
        long c = load_index(col, (ulong)col_off + (ulong)p, col_is_i64);
        if (c < 0L || c >= (long)K) {
            atomic_or(err_flag, 2u);
            return;
        }
        float av = load_elem(values, (ulong)val_off + (ulong)p, dtype_code);
        ulong b_pos = (ulong)b_off + (ulong)c * (ulong)sb_r + j * (ulong)sb_c;
        float bv = load_elem(dense_b, b_pos, dtype_code);
        acc += av * bv;
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);
