use crate::igpu::kernels::dtype_conv_header_str;

pub(super) const CONV1D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv1d_fwd_float(
    const __global uchar* x,
    const __global uchar* w,
    const __global uchar* bias,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint b_off,
    const uint has_bias,
    const uint N,
    const uint C_in,
    const uint L_in,
    const uint C_out,
    const uint K,
    const uint L_out,
    const uint stride,
    const uint padding,
    const uint dilation,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_out * (ulong)L_out;
    if (gid >= total) return;
    ulong ol = gid % (ulong)L_out;
    ulong tmp = gid / (ulong)L_out;
    ulong oc = tmp % (ulong)C_out;
    ulong n = tmp / (ulong)C_out;

    uint c_out_g = C_out / groups;
    uint c_in_g = C_in / groups;
    uint g = (uint)oc / c_out_g;
    uint ic_start = g * c_in_g;

    float acc = (has_bias != 0u) ? load_elem(bias, (ulong)b_off + oc, dtype_code) : 0.0f;
    ulong x_n_base = (ulong)x_off + n * (ulong)C_in * (ulong)L_in;
    ulong w_oc_base = (ulong)w_off + oc * (ulong)c_in_g * (ulong)K;

    for (uint icl = 0u; icl < c_in_g; ++icl) {
        ulong x_c_base = x_n_base + (ulong)(ic_start + icl) * (ulong)L_in;
        ulong w_c_base = w_oc_base + (ulong)icl * (ulong)K;
        for (uint k = 0u; k < K; ++k) {
            long il = (long)ol * (long)stride + (long)k * (long)dilation - (long)padding;
            if (il >= 0L && il < (long)L_in) {
                float xv = load_elem(x, x_c_base + (ulong)il, dtype_code);
                float wv = load_elem(w, w_c_base + (ulong)k, dtype_code);
                acc += xv * wv;
            }
        }
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV1D_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv1d_bwd_x_float(
    const __global uchar* grad_out,
    const __global uchar* w,
    __global uchar* grad_x,
    const uint go_off,
    const uint w_off,
    const uint N,
    const uint C_in,
    const uint L_in,
    const uint C_out,
    const uint K,
    const uint L_out,
    const uint stride,
    const uint padding,
    const uint dilation,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_in * (ulong)L_in;
    if (gid >= total) return;
    ulong il = gid % (ulong)L_in;
    ulong tmp = gid / (ulong)L_in;
    ulong ic = tmp % (ulong)C_in;
    ulong n = tmp / (ulong)C_in;

    uint c_in_g = C_in / groups;
    uint c_out_g = C_out / groups;
    uint g = (uint)ic / c_in_g;
    uint icl = (uint)ic % c_in_g;
    uint oc_start = g * c_out_g;

    float acc = 0.0f;
    ulong go_n_base = (ulong)go_off + n * (ulong)C_out * (ulong)L_out;
    for (uint ocl = 0u; ocl < c_out_g; ++ocl) {
        uint oc = oc_start + ocl;
        ulong go_c_base = go_n_base + (ulong)oc * (ulong)L_out;
        ulong w_c_base = (ulong)w_off + ((ulong)oc * (ulong)c_in_g + (ulong)icl) * (ulong)K;
        for (uint k = 0u; k < K; ++k) {
            long num = (long)il + (long)padding - (long)k * (long)dilation;
            if (num >= 0L && (num % (long)stride) == 0L) {
                long ol = num / (long)stride;
                if (ol < (long)L_out) {
                    float gv = load_elem(grad_out, go_c_base + (ulong)ol, dtype_code);
                    float wv = load_elem(w, w_c_base + (ulong)k, dtype_code);
                    acc += gv * wv;
                }
            }
        }
    }
    store_elem(grad_x, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV1D_BWD_W_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv1d_bwd_w_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* grad_w,
    const uint go_off,
    const uint x_off,
    const uint N,
    const uint C_in,
    const uint L_in,
    const uint C_out,
    const uint K,
    const uint L_out,
    const uint stride,
    const uint padding,
    const uint dilation,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    uint c_in_g = C_in / groups;
    ulong total = (ulong)C_out * (ulong)c_in_g * (ulong)K;
    if (gid >= total) return;
    ulong k = gid % (ulong)K;
    ulong tmp = gid / (ulong)K;
    ulong icl = tmp % (ulong)c_in_g;
    ulong oc = tmp / (ulong)c_in_g;

    uint c_out_g = C_out / groups;
    uint g = (uint)oc / c_out_g;
    uint ic = g * c_in_g + (uint)icl;

    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong go_base = (ulong)go_off + ((ulong)n * (ulong)C_out + oc) * (ulong)L_out;
        ulong x_base = (ulong)x_off + ((ulong)n * (ulong)C_in + (ulong)ic) * (ulong)L_in;
        for (uint ol = 0u; ol < L_out; ++ol) {
            long il = (long)ol * (long)stride + (long)k * (long)dilation - (long)padding;
            if (il >= 0L && il < (long)L_in) {
                float gv = load_elem(grad_out, go_base + (ulong)ol, dtype_code);
                float xv = load_elem(x, x_base + (ulong)il, dtype_code);
                acc += gv * xv;
            }
        }
    }
    store_elem(grad_w, gid, dtype_code, acc);
}
"#
);

/// Shared bias-gradient reduction for both Conv1d (`spatial = L_out`) and Conv2d (`spatial = H_out * W_out`).
pub(super) const CONV_BWD_BIAS_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_bwd_bias_float(
    const __global uchar* grad_out,
    __global uchar* grad_bias,
    const uint go_off,
    const uint N,
    const uint C_out,
    const uint spatial,
    const int dtype_code
) {
    uint oc = get_global_id(0);
    if (oc >= C_out) return;
    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong base = (ulong)go_off + ((ulong)n * (ulong)C_out + (ulong)oc) * (ulong)spatial;
        for (uint s = 0u; s < spatial; ++s) {
            acc += load_elem(grad_out, base + (ulong)s, dtype_code);
        }
    }
    store_elem(grad_bias, (ulong)oc, dtype_code, acc);
}
"#
);

pub(super) const CONV2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv2d_fwd_float(
    const __global uchar* x,
    const __global uchar* w,
    const __global uchar* bias,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint b_off,
    const uint has_bias,
    const uint N,
    const uint C_in,
    const uint H_in,
    const uint W_in,
    const uint C_out,
    const uint K_h,
    const uint K_w,
    const uint H_out,
    const uint W_out,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint dh,
    const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_out * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong oc = tmp % (ulong)C_out;
    ulong n = tmp / (ulong)C_out;

    uint c_out_g = C_out / groups;
    uint c_in_g = C_in / groups;
    uint g = (uint)oc / c_out_g;
    uint ic_start = g * c_in_g;

    float acc = (has_bias != 0u) ? load_elem(bias, (ulong)b_off + oc, dtype_code) : 0.0f;
    ulong hw_in = (ulong)H_in * (ulong)W_in;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong x_n_base = (ulong)x_off + n * (ulong)C_in * hw_in;
    ulong w_oc_base = (ulong)w_off + oc * (ulong)c_in_g * k_hw;

    for (uint icl = 0u; icl < c_in_g; ++icl) {
        ulong x_c_base = x_n_base + (ulong)(ic_start + icl) * hw_in;
        ulong w_c_base = w_oc_base + (ulong)icl * k_hw;
        for (uint kh = 0u; kh < K_h; ++kh) {
            long ih = (long)oh * (long)sh + (long)kh * (long)dh - (long)ph;
            if (ih < 0L || ih >= (long)H_in) continue;
            ulong x_row = x_c_base + (ulong)ih * (ulong)W_in;
            ulong w_row = w_c_base + (ulong)kh * (ulong)K_w;
            for (uint kw = 0u; kw < K_w; ++kw) {
                long iw = (long)ow * (long)sw + (long)kw * (long)dw - (long)pw;
                if (iw >= 0L && iw < (long)W_in) {
                    float xv = load_elem(x, x_row + (ulong)iw, dtype_code);
                    float wv = load_elem(w, w_row + (ulong)kw, dtype_code);
                    acc += xv * wv;
                }
            }
        }
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV2D_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv2d_bwd_x_float(
    const __global uchar* grad_out,
    const __global uchar* w,
    __global uchar* grad_x,
    const uint go_off,
    const uint w_off,
    const uint N,
    const uint C_in,
    const uint H_in,
    const uint W_in,
    const uint C_out,
    const uint K_h,
    const uint K_w,
    const uint H_out,
    const uint W_out,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint dh,
    const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_in * (ulong)H_in * (ulong)W_in;
    if (gid >= total) return;
    ulong iw = gid % (ulong)W_in;
    ulong tmp = gid / (ulong)W_in;
    ulong ih = tmp % (ulong)H_in;
    tmp /= (ulong)H_in;
    ulong ic = tmp % (ulong)C_in;
    ulong n = tmp / (ulong)C_in;

    uint c_in_g = C_in / groups;
    uint c_out_g = C_out / groups;
    uint g = (uint)ic / c_in_g;
    uint icl = (uint)ic % c_in_g;
    uint oc_start = g * c_out_g;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong go_n_base = (ulong)go_off + n * (ulong)C_out * hw_out;

    float acc = 0.0f;
    for (uint ocl = 0u; ocl < c_out_g; ++ocl) {
        uint oc = oc_start + ocl;
        ulong go_c_base = go_n_base + (ulong)oc * hw_out;
        ulong w_c_base = (ulong)w_off + ((ulong)oc * (ulong)c_in_g + (ulong)icl) * k_hw;
        for (uint kh = 0u; kh < K_h; ++kh) {
            long nh = (long)ih + (long)ph - (long)kh * (long)dh;
            if (nh < 0L || (nh % (long)sh) != 0L) continue;
            long oh = nh / (long)sh;
            if (oh >= (long)H_out) continue;
            ulong go_row = go_c_base + (ulong)oh * (ulong)W_out;
            ulong w_row = w_c_base + (ulong)kh * (ulong)K_w;
            for (uint kw = 0u; kw < K_w; ++kw) {
                long nw = (long)iw + (long)pw - (long)kw * (long)dw;
                if (nw >= 0L && (nw % (long)sw) == 0L) {
                    long ow = nw / (long)sw;
                    if (ow < (long)W_out) {
                        float gv = load_elem(grad_out, go_row + (ulong)ow, dtype_code);
                        float wv = load_elem(w, w_row + (ulong)kw, dtype_code);
                        acc += gv * wv;
                    }
                }
            }
        }
    }
    store_elem(grad_x, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV2D_BWD_W_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv2d_bwd_w_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* grad_w,
    const uint go_off,
    const uint x_off,
    const uint N,
    const uint C_in,
    const uint H_in,
    const uint W_in,
    const uint C_out,
    const uint K_h,
    const uint K_w,
    const uint H_out,
    const uint W_out,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint dh,
    const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    uint c_in_g = C_in / groups;
    ulong total = (ulong)C_out * (ulong)c_in_g * (ulong)K_h * (ulong)K_w;
    if (gid >= total) return;
    ulong kw = gid % (ulong)K_w;
    ulong tmp = gid / (ulong)K_w;
    ulong kh = tmp % (ulong)K_h;
    tmp /= (ulong)K_h;
    ulong icl = tmp % (ulong)c_in_g;
    ulong oc = tmp / (ulong)c_in_g;

    uint c_out_g = C_out / groups;
    uint g = (uint)oc / c_out_g;
    uint ic = g * c_in_g + (uint)icl;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong hw_in = (ulong)H_in * (ulong)W_in;

    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong go_c_base = (ulong)go_off + ((ulong)n * (ulong)C_out + oc) * hw_out;
        ulong x_c_base = (ulong)x_off + ((ulong)n * (ulong)C_in + (ulong)ic) * hw_in;
        for (uint oh = 0u; oh < H_out; ++oh) {
            long ih = (long)oh * (long)sh + (long)kh * (long)dh - (long)ph;
            if (ih < 0L || ih >= (long)H_in) continue;
            ulong go_row = go_c_base + (ulong)oh * (ulong)W_out;
            ulong x_row = x_c_base + (ulong)ih * (ulong)W_in;
            for (uint ow = 0u; ow < W_out; ++ow) {
                long iw = (long)ow * (long)sw + (long)kw * (long)dw - (long)pw;
                if (iw >= 0L && iw < (long)W_in) {
                    float gv = load_elem(grad_out, go_row + (ulong)ow, dtype_code);
                    float xv = load_elem(x, x_row + (ulong)iw, dtype_code);
                    acc += gv * xv;
                }
            }
        }
    }
    store_elem(grad_w, gid, dtype_code, acc);
}
"#
);

pub(super) const MAX_POOL2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_pool2d_fwd_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint planes,
    const uint H,
    const uint W,
    const uint H_out,
    const uint W_out,
    const uint kh,
    const uint kw,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    ulong x_plane = (ulong)x_off + plane * (ulong)H * (ulong)W;
    float best = -INFINITY;
    int best_idx = -1;
    for (uint ky = 0u; ky < kh; ++ky) {
        long ih = (long)oh * (long)sh + (long)ky - (long)ph;
        if (ih < 0L || ih >= (long)H) continue;
        for (uint kx = 0u; kx < kw; ++kx) {
            long iw = (long)ow * (long)sw + (long)kx - (long)pw;
            if (iw < 0L || iw >= (long)W) continue;
            long spatial = ih * (long)W + iw;
            float v = load_elem(x, x_plane + (ulong)spatial, dtype_code);
            if (best_idx < 0 || (!isnan(best) && isnan(v)) || (v > best)) {
                best = v;
                best_idx = (int)spatial;
            }
        }
    }
    store_elem(vals_out, gid, dtype_code, best);
    idxs_out[gid] = (best_idx < 0) ? 0 : best_idx;
}
"#
);

pub(super) const MAX_POOL2D_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_pool2d_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* indices,
    __global float* grad_in_f32,
    volatile __global uint* oob_flag,
    const uint go_off,
    const uint idx_off,
    const uint total_out,
    const uint out_plane_size,
    const uint in_plane_size,
    const int is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_out) return;
    ulong plane = gid / (ulong)out_plane_size;
    long spatial = load_index(indices, (ulong)idx_off + gid, is_i64);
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

pub(super) const AVG_POOL2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void avg_pool2d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint H,
    const uint W,
    const uint H_out,
    const uint W_out,
    const uint kh,
    const uint kw,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint count_include_pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    long h_start = (long)oh * (long)sh - (long)ph;
    long w_start = (long)ow * (long)sw - (long)pw;
    long h_end = h_start + (long)kh;
    long w_end = w_start + (long)kw;
    long ih_s = (h_start > 0L) ? h_start : 0L;
    long iw_s = (w_start > 0L) ? w_start : 0L;
    long ih_e = (h_end < (long)H) ? h_end : (long)H;
    long iw_e = (w_end < (long)W) ? w_end : (long)W;

    ulong x_plane = (ulong)x_off + plane * (ulong)H * (ulong)W;
    float sum = 0.0f;
    for (long ih = ih_s; ih < ih_e; ++ih) {
        ulong row = x_plane + (ulong)ih * (ulong)W;
        for (long iw = iw_s; iw < iw_e; ++iw) {
            sum += load_elem(x, row + (ulong)iw, dtype_code);
        }
    }
    long valid_h = (ih_e > ih_s) ? (ih_e - ih_s) : 0L;
    long valid_w = (iw_e > iw_s) ? (iw_e - iw_s) : 0L;
    float denom = (count_include_pad != 0u) ? (float)((ulong)kh * (ulong)kw) : (float)(valid_h * valid_w);
    float res = (denom > 0.0f) ? (sum / denom) : 0.0f;
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(super) const AVG_POOL2D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void avg_pool2d_bwd_float(
    const __global uchar* grad_out,
    __global uchar* grad_in,
    const uint go_off,
    const uint planes,
    const uint H,
    const uint W,
    const uint H_out,
    const uint W_out,
    const uint kh,
    const uint kw,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint count_include_pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H * (ulong)W;
    if (gid >= total) return;
    ulong iw = gid % (ulong)W;
    ulong tmp = gid / (ulong)W;
    ulong ih = tmp % (ulong)H;
    ulong plane = tmp / (ulong)H;

    long oh_num = (long)ih + (long)ph - (long)kh + 1L;
    long oh_s = (oh_num <= 0L) ? 0L : ((oh_num + (long)sh - 1L) / (long)sh);
    long oh_e = ((long)ih + (long)ph) / (long)sh;
    if (oh_e >= (long)H_out) oh_e = (long)H_out - 1L;

    long ow_num = (long)iw + (long)pw - (long)kw + 1L;
    long ow_s = (ow_num <= 0L) ? 0L : ((ow_num + (long)sw - 1L) / (long)sw);
    long ow_e = ((long)iw + (long)pw) / (long)sw;
    if (ow_e >= (long)W_out) ow_e = (long)W_out - 1L;

    ulong go_plane = (ulong)go_off + plane * (ulong)H_out * (ulong)W_out;
    float acc = 0.0f;
    for (long oh = oh_s; oh <= oh_e; ++oh) {
        long h_start = oh * (long)sh - (long)ph;
        long h_end = h_start + (long)kh;
        long ih_s = (h_start > 0L) ? h_start : 0L;
        long ih_e = (h_end < (long)H) ? h_end : (long)H;
        long valid_h = (ih_e > ih_s) ? (ih_e - ih_s) : 0L;
        ulong go_row = go_plane + (ulong)oh * (ulong)W_out;
        for (long ow = ow_s; ow <= ow_e; ++ow) {
            long w_start = ow * (long)sw - (long)pw;
            long w_end = w_start + (long)kw;
            long iw_s = (w_start > 0L) ? w_start : 0L;
            long iw_e = (w_end < (long)W) ? w_end : (long)W;
            long valid_w = (iw_e > iw_s) ? (iw_e - iw_s) : 0L;
            float denom = (count_include_pad != 0u) ? (float)((ulong)kh * (ulong)kw) : (float)(valid_h * valid_w);
            if (denom > 0.0f) {
                acc += load_elem(grad_out, go_row + (ulong)ow, dtype_code) / denom;
            }
        }
    }
    store_elem(grad_in, gid, dtype_code, acc);
}
"#
);

pub(super) const PAD_CONST_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void pad_const_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint out_numel,
    const uint rank,
    const float pad_value,
    const int dtype_code,
    const uint od0, const uint od1, const uint od2, const uint od3,
    const uint od4, const uint od5, const uint od6, const uint od7,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint is0, const uint is1, const uint is2, const uint is3,
    const uint is4, const uint is5, const uint is6, const uint is7,
    const int pl0, const int pl1, const int pl2, const int pl3,
    const int pl4, const int pl5, const int pl6, const int pl7
) {
    uint gid = get_global_id(0);
    if (gid >= out_numel) return;
    uint od[8] = {od0, od1, od2, od3, od4, od5, od6, od7};
    uint id[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint is_arr[8] = {is0, is1, is2, is3, is4, is5, is6, is7};
    int pl[8] = {pl0, pl1, pl2, pl3, pl4, pl5, pl6, pl7};

    uint rem = gid;
    ulong src_pos = (ulong)x_off;
    int in_bounds = 1;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint dim = od[i];
        uint coord = rem % dim;
        rem /= dim;
        int in_coord = (int)coord - pl[i];
        if (in_coord < 0 || in_coord >= (int)id[i]) {
            in_bounds = 0;
        } else {
            src_pos += (ulong)in_coord * (ulong)is_arr[i];
        }
    }
    float res = (in_bounds != 0) ? load_elem(x, src_pos, dtype_code) : pad_value;
    store_elem(out, (ulong)gid, dtype_code, res);
}
"#
);

pub(super) const PAD_CONST_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void pad_const_nd_float(
    const __global uchar* x,
    __global uchar* out,
    const __global int* meta,
    const uint x_off,
    const uint out_numel,
    const uint rank,
    const float pad_value,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= out_numel) return;
    uint rem = gid;
    ulong src_pos = (ulong)x_off;
    int in_bounds = 1;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint odim = (uint)meta[i];
        uint idim = (uint)meta[rank + (uint)i];
        uint istride = (uint)meta[2u * rank + (uint)i];
        int pl = meta[3u * rank + (uint)i];
        uint coord = rem % odim;
        rem /= odim;
        int in_coord = (int)coord - pl;
        if (in_coord < 0 || in_coord >= (int)idim) {
            in_bounds = 0;
        } else {
            src_pos += (ulong)in_coord * (ulong)istride;
        }
    }
    float res = (in_bounds != 0) ? load_elem(x, src_pos, dtype_code) : pad_value;
    store_elem(out, (ulong)gid, dtype_code, res);
}
"#
);
