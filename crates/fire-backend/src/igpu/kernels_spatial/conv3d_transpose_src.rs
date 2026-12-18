use crate::igpu::kernels::dtype_conv_header_str;

/// Shared bias-fill kernel for zero-input-channel Conv3d and ConvTranspose1d/2d/3d forward.
pub(super) const CONV_FILL_BIAS_SPATIAL_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_fill_bias_spatial_float(
    const __global uchar* bias,
    __global uchar* out,
    const uint b_off,
    const uint N,
    const uint C_out,
    const uint spatial,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_out * (ulong)spatial;
    if (gid >= total) return;
    ulong oc = (gid / (ulong)spatial) % (ulong)C_out;
    float bv = load_elem(bias, (ulong)b_off + oc, dtype_code);
    store_elem(out, gid, dtype_code, bv);
}
"#
);

/// Shared bias-gradient reduction for Conv3d and ConvTranspose1d/2d/3d.
pub(super) const CONV_BWD_BIAS_SPATIAL_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_bwd_bias_spatial_float(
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

pub(super) const CONV3D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv3d_fwd_float(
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
    const uint D_in, const uint H_in, const uint W_in,
    const uint C_out,
    const uint K_d, const uint K_h, const uint K_w,
    const uint D_out, const uint H_out, const uint W_out,
    const uint sd, const uint sh, const uint sw,
    const uint pd, const uint ph, const uint pw,
    const uint dd, const uint dh, const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_out * (ulong)D_out * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    tmp /= (ulong)D_out;
    ulong oc = tmp % (ulong)C_out;
    ulong n = tmp / (ulong)C_out;

    uint c_out_g = C_out / groups;
    uint c_in_g = C_in / groups;
    uint g = (uint)oc / c_out_g;
    uint ic_start = g * c_in_g;

    float acc = (has_bias != 0u) ? load_elem(bias, (ulong)b_off + oc, dtype_code) : 0.0f;
    ulong hw_in = (ulong)H_in * (ulong)W_in;
    ulong dhw_in = (ulong)D_in * hw_in;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong k_dhw = (ulong)K_d * k_hw;
    ulong x_n_base = (ulong)x_off + n * (ulong)C_in * dhw_in;
    ulong w_oc_base = (ulong)w_off + oc * (ulong)c_in_g * k_dhw;

    for (uint icl = 0u; icl < c_in_g; ++icl) {
        ulong x_c_base = x_n_base + (ulong)(ic_start + icl) * dhw_in;
        ulong w_c_base = w_oc_base + (ulong)icl * k_dhw;
        for (uint kd = 0u; kd < K_d; ++kd) {
            long id = (long)od * (long)sd + (long)kd * (long)dd - (long)pd;
            if (id < 0L || id >= (long)D_in) continue;
            ulong x_d = x_c_base + (ulong)id * hw_in;
            ulong w_d = w_c_base + (ulong)kd * k_hw;
            for (uint kh = 0u; kh < K_h; ++kh) {
                long ih = (long)oh * (long)sh + (long)kh * (long)dh - (long)ph;
                if (ih < 0L || ih >= (long)H_in) continue;
                ulong x_h = x_d + (ulong)ih * (ulong)W_in;
                ulong w_h = w_d + (ulong)kh * (ulong)K_w;
                for (uint kw = 0u; kw < K_w; ++kw) {
                    long iw = (long)ow * (long)sw + (long)kw * (long)dw - (long)pw;
                    if (iw >= 0L && iw < (long)W_in) {
                        float xv = load_elem(x, x_h + (ulong)iw, dtype_code);
                        float wv = load_elem(w, w_h + (ulong)kw, dtype_code);
                        acc += xv * wv;
                    }
                }
            }
        }
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV3D_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv3d_bwd_x_float(
    const __global uchar* grad_out,
    const __global uchar* w,
    __global uchar* grad_x,
    const uint go_off,
    const uint w_off,
    const uint N,
    const uint C_in,
    const uint D_in, const uint H_in, const uint W_in,
    const uint C_out,
    const uint K_d, const uint K_h, const uint K_w,
    const uint D_out, const uint H_out, const uint W_out,
    const uint sd, const uint sh, const uint sw,
    const uint pd, const uint ph, const uint pw,
    const uint dd, const uint dh, const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_in * (ulong)D_in * (ulong)H_in * (ulong)W_in;
    if (gid >= total) return;
    ulong iw = gid % (ulong)W_in;
    ulong tmp = gid / (ulong)W_in;
    ulong ih = tmp % (ulong)H_in;
    tmp /= (ulong)H_in;
    ulong id = tmp % (ulong)D_in;
    tmp /= (ulong)D_in;
    ulong ic = tmp % (ulong)C_in;
    ulong n = tmp / (ulong)C_in;

    uint c_in_g = C_in / groups;
    uint c_out_g = C_out / groups;
    uint g = (uint)ic / c_in_g;
    uint icl = (uint)ic % c_in_g;
    uint oc_start = g * c_out_g;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong dhw_out = (ulong)D_out * hw_out;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong k_dhw = (ulong)K_d * k_hw;
    ulong go_n_base = (ulong)go_off + n * (ulong)C_out * dhw_out;

    float acc = 0.0f;
    for (uint ocl = 0u; ocl < c_out_g; ++ocl) {
        uint oc = oc_start + ocl;
        ulong go_c = go_n_base + (ulong)oc * dhw_out;
        ulong w_c = (ulong)w_off + ((ulong)oc * (ulong)c_in_g + (ulong)icl) * k_dhw;
        for (uint kd = 0u; kd < K_d; ++kd) {
            long nd = (long)id + (long)pd - (long)kd * (long)dd;
            if (nd < 0L || (nd % (long)sd) != 0L) continue;
            long od = nd / (long)sd;
            if (od >= (long)D_out) continue;
            ulong go_d = go_c + (ulong)od * hw_out;
            ulong w_d = w_c + (ulong)kd * k_hw;
            for (uint kh = 0u; kh < K_h; ++kh) {
                long nh = (long)ih + (long)ph - (long)kh * (long)dh;
                if (nh < 0L || (nh % (long)sh) != 0L) continue;
                long oh = nh / (long)sh;
                if (oh >= (long)H_out) continue;
                ulong go_h = go_d + (ulong)oh * (ulong)W_out;
                ulong w_h = w_d + (ulong)kh * (ulong)K_w;
                for (uint kw = 0u; kw < K_w; ++kw) {
                    long nw = (long)iw + (long)pw - (long)kw * (long)dw;
                    if (nw >= 0L && (nw % (long)sw) == 0L) {
                        long ow = nw / (long)sw;
                        if (ow < (long)W_out) {
                            float gv = load_elem(grad_out, go_h + (ulong)ow, dtype_code);
                            float wv = load_elem(w, w_h + (ulong)kw, dtype_code);
                            acc += gv * wv;
                        }
                    }
                }
            }
        }
    }
    store_elem(grad_x, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV3D_BWD_W_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv3d_bwd_w_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* grad_w,
    const uint go_off,
    const uint x_off,
    const uint N,
    const uint C_in,
    const uint D_in, const uint H_in, const uint W_in,
    const uint C_out,
    const uint K_d, const uint K_h, const uint K_w,
    const uint D_out, const uint H_out, const uint W_out,
    const uint sd, const uint sh, const uint sw,
    const uint pd, const uint ph, const uint pw,
    const uint dd, const uint dh, const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    uint c_in_g = C_in / groups;
    ulong total = (ulong)C_out * (ulong)c_in_g * (ulong)K_d * (ulong)K_h * (ulong)K_w;
    if (gid >= total) return;
    ulong kw = gid % (ulong)K_w;
    ulong tmp = gid / (ulong)K_w;
    ulong kh = tmp % (ulong)K_h;
    tmp /= (ulong)K_h;
    ulong kd = tmp % (ulong)K_d;
    tmp /= (ulong)K_d;
    ulong icl = tmp % (ulong)c_in_g;
    ulong oc = tmp / (ulong)c_in_g;

    uint c_out_g = C_out / groups;
    uint g = (uint)oc / c_out_g;
    uint ic = g * c_in_g + (uint)icl;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong dhw_out = (ulong)D_out * hw_out;
    ulong hw_in = (ulong)H_in * (ulong)W_in;
    ulong dhw_in = (ulong)D_in * hw_in;

    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong go_c = (ulong)go_off + ((ulong)n * (ulong)C_out + oc) * dhw_out;
        ulong x_c = (ulong)x_off + ((ulong)n * (ulong)C_in + (ulong)ic) * dhw_in;
        for (uint od = 0u; od < D_out; ++od) {
            long id = (long)od * (long)sd + (long)kd * (long)dd - (long)pd;
            if (id < 0L || id >= (long)D_in) continue;
            ulong go_d = go_c + (ulong)od * hw_out;
            ulong x_d = x_c + (ulong)id * hw_in;
            for (uint oh = 0u; oh < H_out; ++oh) {
                long ih = (long)oh * (long)sh + (long)kh * (long)dh - (long)ph;
                if (ih < 0L || ih >= (long)H_in) continue;
                ulong go_h = go_d + (ulong)oh * (ulong)W_out;
                ulong x_h = x_d + (ulong)ih * (ulong)W_in;
                for (uint ow = 0u; ow < W_out; ++ow) {
                    long iw = (long)ow * (long)sw + (long)kw * (long)dw - (long)pw;
                    if (iw >= 0L && iw < (long)W_in) {
                        float gv = load_elem(grad_out, go_h + (ulong)ow, dtype_code);
                        float xv = load_elem(x, x_h + (ulong)iw, dtype_code);
                        acc += gv * xv;
                    }
                }
            }
        }
    }
    store_elem(grad_w, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV_T1D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_t1d_fwd_float(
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
    uint ocl = (uint)oc % c_out_g;
    uint ic_start = g * c_in_g;

    float acc = (has_bias != 0u) ? load_elem(bias, (ulong)b_off + oc, dtype_code) : 0.0f;
    ulong x_n = (ulong)x_off + n * (ulong)C_in * (ulong)L_in;

    for (uint icl = 0u; icl < c_in_g; ++icl) {
        uint ic = ic_start + icl;
        ulong x_c = x_n + (ulong)ic * (ulong)L_in;
        ulong w_c = (ulong)w_off + ((ulong)ic * (ulong)c_out_g + (ulong)ocl) * (ulong)K;
        for (uint k = 0u; k < K; ++k) {
            long num = (long)ol + (long)padding - (long)k * (long)dilation;
            if (num >= 0L && (num % (long)stride) == 0L) {
                long il = num / (long)stride;
                if (il < (long)L_in) {
                    float xv = load_elem(x, x_c + (ulong)il, dtype_code);
                    float wv = load_elem(w, w_c + (ulong)k, dtype_code);
                    acc += xv * wv;
                }
            }
        }
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV_T1D_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_t1d_bwd_x_float(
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
    uint oc_start = g * c_out_g;

    ulong go_n = (ulong)go_off + n * (ulong)C_out * (ulong)L_out;
    ulong w_ic = (ulong)w_off + ic * (ulong)c_out_g * (ulong)K;
    float acc = 0.0f;

    for (uint ocl = 0u; ocl < c_out_g; ++ocl) {
        ulong go_c = go_n + (ulong)(oc_start + ocl) * (ulong)L_out;
        ulong w_c = w_ic + (ulong)ocl * (ulong)K;
        for (uint k = 0u; k < K; ++k) {
            long ol = (long)il * (long)stride + (long)k * (long)dilation - (long)padding;
            if (ol >= 0L && ol < (long)L_out) {
                float gv = load_elem(grad_out, go_c + (ulong)ol, dtype_code);
                float wv = load_elem(w, w_c + (ulong)k, dtype_code);
                acc += gv * wv;
            }
        }
    }
    store_elem(grad_x, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV_T1D_BWD_W_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_t1d_bwd_w_float(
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
    uint c_out_g = C_out / groups;
    ulong total = (ulong)C_in * (ulong)c_out_g * (ulong)K;
    if (gid >= total) return;
    ulong k = gid % (ulong)K;
    ulong tmp = gid / (ulong)K;
    ulong ocl = tmp % (ulong)c_out_g;
    ulong ic = tmp / (ulong)c_out_g;

    uint c_in_g = C_in / groups;
    uint g = (uint)ic / c_in_g;
    uint oc = g * c_out_g + (uint)ocl;

    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong go_c = (ulong)go_off + ((ulong)n * (ulong)C_out + (ulong)oc) * (ulong)L_out;
        ulong x_c = (ulong)x_off + ((ulong)n * (ulong)C_in + ic) * (ulong)L_in;
        for (uint il = 0u; il < L_in; ++il) {
            long ol = (long)il * (long)stride + (long)k * (long)dilation - (long)padding;
            if (ol >= 0L && ol < (long)L_out) {
                float gv = load_elem(grad_out, go_c + (ulong)ol, dtype_code);
                float xv = load_elem(x, x_c + (ulong)il, dtype_code);
                acc += gv * xv;
            }
        }
    }
    store_elem(grad_w, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV_T2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_t2d_fwd_float(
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
    const uint H_in, const uint W_in,
    const uint C_out,
    const uint K_h, const uint K_w,
    const uint H_out, const uint W_out,
    const uint sh, const uint sw,
    const uint ph, const uint pw,
    const uint dh, const uint dw,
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
    uint ocl = (uint)oc % c_out_g;
    uint ic_start = g * c_in_g;

    float acc = (has_bias != 0u) ? load_elem(bias, (ulong)b_off + oc, dtype_code) : 0.0f;
    ulong hw_in = (ulong)H_in * (ulong)W_in;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong x_n = (ulong)x_off + n * (ulong)C_in * hw_in;

    for (uint icl = 0u; icl < c_in_g; ++icl) {
        uint ic = ic_start + icl;
        ulong x_c = x_n + (ulong)ic * hw_in;
        ulong w_c = (ulong)w_off + ((ulong)ic * (ulong)c_out_g + (ulong)ocl) * k_hw;
        for (uint kh = 0u; kh < K_h; ++kh) {
            long nh = (long)oh + (long)ph - (long)kh * (long)dh;
            if (nh < 0L || (nh % (long)sh) != 0L) continue;
            long ih = nh / (long)sh;
            if (ih >= (long)H_in) continue;
            ulong x_row = x_c + (ulong)ih * (ulong)W_in;
            ulong w_row = w_c + (ulong)kh * (ulong)K_w;
            for (uint kw = 0u; kw < K_w; ++kw) {
                long nw = (long)ow + (long)pw - (long)kw * (long)dw;
                if (nw >= 0L && (nw % (long)sw) == 0L) {
                    long iw = nw / (long)sw;
                    if (iw < (long)W_in) {
                        float xv = load_elem(x, x_row + (ulong)iw, dtype_code);
                        float wv = load_elem(w, w_row + (ulong)kw, dtype_code);
                        acc += xv * wv;
                    }
                }
            }
        }
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV_T2D_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_t2d_bwd_x_float(
    const __global uchar* grad_out,
    const __global uchar* w,
    __global uchar* grad_x,
    const uint go_off,
    const uint w_off,
    const uint N,
    const uint C_in,
    const uint H_in, const uint W_in,
    const uint C_out,
    const uint K_h, const uint K_w,
    const uint H_out, const uint W_out,
    const uint sh, const uint sw,
    const uint ph, const uint pw,
    const uint dh, const uint dw,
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
    uint oc_start = g * c_out_g;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong go_n = (ulong)go_off + n * (ulong)C_out * hw_out;
    ulong w_ic = (ulong)w_off + ic * (ulong)c_out_g * k_hw;

    float acc = 0.0f;
    for (uint ocl = 0u; ocl < c_out_g; ++ocl) {
        ulong go_c = go_n + (ulong)(oc_start + ocl) * hw_out;
        ulong w_c = w_ic + (ulong)ocl * k_hw;
        for (uint kh = 0u; kh < K_h; ++kh) {
            long oh = (long)ih * (long)sh + (long)kh * (long)dh - (long)ph;
            if (oh < 0L || oh >= (long)H_out) continue;
            ulong go_row = go_c + (ulong)oh * (ulong)W_out;
            ulong w_row = w_c + (ulong)kh * (ulong)K_w;
            for (uint kw = 0u; kw < K_w; ++kw) {
                long ow = (long)iw * (long)sw + (long)kw * (long)dw - (long)pw;
                if (ow >= 0L && ow < (long)W_out) {
                    float gv = load_elem(grad_out, go_row + (ulong)ow, dtype_code);
                    float wv = load_elem(w, w_row + (ulong)kw, dtype_code);
                    acc += gv * wv;
                }
            }
        }
    }
    store_elem(grad_x, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV_T2D_BWD_W_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_t2d_bwd_w_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* grad_w,
    const uint go_off,
    const uint x_off,
    const uint N,
    const uint C_in,
    const uint H_in, const uint W_in,
    const uint C_out,
    const uint K_h, const uint K_w,
    const uint H_out, const uint W_out,
    const uint sh, const uint sw,
    const uint ph, const uint pw,
    const uint dh, const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    uint c_out_g = C_out / groups;
    ulong total = (ulong)C_in * (ulong)c_out_g * (ulong)K_h * (ulong)K_w;
    if (gid >= total) return;
    ulong kw = gid % (ulong)K_w;
    ulong tmp = gid / (ulong)K_w;
    ulong kh = tmp % (ulong)K_h;
    tmp /= (ulong)K_h;
    ulong ocl = tmp % (ulong)c_out_g;
    ulong ic = tmp / (ulong)c_out_g;

    uint c_in_g = C_in / groups;
    uint g = (uint)ic / c_in_g;
    uint oc = g * c_out_g + (uint)ocl;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong hw_in = (ulong)H_in * (ulong)W_in;

    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong go_c = (ulong)go_off + ((ulong)n * (ulong)C_out + (ulong)oc) * hw_out;
        ulong x_c = (ulong)x_off + ((ulong)n * (ulong)C_in + ic) * hw_in;
        for (uint ih = 0u; ih < H_in; ++ih) {
            long oh = (long)ih * (long)sh + (long)kh * (long)dh - (long)ph;
            if (oh < 0L || oh >= (long)H_out) continue;
            ulong go_row = go_c + (ulong)oh * (ulong)W_out;
            ulong x_row = x_c + (ulong)ih * (ulong)W_in;
            for (uint iw = 0u; iw < W_in; ++iw) {
                long ow = (long)iw * (long)sw + (long)kw * (long)dw - (long)pw;
                if (ow >= 0L && ow < (long)W_out) {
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

pub(super) const CONV_T3D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_t3d_fwd_float(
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
    const uint D_in, const uint H_in, const uint W_in,
    const uint C_out,
    const uint K_d, const uint K_h, const uint K_w,
    const uint D_out, const uint H_out, const uint W_out,
    const uint sd, const uint sh, const uint sw,
    const uint pd, const uint ph, const uint pw,
    const uint dd, const uint dh, const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_out * (ulong)D_out * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    tmp /= (ulong)D_out;
    ulong oc = tmp % (ulong)C_out;
    ulong n = tmp / (ulong)C_out;

    uint c_out_g = C_out / groups;
    uint c_in_g = C_in / groups;
    uint g = (uint)oc / c_out_g;
    uint ocl = (uint)oc % c_out_g;
    uint ic_start = g * c_in_g;

    float acc = (has_bias != 0u) ? load_elem(bias, (ulong)b_off + oc, dtype_code) : 0.0f;
    ulong hw_in = (ulong)H_in * (ulong)W_in;
    ulong dhw_in = (ulong)D_in * hw_in;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong k_dhw = (ulong)K_d * k_hw;
    ulong x_n = (ulong)x_off + n * (ulong)C_in * dhw_in;

    for (uint icl = 0u; icl < c_in_g; ++icl) {
        uint ic = ic_start + icl;
        ulong x_c = x_n + (ulong)ic * dhw_in;
        ulong w_c = (ulong)w_off + ((ulong)ic * (ulong)c_out_g + (ulong)ocl) * k_dhw;
        for (uint kd = 0u; kd < K_d; ++kd) {
            long nd = (long)od + (long)pd - (long)kd * (long)dd;
            if (nd < 0L || (nd % (long)sd) != 0L) continue;
            long id = nd / (long)sd;
            if (id >= (long)D_in) continue;
            ulong x_d = x_c + (ulong)id * hw_in;
            ulong w_d = w_c + (ulong)kd * k_hw;
            for (uint kh = 0u; kh < K_h; ++kh) {
                long nh = (long)oh + (long)ph - (long)kh * (long)dh;
                if (nh < 0L || (nh % (long)sh) != 0L) continue;
                long ih = nh / (long)sh;
                if (ih >= (long)H_in) continue;
                ulong x_h = x_d + (ulong)ih * (ulong)W_in;
                ulong w_h = w_d + (ulong)kh * (ulong)K_w;
                for (uint kw = 0u; kw < K_w; ++kw) {
                    long nw = (long)ow + (long)pw - (long)kw * (long)dw;
                    if (nw >= 0L && (nw % (long)sw) == 0L) {
                        long iw = nw / (long)sw;
                        if (iw < (long)W_in) {
                            float xv = load_elem(x, x_h + (ulong)iw, dtype_code);
                            float wv = load_elem(w, w_h + (ulong)kw, dtype_code);
                            acc += xv * wv;
                        }
                    }
                }
            }
        }
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

pub(super) const CONV_T3D_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_t3d_bwd_x_float(
    const __global uchar* grad_out,
    const __global uchar* w,
    __global uchar* grad_x,
    const uint go_off,
    const uint w_off,
    const uint N,
    const uint C_in,
    const uint D_in, const uint H_in, const uint W_in,
    const uint C_out,
    const uint K_d, const uint K_h, const uint K_w,
    const uint D_out, const uint H_out, const uint W_out,
    const uint sd, const uint sh, const uint sw,
    const uint pd, const uint ph, const uint pw,
    const uint dd, const uint dh, const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_in * (ulong)D_in * (ulong)H_in * (ulong)W_in;
    if (gid >= total) return;
    ulong iw = gid % (ulong)W_in;
    ulong tmp = gid / (ulong)W_in;
    ulong ih = tmp % (ulong)H_in;
    tmp /= (ulong)H_in;
    ulong id = tmp % (ulong)D_in;
    tmp /= (ulong)D_in;
    ulong ic = tmp % (ulong)C_in;
    ulong n = tmp / (ulong)C_in;

    uint c_in_g = C_in / groups;
    uint c_out_g = C_out / groups;
    uint g = (uint)ic / c_in_g;
    uint oc_start = g * c_out_g;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong dhw_out = (ulong)D_out * hw_out;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong k_dhw = (ulong)K_d * k_hw;
    ulong go_n = (ulong)go_off + n * (ulong)C_out * dhw_out;
    ulong w_ic = (ulong)w_off + ic * (ulong)c_out_g * k_dhw;

    float acc = 0.0f;
    for (uint ocl = 0u; ocl < c_out_g; ++ocl) {
        ulong go_c = go_n + (ulong)(oc_start + ocl) * dhw_out;
        ulong w_c = w_ic + (ulong)ocl * k_dhw;
        for (uint kd = 0u; kd < K_d; ++kd) {
            long od = (long)id * (long)sd + (long)kd * (long)dd - (long)pd;
            if (od < 0L || od >= (long)D_out) continue;
            ulong go_d = go_c + (ulong)od * hw_out;
            ulong w_d = w_c + (ulong)kd * k_hw;
            for (uint kh = 0u; kh < K_h; ++kh) {
                long oh = (long)ih * (long)sh + (long)kh * (long)dh - (long)ph;
                if (oh < 0L || oh >= (long)H_out) continue;
                ulong go_h = go_d + (ulong)oh * (ulong)W_out;
                ulong w_h = w_d + (ulong)kh * (ulong)K_w;
                for (uint kw = 0u; kw < K_w; ++kw) {
                    long ow = (long)iw * (long)sw + (long)kw * (long)dw - (long)pw;
                    if (ow >= 0L && ow < (long)W_out) {
                        float gv = load_elem(grad_out, go_h + (ulong)ow, dtype_code);
                        float wv = load_elem(w, w_h + (ulong)kw, dtype_code);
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

pub(super) const CONV_T3D_BWD_W_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_t3d_bwd_w_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* grad_w,
    const uint go_off,
    const uint x_off,
    const uint N,
    const uint C_in,
    const uint D_in, const uint H_in, const uint W_in,
    const uint C_out,
    const uint K_d, const uint K_h, const uint K_w,
    const uint D_out, const uint H_out, const uint W_out,
    const uint sd, const uint sh, const uint sw,
    const uint pd, const uint ph, const uint pw,
    const uint dd, const uint dh, const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    uint c_out_g = C_out / groups;
    ulong total = (ulong)C_in * (ulong)c_out_g * (ulong)K_d * (ulong)K_h * (ulong)K_w;
    if (gid >= total) return;
    ulong kw = gid % (ulong)K_w;
    ulong tmp = gid / (ulong)K_w;
    ulong kh = tmp % (ulong)K_h;
    tmp /= (ulong)K_h;
    ulong kd = tmp % (ulong)K_d;
    tmp /= (ulong)K_d;
    ulong ocl = tmp % (ulong)c_out_g;
    ulong ic = tmp / (ulong)c_out_g;

    uint c_in_g = C_in / groups;
    uint g = (uint)ic / c_in_g;
    uint oc = g * c_out_g + (uint)ocl;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong dhw_out = (ulong)D_out * hw_out;
    ulong hw_in = (ulong)H_in * (ulong)W_in;
    ulong dhw_in = (ulong)D_in * hw_in;

    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong go_c = (ulong)go_off + ((ulong)n * (ulong)C_out + (ulong)oc) * dhw_out;
        ulong x_c = (ulong)x_off + ((ulong)n * (ulong)C_in + ic) * dhw_in;
        for (uint id = 0u; id < D_in; ++id) {
            long od = (long)id * (long)sd + (long)kd * (long)dd - (long)pd;
            if (od < 0L || od >= (long)D_out) continue;
            ulong go_d = go_c + (ulong)od * hw_out;
            ulong x_d = x_c + (ulong)id * hw_in;
            for (uint ih = 0u; ih < H_in; ++ih) {
                long oh = (long)ih * (long)sh + (long)kh * (long)dh - (long)ph;
                if (oh < 0L || oh >= (long)H_out) continue;
                ulong go_h = go_d + (ulong)oh * (ulong)W_out;
                ulong x_h = x_d + (ulong)ih * (ulong)W_in;
                for (uint iw = 0u; iw < W_in; ++iw) {
                    long ow = (long)iw * (long)sw + (long)kw * (long)dw - (long)pw;
                    if (ow >= 0L && ow < (long)W_out) {
                        float gv = load_elem(grad_out, go_h + (ulong)ow, dtype_code);
                        float xv = load_elem(x, x_h + (ulong)iw, dtype_code);
                        acc += gv * xv;
                    }
                }
            }
        }
    }
    store_elem(grad_w, gid, dtype_code, acc);
}
"#
);
