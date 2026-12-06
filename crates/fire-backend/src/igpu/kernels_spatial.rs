//! OpenCL 1.2/3.0 iGPU zero-fallback kernels for Wave 8 extended spatial vision ops
//! (`conv3d`, `conv_transpose1d/2d/3d`, `adaptive_avg_pool2d`, `adaptive_max_pool2d`,
//! `interpolate` across all 5 modes, `unfold_im2col`, `fold_col2im`, `embedding_bag`)
//! and native `F32`/`F16`/`BF16` CSR `SpMM` (`run_csr_spmm`).

use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::spatial_ext::{
    checked_bytes, validate_adaptive_max_pool2d_backward, validate_adaptive_pool2d,
    validate_adaptive_pool2d_backward, validate_conv3d, validate_conv3d_backward,
    validate_conv_transpose1d, validate_conv_transpose1d_backward, validate_conv_transpose2d,
    validate_conv_transpose2d_backward, validate_conv_transpose3d,
    validate_conv_transpose3d_backward, validate_csr_spmm, validate_embedding_bag_args,
    validate_fold_col2im, validate_interpolate, validate_interpolate_backward,
    validate_unfold_im2col, Conv3dParams, ConvTranspose1dParams, ConvTranspose2dParams,
    ConvTranspose3dParams, EmbeddingBagMode, InterpolateMode,
};
use crate::igpu::kernels::dtype_conv_header_str;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, require_igpu_buf, require_raw_mem, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::TensorView;

// ============================================================================
// OpenCL C 1.2 / 3.0 Kernel Sources (64-bit ulong indexing, zero cl_khr_fp16)
// ============================================================================

/// Shared bias-fill kernel for zero-input-channel Conv3d and ConvTranspose1d/2d/3d forward.
const CONV_FILL_BIAS_SPATIAL_SRC: &str = concat!(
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

/// Fills an `I32` device buffer with a constant scalar value (e.g. `-1` for empty EmbeddingBag max_indices).
const FILL_I32_SPATIAL_SRC: &str = r#"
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

/// Shared bias-gradient reduction for Conv3d and ConvTranspose1d/2d/3d.
const CONV_BWD_BIAS_SPATIAL_SRC: &str = concat!(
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

// ---------------------------- Conv3d ----------------------------

const CONV3D_FWD_SRC: &str = concat!(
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

const CONV3D_BWD_X_SRC: &str = concat!(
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

const CONV3D_BWD_W_SRC: &str = concat!(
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

// ---------------------------- ConvTranspose1d ----------------------------

const CONV_T1D_FWD_SRC: &str = concat!(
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

const CONV_T1D_BWD_X_SRC: &str = concat!(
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

const CONV_T1D_BWD_W_SRC: &str = concat!(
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

// ---------------------------- ConvTranspose2d ----------------------------

const CONV_T2D_FWD_SRC: &str = concat!(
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

const CONV_T2D_BWD_X_SRC: &str = concat!(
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

const CONV_T2D_BWD_W_SRC: &str = concat!(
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

// ---------------------------- ConvTranspose3d ----------------------------

const CONV_T3D_FWD_SRC: &str = concat!(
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

const CONV_T3D_BWD_X_SRC: &str = concat!(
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

const CONV_T3D_BWD_W_SRC: &str = concat!(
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

// ---------------------------- Adaptive Pooling 2D ----------------------------

const ADAPTIVE_AVG_POOL2D_FWD_SRC: &str = concat!(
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

const ADAPTIVE_AVG_POOL2D_BWD_SRC: &str = concat!(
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

const ADAPTIVE_MAX_POOL2D_FWD_SRC: &str = concat!(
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

const ADAPTIVE_MAX_POOL2D_BWD_F32_SRC: &str = concat!(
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

// ---------------------------- Interpolation (5 Modes) ----------------------------

const INTERP_NEAREST_ND_FWD_SRC: &str = concat!(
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

const INTERP_NEAREST_ND_BWD_F32_SRC: &str = concat!(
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

const INTERP_LINEAR1D_FWD_SRC: &str = concat!(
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

const INTERP_LINEAR1D_BWD_F32_SRC: &str = concat!(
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

const INTERP_BILINEAR2D_FWD_SRC: &str = concat!(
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

const INTERP_BILINEAR2D_BWD_F32_SRC: &str = concat!(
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

const INTERP_BICUBIC2D_FWD_SRC: &str = concat!(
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

const INTERP_BICUBIC2D_BWD_F32_SRC: &str = concat!(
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

const INTERP_TRILINEAR3D_FWD_SRC: &str = concat!(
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

const INTERP_TRILINEAR3D_BWD_F32_SRC: &str = concat!(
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

// ---------------------------- Unfold (im2col) & Fold (col2im) ----------------------------

const UNFOLD_IM2COL_SRC: &str = concat!(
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

const FOLD_COL2IM_SRC: &str = concat!(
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

// ---------------------------- EmbeddingBag ----------------------------

const EMBEDDING_BAG_VALIDATE_SRC: &str = concat!(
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

const EMBEDDING_BAG_FWD_SRC: &str = concat!(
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

const EMBEDDING_BAG_BWD_WEIGHT_F32_SRC: &str = concat!(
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

const EMBEDDING_BAG_BWD_PSW_SRC: &str = concat!(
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

// ---------------------------- CSR SpMM ----------------------------

const CSR_SPMM_VALIDATE_SRC: &str = concat!(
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

const CSR_SPMM_SRC: &str = concat!(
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

// ============================================================================
// IgpuContext Methods
// ============================================================================

impl IgpuContext {
    #[allow(clippy::too_many_arguments)]
    fn fill_conv_bias_only(
        &self,
        bias: Option<TensorView<'_>>,
        n: usize,
        c_out: usize,
        spatial: usize,
        dtype: DType,
        dtype_code: i32,
        ctx_label: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let total = n
            .checked_mul(c_out)
            .and_then(|v| v.checked_mul(spatial))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("{ctx_label}: output numel overflow"))
            })?;
        let out_bytes = checked_bytes(total, dtype.byte_size(), ctx_label)?;
        let Some(bv) = bias else {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        };
        let (b_mem, b_off, _bt) = self.ensure_contiguous_igpu(bv)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(n, "conv_fill_bias N")?;
        let co_u32 = to_u32(c_out, "conv_fill_bias C_out")?;
        let sp_u32 = to_u32(spatial, "conv_fill_bias spatial")?;
        let (cu, hit) = self.launch_cached_kernel(
            "conv_fill_bias_spatial_float",
            CONV_FILL_BIAS_SPATIAL_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, b_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, b_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, co_u32)?;
                ctx.set_arg_u32(k, 5, sp_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    fn fill_i32_buf_spatial(&self, numel: usize, val: i32) -> FireResult<(IgpuBuffer, u64, bool)> {
        let out_bytes = checked_bytes(numel, 4, "fill_i32_spatial")?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if val == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "fill_i32_spatial numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "fill_i32_spatial",
            FILL_I32_SPATIAL_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, out_mem)?;
                ctx.set_arg_u32(k, 1, n_u32)?;
                ctx.set_arg_i32(k, 2, val)
            },
        )?;
        Ok((out, cu, hit))
    }

    fn check_embedding_bag_err_flag(
        &self,
        err_buf: &IgpuBuffer,
        v: usize,
        op: &str,
    ) -> FireResult<()> {
        let flags = self.pool.read_u32_scalar(err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offsets must start at 0, be non-decreasing, and <= indices.len()"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: index out of bounds for vocab size {v}"
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_embedding_bag_igpu_indices(
        &self,
        indices: TensorView<'_>,
        offsets: Option<TensorView<'_>>,
        v: usize,
        num_bags: usize,
        num_indices: usize,
        is_2d: bool,
        op: &str,
    ) -> FireResult<(u64, bool)> {
        let work_len = if is_2d {
            num_indices
        } else {
            num_bags.max(num_indices)
        };
        if work_len == 0 {
            return Ok((0, true));
        }
        let idx_is_i64 = index_is_i64(indices.dtype, op)?;
        let off_is_i64 = match offsets {
            Some(ov) => index_is_i64(ov.dtype, op)?,
            None => 0i32,
        };
        let (idx_opt, off_opt) = (
            (num_indices > 0)
                .then(|| self.ensure_contiguous_igpu(indices))
                .transpose()?,
            offsets
                .filter(|ov| !is_2d && ov.shape.numel() > 0)
                .map(|ov| self.ensure_contiguous_igpu(ov))
                .transpose()?,
        );
        let (idx_mem, idx_off, off_mem, off_off) = match (&idx_opt, &off_opt) {
            (Some((im, io, _)), Some((om, oo, _))) => (*im, *io, *om, *oo),
            (Some((im, io, _)), None) => (*im, *io, *im, 0u32),
            (None, Some((om, oo, _))) => (*om, 0u32, *om, *oo),
            (None, None) => return Ok((0, true)),
        };

        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;
        let v_u32 = to_u32(v, "embedding_bag V")?;
        let nb_u32 = to_u32(num_bags, "embedding_bag num_bags")?;
        let ni_u32 = to_u32(num_indices, "embedding_bag num_indices")?;

        let (cu, hit) = self.launch_cached_kernel(
            "embedding_bag_validate_idx_off",
            EMBEDDING_BAG_VALIDATE_SRC,
            &[work_len],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, off_mem)?;
                ctx.set_arg_mem(k, 2, err_mem)?;
                ctx.set_arg_u32(k, 3, idx_off)?;
                ctx.set_arg_u32(k, 4, off_off)?;
                ctx.set_arg_u32(k, 5, v_u32)?;
                ctx.set_arg_u32(k, 6, nb_u32)?;
                ctx.set_arg_u32(k, 7, ni_u32)?;
                ctx.set_arg_u32(k, 8, u32::from(is_2d))?;
                ctx.set_arg_i32(k, 9, idx_is_i64)?;
                ctx.set_arg_i32(k, 10, off_is_i64)
            },
        )?;
        self.check_embedding_bag_err_flag(&err_buf, v, op)?;
        Ok((cu, hit))
    }

    fn validate_csr_spmm_igpu_indices(
        &self,
        crow: TensorView<'_>,
        col: TensorView<'_>,
        m: usize,
        k: usize,
        nnz: usize,
    ) -> FireResult<(u64, bool)> {
        if m == 0 {
            return Ok((0, true));
        }
        let crow_is_i64 = index_is_i64(crow.dtype, "csr_spmm crow")?;
        let col_is_i64 = index_is_i64(col.dtype, "csr_spmm col")?;
        let (crow_mem, crow_off, _ct) = self.ensure_contiguous_igpu(crow)?;
        let (col_mem, col_off, _colt) = if nnz > 0 {
            self.ensure_contiguous_igpu(col)?
        } else {
            (crow_mem, 0u32, None)
        };
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;
        let m_u32 = to_u32(m, "csr_spmm M")?;
        let k_u32 = to_u32(k, "csr_spmm K")?;
        let nnz_u32 = to_u32(nnz, "csr_spmm nnz")?;
        let (cu, hit) = self.launch_cached_kernel(
            "csr_spmm_validate_indices",
            CSR_SPMM_VALIDATE_SRC,
            &[m],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, crow_mem)?;
                ctx.set_arg_mem(kh, 1, col_mem)?;
                ctx.set_arg_mem(kh, 2, err_mem)?;
                ctx.set_arg_u32(kh, 3, crow_off)?;
                ctx.set_arg_u32(kh, 4, col_off)?;
                ctx.set_arg_u32(kh, 5, m_u32)?;
                ctx.set_arg_u32(kh, 6, k_u32)?;
                ctx.set_arg_u32(kh, 7, nnz_u32)?;
                ctx.set_arg_i32(kh, 8, crow_is_i64)?;
                ctx.set_arg_i32(kh, 9, col_is_i64)
            },
        )?;
        let flags = self.pool.read_u32_scalar(&err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "csr_spmm: invalid CSR crow_indices range (must satisfy 0 <= start <= end <= nnz={nnz})"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "csr_spmm: column index out of bounds for K={k}"
            )));
        }
        Ok((cu, hit))
    }

    /// Runs 3D convolution forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_conv3d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: Conv3dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_conv3d(&x, &w, bias.as_ref(), params)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv3d total")?;
        if x.shape.numel() == 0 || w.shape.numel() == 0 {
            let n = out_shape.dims()[0];
            let c_out = out_shape.dims()[1];
            let spatial = total / (n * c_out);
            let (out, cu, hit) =
                self.fill_conv_bias_only(bias, n, c_out, spatial, x.dtype, dtype_code, "conv3d")?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;
        let (b_mem, b_off, has_bias, _bt) = match bias {
            Some(bv) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, bt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let out = self
            .pool
            .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "conv3d")?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv3d N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv3d C_in")?;
        let di_u32 = to_u32(x.shape.dims()[2], "conv3d D_in")?;
        let hi_u32 = to_u32(x.shape.dims()[3], "conv3d H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[4], "conv3d W_in")?;
        let co_u32 = to_u32(w.shape.dims()[0], "conv3d C_out")?;
        let kd_u32 = to_u32(w.shape.dims()[2], "conv3d K_d")?;
        let kh_u32 = to_u32(w.shape.dims()[3], "conv3d K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[4], "conv3d K_w")?;
        let do_u32 = to_u32(out_shape.dims()[2], "conv3d D_out")?;
        let ho_u32 = to_u32(out_shape.dims()[3], "conv3d H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[4], "conv3d W_out")?;
        let sd_u32 = to_u32(params.stride[0], "conv3d sd")?;
        let sh_u32 = to_u32(params.stride[1], "conv3d sh")?;
        let sw_u32 = to_u32(params.stride[2], "conv3d sw")?;
        let pd_u32 = to_u32(params.padding[0], "conv3d pd")?;
        let ph_u32 = to_u32(params.padding[1], "conv3d ph")?;
        let pw_u32 = to_u32(params.padding[2], "conv3d pw")?;
        let dd_u32 = to_u32(params.dilation[0], "conv3d dd")?;
        let dh_u32 = to_u32(params.dilation[1], "conv3d dh")?;
        let dw_u32 = to_u32(params.dilation[2], "conv3d dw")?;
        let grp_u32 = to_u32(params.groups, "conv3d groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "conv3d_fwd_float",
            CONV3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_bias)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, ci_u32)?;
                ctx.set_arg_u32(k, 10, di_u32)?;
                ctx.set_arg_u32(k, 11, hi_u32)?;
                ctx.set_arg_u32(k, 12, wi_u32)?;
                ctx.set_arg_u32(k, 13, co_u32)?;
                ctx.set_arg_u32(k, 14, kd_u32)?;
                ctx.set_arg_u32(k, 15, kh_u32)?;
                ctx.set_arg_u32(k, 16, kw_u32)?;
                ctx.set_arg_u32(k, 17, do_u32)?;
                ctx.set_arg_u32(k, 18, ho_u32)?;
                ctx.set_arg_u32(k, 19, wo_u32)?;
                ctx.set_arg_u32(k, 20, sd_u32)?;
                ctx.set_arg_u32(k, 21, sh_u32)?;
                ctx.set_arg_u32(k, 22, sw_u32)?;
                ctx.set_arg_u32(k, 23, pd_u32)?;
                ctx.set_arg_u32(k, 24, ph_u32)?;
                ctx.set_arg_u32(k, 25, pw_u32)?;
                ctx.set_arg_u32(k, 26, dd_u32)?;
                ctx.set_arg_u32(k, 27, dh_u32)?;
                ctx.set_arg_u32(k, 28, dw_u32)?;
                ctx.set_arg_u32(k, 29, grp_u32)?;
                ctx.set_arg_i32(k, 30, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs 3D convolution backward natively on iGPU returning `(grad_x, grad_w, Option<grad_bias>, compile_us, hit)`.
    pub fn run_conv3d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: Conv3dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv3d_backward(&grad_out, &x, &w, params)?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let c_out = w.shape.dims()[0];
        if go_numel == 0 || x_numel == 0 || w_numel == 0 {
            let gx =
                self.pool
                    .alloc_zeroed(checked_bytes(x_numel, elem_size, "conv3d_backward gx")?)?;
            let gw =
                self.pool
                    .alloc_zeroed(checked_bytes(w_numel, elem_size, "conv3d_backward gw")?)?;
            if !has_bias {
                return Ok((gx, gw, None, 0, true));
            }
            if go_numel == 0 {
                let gb = self.pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv3d_backward gb",
                )?)?;
                return Ok((gx, gw, Some(gb), 0, true));
            }
            let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
            let n = out_shape.dims()[0];
            let n_u32 = to_u32(n, "conv3d_bwd N")?;
            let spatial = go_numel / (n * c_out);
            let (gb, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            return Ok((gx, gw, Some(gb), cu_b, hit_b));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv3d_bwd N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv3d_bwd C_in")?;
        let di_u32 = to_u32(x.shape.dims()[2], "conv3d_bwd D_in")?;
        let hi_u32 = to_u32(x.shape.dims()[3], "conv3d_bwd H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[4], "conv3d_bwd W_in")?;
        let co_u32 = to_u32(c_out, "conv3d_bwd C_out")?;
        let kd_u32 = to_u32(w.shape.dims()[2], "conv3d_bwd K_d")?;
        let kh_u32 = to_u32(w.shape.dims()[3], "conv3d_bwd K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[4], "conv3d_bwd K_w")?;
        let do_u32 = to_u32(out_shape.dims()[2], "conv3d_bwd D_out")?;
        let ho_u32 = to_u32(out_shape.dims()[3], "conv3d_bwd H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[4], "conv3d_bwd W_out")?;
        let sd_u32 = to_u32(params.stride[0], "conv3d_bwd sd")?;
        let sh_u32 = to_u32(params.stride[1], "conv3d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[2], "conv3d_bwd sw")?;
        let pd_u32 = to_u32(params.padding[0], "conv3d_bwd pd")?;
        let ph_u32 = to_u32(params.padding[1], "conv3d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[2], "conv3d_bwd pw")?;
        let dd_u32 = to_u32(params.dilation[0], "conv3d_bwd dd")?;
        let dh_u32 = to_u32(params.dilation[1], "conv3d_bwd dh")?;
        let dw_u32 = to_u32(params.dilation[2], "conv3d_bwd dw")?;
        let grp_u32 = to_u32(params.groups, "conv3d_bwd groups")?;

        let gx =
            self.pool
                .alloc_uninit(checked_bytes(x_numel, elem_size, "conv3d_backward gx")?)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv3d_bwd_x_float",
            CONV3D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, di_u32)?;
                ctx.set_arg_u32(k, 8, hi_u32)?;
                ctx.set_arg_u32(k, 9, wi_u32)?;
                ctx.set_arg_u32(k, 10, co_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, do_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sd_u32)?;
                ctx.set_arg_u32(k, 18, sh_u32)?;
                ctx.set_arg_u32(k, 19, sw_u32)?;
                ctx.set_arg_u32(k, 20, pd_u32)?;
                ctx.set_arg_u32(k, 21, ph_u32)?;
                ctx.set_arg_u32(k, 22, pw_u32)?;
                ctx.set_arg_u32(k, 23, dd_u32)?;
                ctx.set_arg_u32(k, 24, dh_u32)?;
                ctx.set_arg_u32(k, 25, dw_u32)?;
                ctx.set_arg_u32(k, 26, grp_u32)?;
                ctx.set_arg_i32(k, 27, dtype_code)
            },
        )?;

        let gw =
            self.pool
                .alloc_uninit(checked_bytes(w_numel, elem_size, "conv3d_backward gw")?)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv3d_bwd_w_float",
            CONV3D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, di_u32)?;
                ctx.set_arg_u32(k, 8, hi_u32)?;
                ctx.set_arg_u32(k, 9, wi_u32)?;
                ctx.set_arg_u32(k, 10, co_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, do_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sd_u32)?;
                ctx.set_arg_u32(k, 18, sh_u32)?;
                ctx.set_arg_u32(k, 19, sw_u32)?;
                ctx.set_arg_u32(k, 20, pd_u32)?;
                ctx.set_arg_u32(k, 21, ph_u32)?;
                ctx.set_arg_u32(k, 22, pw_u32)?;
                ctx.set_arg_u32(k, 23, dd_u32)?;
                ctx.set_arg_u32(k, 24, dh_u32)?;
                ctx.set_arg_u32(k, 25, dw_u32)?;
                ctx.set_arg_u32(k, 26, grp_u32)?;
                ctx.set_arg_i32(k, 27, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let spatial = out_shape.dims()[2] * out_shape.dims()[3] * out_shape.dims()[4];
            let (gb_buf, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_conv_bwd_bias_spatial(
        &self,
        go_mem: crate::igpu::ffi::ClMem,
        go_off: u32,
        n_u32: u32,
        c_out: usize,
        spatial: usize,
        elem_size: usize,
        dtype_code: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if c_out == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let gb_buf = self
            .pool
            .alloc_uninit(checked_bytes(c_out, elem_size, "conv_bwd_bias")?)?;
        let gb_mem = require_raw_mem(&gb_buf)?;
        let co_u32 = to_u32(c_out, "conv_bwd_bias C_out")?;
        let sp_u32 = to_u32(spatial, "conv_bwd_bias spatial")?;
        let (cu, hit) = self.launch_cached_kernel(
            "conv_bwd_bias_spatial_float",
            CONV_BWD_BIAS_SPATIAL_SRC,
            &[c_out],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gb_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, co_u32)?;
                ctx.set_arg_u32(k, 5, sp_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((gb_buf, cu, hit))
    }

    /// Runs 1D transposed convolution forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_conv_transpose1d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: ConvTranspose1dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_conv_transpose1d(&x, &w, bias.as_ref(), params)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv_t1d total")?;
        if x.shape.numel() == 0 || w.shape.numel() == 0 {
            let n = out_shape.dims()[0];
            let c_out = out_shape.dims()[1];
            let spatial = total / (n * c_out);
            let (out, cu, hit) = self.fill_conv_bias_only(
                bias,
                n,
                c_out,
                spatial,
                x.dtype,
                dtype_code,
                "conv_transpose1d",
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;
        let (b_mem, b_off, has_bias, _bt) = match bias {
            Some(bv) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, bt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "conv_transpose1d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t1d N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t1d C_in")?;
        let li_u32 = to_u32(x.shape.dims()[2], "conv_t1d L_in")?;
        let co_u32 = to_u32(out_shape.dims()[1], "conv_t1d C_out")?;
        let k_u32 = to_u32(w.shape.dims()[2], "conv_t1d K")?;
        let lo_u32 = to_u32(out_shape.dims()[2], "conv_t1d L_out")?;
        let s_u32 = to_u32(params.stride, "conv_t1d stride")?;
        let p_u32 = to_u32(params.padding, "conv_t1d padding")?;
        let d_u32 = to_u32(params.dilation, "conv_t1d dilation")?;
        let g_u32 = to_u32(params.groups, "conv_t1d groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "conv_t1d_fwd_float",
            CONV_T1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_bias)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, ci_u32)?;
                ctx.set_arg_u32(k, 10, li_u32)?;
                ctx.set_arg_u32(k, 11, co_u32)?;
                ctx.set_arg_u32(k, 12, k_u32)?;
                ctx.set_arg_u32(k, 13, lo_u32)?;
                ctx.set_arg_u32(k, 14, s_u32)?;
                ctx.set_arg_u32(k, 15, p_u32)?;
                ctx.set_arg_u32(k, 16, d_u32)?;
                ctx.set_arg_u32(k, 17, g_u32)?;
                ctx.set_arg_i32(k, 18, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs 1D transposed convolution backward natively on iGPU.
    pub fn run_conv_transpose1d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: ConvTranspose1dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv_transpose1d_backward(&grad_out, &x, &w, params)?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let c_out = out_shape.dims()[1];
        if go_numel == 0 || x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(checked_bytes(
                x_numel,
                elem_size,
                "conv_transpose1d_backward gx",
            )?)?;
            let gw = self.pool.alloc_zeroed(checked_bytes(
                w_numel,
                elem_size,
                "conv_transpose1d_backward gw",
            )?)?;
            if !has_bias {
                return Ok((gx, gw, None, 0, true));
            }
            if go_numel == 0 {
                let gb = self.pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose1d_backward gb",
                )?)?;
                return Ok((gx, gw, Some(gb), 0, true));
            }
            let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
            let n = out_shape.dims()[0];
            let n_u32 = to_u32(n, "conv_t1d_bwd N")?;
            let spatial = go_numel / (n * c_out);
            let (gb, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            return Ok((gx, gw, Some(gb), cu_b, hit_b));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t1d_bwd N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t1d_bwd C_in")?;
        let li_u32 = to_u32(x.shape.dims()[2], "conv_t1d_bwd L_in")?;
        let co_u32 = to_u32(c_out, "conv_t1d_bwd C_out")?;
        let k_u32 = to_u32(w.shape.dims()[2], "conv_t1d_bwd K")?;
        let lo_u32 = to_u32(out_shape.dims()[2], "conv_t1d_bwd L_out")?;
        let s_u32 = to_u32(params.stride, "conv_t1d_bwd stride")?;
        let p_u32 = to_u32(params.padding, "conv_t1d_bwd padding")?;
        let d_u32 = to_u32(params.dilation, "conv_t1d_bwd dilation")?;
        let g_u32 = to_u32(params.groups, "conv_t1d_bwd groups")?;

        let gx = self.pool.alloc_uninit(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose1d_backward gx",
        )?)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv_t1d_bwd_x_float",
            CONV_T1D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, li_u32)?;
                ctx.set_arg_u32(k, 8, co_u32)?;
                ctx.set_arg_u32(k, 9, k_u32)?;
                ctx.set_arg_u32(k, 10, lo_u32)?;
                ctx.set_arg_u32(k, 11, s_u32)?;
                ctx.set_arg_u32(k, 12, p_u32)?;
                ctx.set_arg_u32(k, 13, d_u32)?;
                ctx.set_arg_u32(k, 14, g_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;

        let gw = self.pool.alloc_uninit(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose1d_backward gw",
        )?)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv_t1d_bwd_w_float",
            CONV_T1D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, li_u32)?;
                ctx.set_arg_u32(k, 8, co_u32)?;
                ctx.set_arg_u32(k, 9, k_u32)?;
                ctx.set_arg_u32(k, 10, lo_u32)?;
                ctx.set_arg_u32(k, 11, s_u32)?;
                ctx.set_arg_u32(k, 12, p_u32)?;
                ctx.set_arg_u32(k, 13, d_u32)?;
                ctx.set_arg_u32(k, 14, g_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let (gb_buf, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem,
                go_off,
                n_u32,
                c_out,
                out_shape.dims()[2],
                elem_size,
                dtype_code,
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    /// Runs 2D transposed convolution forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_conv_transpose2d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: ConvTranspose2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_conv_transpose2d(&x, &w, bias.as_ref(), params)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv_t2d total")?;
        if x.shape.numel() == 0 || w.shape.numel() == 0 {
            let n = out_shape.dims()[0];
            let c_out = out_shape.dims()[1];
            let spatial = total / (n * c_out);
            let (out, cu, hit) = self.fill_conv_bias_only(
                bias,
                n,
                c_out,
                spatial,
                x.dtype,
                dtype_code,
                "conv_transpose2d",
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;
        let (b_mem, b_off, has_bias, _bt) = match bias {
            Some(bv) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, bt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "conv_transpose2d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t2d N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t2d C_in")?;
        let hi_u32 = to_u32(x.shape.dims()[2], "conv_t2d H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[3], "conv_t2d W_in")?;
        let co_u32 = to_u32(out_shape.dims()[1], "conv_t2d C_out")?;
        let kh_u32 = to_u32(w.shape.dims()[2], "conv_t2d K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[3], "conv_t2d K_w")?;
        let ho_u32 = to_u32(out_shape.dims()[2], "conv_t2d H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[3], "conv_t2d W_out")?;
        let sh_u32 = to_u32(params.stride[0], "conv_t2d sh")?;
        let sw_u32 = to_u32(params.stride[1], "conv_t2d sw")?;
        let ph_u32 = to_u32(params.padding[0], "conv_t2d ph")?;
        let pw_u32 = to_u32(params.padding[1], "conv_t2d pw")?;
        let dh_u32 = to_u32(params.dilation[0], "conv_t2d dh")?;
        let dw_u32 = to_u32(params.dilation[1], "conv_t2d dw")?;
        let grp_u32 = to_u32(params.groups, "conv_t2d groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "conv_t2d_fwd_float",
            CONV_T2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_bias)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, ci_u32)?;
                ctx.set_arg_u32(k, 10, hi_u32)?;
                ctx.set_arg_u32(k, 11, wi_u32)?;
                ctx.set_arg_u32(k, 12, co_u32)?;
                ctx.set_arg_u32(k, 13, kh_u32)?;
                ctx.set_arg_u32(k, 14, kw_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sh_u32)?;
                ctx.set_arg_u32(k, 18, sw_u32)?;
                ctx.set_arg_u32(k, 19, ph_u32)?;
                ctx.set_arg_u32(k, 20, pw_u32)?;
                ctx.set_arg_u32(k, 21, dh_u32)?;
                ctx.set_arg_u32(k, 22, dw_u32)?;
                ctx.set_arg_u32(k, 23, grp_u32)?;
                ctx.set_arg_i32(k, 24, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs 2D transposed convolution backward natively on iGPU.
    pub fn run_conv_transpose2d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: ConvTranspose2dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv_transpose2d_backward(&grad_out, &x, &w, params)?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let c_out = out_shape.dims()[1];
        if go_numel == 0 || x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(checked_bytes(
                x_numel,
                elem_size,
                "conv_transpose2d_backward gx",
            )?)?;
            let gw = self.pool.alloc_zeroed(checked_bytes(
                w_numel,
                elem_size,
                "conv_transpose2d_backward gw",
            )?)?;
            if !has_bias {
                return Ok((gx, gw, None, 0, true));
            }
            if go_numel == 0 {
                let gb = self.pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose2d_backward gb",
                )?)?;
                return Ok((gx, gw, Some(gb), 0, true));
            }
            let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
            let n = out_shape.dims()[0];
            let n_u32 = to_u32(n, "conv_t2d_bwd N")?;
            let spatial = go_numel / (n * c_out);
            let (gb, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            return Ok((gx, gw, Some(gb), cu_b, hit_b));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t2d_bwd N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t2d_bwd C_in")?;
        let hi_u32 = to_u32(x.shape.dims()[2], "conv_t2d_bwd H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[3], "conv_t2d_bwd W_in")?;
        let co_u32 = to_u32(c_out, "conv_t2d_bwd C_out")?;
        let kh_u32 = to_u32(w.shape.dims()[2], "conv_t2d_bwd K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[3], "conv_t2d_bwd K_w")?;
        let ho_u32 = to_u32(out_shape.dims()[2], "conv_t2d_bwd H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[3], "conv_t2d_bwd W_out")?;
        let sh_u32 = to_u32(params.stride[0], "conv_t2d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[1], "conv_t2d_bwd sw")?;
        let ph_u32 = to_u32(params.padding[0], "conv_t2d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[1], "conv_t2d_bwd pw")?;
        let dh_u32 = to_u32(params.dilation[0], "conv_t2d_bwd dh")?;
        let dw_u32 = to_u32(params.dilation[1], "conv_t2d_bwd dw")?;
        let grp_u32 = to_u32(params.groups, "conv_t2d_bwd groups")?;

        let gx = self.pool.alloc_uninit(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose2d_backward gx",
        )?)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv_t2d_bwd_x_float",
            CONV_T2D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, hi_u32)?;
                ctx.set_arg_u32(k, 8, wi_u32)?;
                ctx.set_arg_u32(k, 9, co_u32)?;
                ctx.set_arg_u32(k, 10, kh_u32)?;
                ctx.set_arg_u32(k, 11, kw_u32)?;
                ctx.set_arg_u32(k, 12, ho_u32)?;
                ctx.set_arg_u32(k, 13, wo_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, ph_u32)?;
                ctx.set_arg_u32(k, 17, pw_u32)?;
                ctx.set_arg_u32(k, 18, dh_u32)?;
                ctx.set_arg_u32(k, 19, dw_u32)?;
                ctx.set_arg_u32(k, 20, grp_u32)?;
                ctx.set_arg_i32(k, 21, dtype_code)
            },
        )?;

        let gw = self.pool.alloc_uninit(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose2d_backward gw",
        )?)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv_t2d_bwd_w_float",
            CONV_T2D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, hi_u32)?;
                ctx.set_arg_u32(k, 8, wi_u32)?;
                ctx.set_arg_u32(k, 9, co_u32)?;
                ctx.set_arg_u32(k, 10, kh_u32)?;
                ctx.set_arg_u32(k, 11, kw_u32)?;
                ctx.set_arg_u32(k, 12, ho_u32)?;
                ctx.set_arg_u32(k, 13, wo_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, ph_u32)?;
                ctx.set_arg_u32(k, 17, pw_u32)?;
                ctx.set_arg_u32(k, 18, dh_u32)?;
                ctx.set_arg_u32(k, 19, dw_u32)?;
                ctx.set_arg_u32(k, 20, grp_u32)?;
                ctx.set_arg_i32(k, 21, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let (gb_buf, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem,
                go_off,
                n_u32,
                c_out,
                out_shape.dims()[2] * out_shape.dims()[3],
                elem_size,
                dtype_code,
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    /// Runs 3D transposed convolution forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_conv_transpose3d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: ConvTranspose3dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_conv_transpose3d(&x, &w, bias.as_ref(), params)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv_t3d total")?;
        if x.shape.numel() == 0 || w.shape.numel() == 0 {
            let n = out_shape.dims()[0];
            let c_out = out_shape.dims()[1];
            let spatial = total / (n * c_out);
            let (out, cu, hit) = self.fill_conv_bias_only(
                bias,
                n,
                c_out,
                spatial,
                x.dtype,
                dtype_code,
                "conv_transpose3d",
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;
        let (b_mem, b_off, has_bias, _bt) = match bias {
            Some(bv) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, bt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "conv_transpose3d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t3d N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t3d C_in")?;
        let di_u32 = to_u32(x.shape.dims()[2], "conv_t3d D_in")?;
        let hi_u32 = to_u32(x.shape.dims()[3], "conv_t3d H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[4], "conv_t3d W_in")?;
        let co_u32 = to_u32(out_shape.dims()[1], "conv_t3d C_out")?;
        let kd_u32 = to_u32(w.shape.dims()[2], "conv_t3d K_d")?;
        let kh_u32 = to_u32(w.shape.dims()[3], "conv_t3d K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[4], "conv_t3d K_w")?;
        let do_u32 = to_u32(out_shape.dims()[2], "conv_t3d D_out")?;
        let ho_u32 = to_u32(out_shape.dims()[3], "conv_t3d H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[4], "conv_t3d W_out")?;
        let sd_u32 = to_u32(params.stride[0], "conv_t3d sd")?;
        let sh_u32 = to_u32(params.stride[1], "conv_t3d sh")?;
        let sw_u32 = to_u32(params.stride[2], "conv_t3d sw")?;
        let pd_u32 = to_u32(params.padding[0], "conv_t3d pd")?;
        let ph_u32 = to_u32(params.padding[1], "conv_t3d ph")?;
        let pw_u32 = to_u32(params.padding[2], "conv_t3d pw")?;
        let dd_u32 = to_u32(params.dilation[0], "conv_t3d dd")?;
        let dh_u32 = to_u32(params.dilation[1], "conv_t3d dh")?;
        let dw_u32 = to_u32(params.dilation[2], "conv_t3d dw")?;
        let grp_u32 = to_u32(params.groups, "conv_t3d groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "conv_t3d_fwd_float",
            CONV_T3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_bias)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, ci_u32)?;
                ctx.set_arg_u32(k, 10, di_u32)?;
                ctx.set_arg_u32(k, 11, hi_u32)?;
                ctx.set_arg_u32(k, 12, wi_u32)?;
                ctx.set_arg_u32(k, 13, co_u32)?;
                ctx.set_arg_u32(k, 14, kd_u32)?;
                ctx.set_arg_u32(k, 15, kh_u32)?;
                ctx.set_arg_u32(k, 16, kw_u32)?;
                ctx.set_arg_u32(k, 17, do_u32)?;
                ctx.set_arg_u32(k, 18, ho_u32)?;
                ctx.set_arg_u32(k, 19, wo_u32)?;
                ctx.set_arg_u32(k, 20, sd_u32)?;
                ctx.set_arg_u32(k, 21, sh_u32)?;
                ctx.set_arg_u32(k, 22, sw_u32)?;
                ctx.set_arg_u32(k, 23, pd_u32)?;
                ctx.set_arg_u32(k, 24, ph_u32)?;
                ctx.set_arg_u32(k, 25, pw_u32)?;
                ctx.set_arg_u32(k, 26, dd_u32)?;
                ctx.set_arg_u32(k, 27, dh_u32)?;
                ctx.set_arg_u32(k, 28, dw_u32)?;
                ctx.set_arg_u32(k, 29, grp_u32)?;
                ctx.set_arg_i32(k, 30, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs 3D transposed convolution backward natively on iGPU.
    pub fn run_conv_transpose3d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: ConvTranspose3dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv_transpose3d_backward(&grad_out, &x, &w, params)?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let c_out = out_shape.dims()[1];
        if go_numel == 0 || x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(checked_bytes(
                x_numel,
                elem_size,
                "conv_transpose3d_backward gx",
            )?)?;
            let gw = self.pool.alloc_zeroed(checked_bytes(
                w_numel,
                elem_size,
                "conv_transpose3d_backward gw",
            )?)?;
            if !has_bias {
                return Ok((gx, gw, None, 0, true));
            }
            if go_numel == 0 {
                let gb = self.pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose3d_backward gb",
                )?)?;
                return Ok((gx, gw, Some(gb), 0, true));
            }
            let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
            let n = out_shape.dims()[0];
            let n_u32 = to_u32(n, "conv_t3d_bwd N")?;
            let spatial = go_numel / (n * c_out);
            let (gb, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            return Ok((gx, gw, Some(gb), cu_b, hit_b));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t3d_bwd N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t3d_bwd C_in")?;
        let di_u32 = to_u32(x.shape.dims()[2], "conv_t3d_bwd D_in")?;
        let hi_u32 = to_u32(x.shape.dims()[3], "conv_t3d_bwd H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[4], "conv_t3d_bwd W_in")?;
        let co_u32 = to_u32(c_out, "conv_t3d_bwd C_out")?;
        let kd_u32 = to_u32(w.shape.dims()[2], "conv_t3d_bwd K_d")?;
        let kh_u32 = to_u32(w.shape.dims()[3], "conv_t3d_bwd K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[4], "conv_t3d_bwd K_w")?;
        let do_u32 = to_u32(out_shape.dims()[2], "conv_t3d_bwd D_out")?;
        let ho_u32 = to_u32(out_shape.dims()[3], "conv_t3d_bwd H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[4], "conv_t3d_bwd W_out")?;
        let sd_u32 = to_u32(params.stride[0], "conv_t3d_bwd sd")?;
        let sh_u32 = to_u32(params.stride[1], "conv_t3d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[2], "conv_t3d_bwd sw")?;
        let pd_u32 = to_u32(params.padding[0], "conv_t3d_bwd pd")?;
        let ph_u32 = to_u32(params.padding[1], "conv_t3d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[2], "conv_t3d_bwd pw")?;
        let dd_u32 = to_u32(params.dilation[0], "conv_t3d_bwd dd")?;
        let dh_u32 = to_u32(params.dilation[1], "conv_t3d_bwd dh")?;
        let dw_u32 = to_u32(params.dilation[2], "conv_t3d_bwd dw")?;
        let grp_u32 = to_u32(params.groups, "conv_t3d_bwd groups")?;

        let gx = self.pool.alloc_uninit(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose3d_backward gx",
        )?)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv_t3d_bwd_x_float",
            CONV_T3D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, di_u32)?;
                ctx.set_arg_u32(k, 8, hi_u32)?;
                ctx.set_arg_u32(k, 9, wi_u32)?;
                ctx.set_arg_u32(k, 10, co_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, do_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sd_u32)?;
                ctx.set_arg_u32(k, 18, sh_u32)?;
                ctx.set_arg_u32(k, 19, sw_u32)?;
                ctx.set_arg_u32(k, 20, pd_u32)?;
                ctx.set_arg_u32(k, 21, ph_u32)?;
                ctx.set_arg_u32(k, 22, pw_u32)?;
                ctx.set_arg_u32(k, 23, dd_u32)?;
                ctx.set_arg_u32(k, 24, dh_u32)?;
                ctx.set_arg_u32(k, 25, dw_u32)?;
                ctx.set_arg_u32(k, 26, grp_u32)?;
                ctx.set_arg_i32(k, 27, dtype_code)
            },
        )?;

        let gw = self.pool.alloc_uninit(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose3d_backward gw",
        )?)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv_t3d_bwd_w_float",
            CONV_T3D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, di_u32)?;
                ctx.set_arg_u32(k, 8, hi_u32)?;
                ctx.set_arg_u32(k, 9, wi_u32)?;
                ctx.set_arg_u32(k, 10, co_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, do_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sd_u32)?;
                ctx.set_arg_u32(k, 18, sh_u32)?;
                ctx.set_arg_u32(k, 19, sw_u32)?;
                ctx.set_arg_u32(k, 20, pd_u32)?;
                ctx.set_arg_u32(k, 21, ph_u32)?;
                ctx.set_arg_u32(k, 22, pw_u32)?;
                ctx.set_arg_u32(k, 23, dd_u32)?;
                ctx.set_arg_u32(k, 24, dh_u32)?;
                ctx.set_arg_u32(k, 25, dw_u32)?;
                ctx.set_arg_u32(k, 26, grp_u32)?;
                ctx.set_arg_i32(k, 27, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let spatial = out_shape.dims()[2] * out_shape.dims()[3] * out_shape.dims()[4];
            let (gb_buf, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    /// Runs `adaptive_avg_pool2d` forward natively on iGPU (`F32`/`F16`/`BF16`, 3D or 4D).
    pub fn run_adaptive_avg_pool2d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 2],
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_avg_pool2d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "adaptive_avg_pool2d total")?;

        let rank = x.shape.rank();
        let dims = x.shape.dims();
        let (planes, h, w) = if rank == 3 {
            (dims[0], dims[1], dims[2])
        } else {
            (dims[0] * dims[1], dims[2], dims[3])
        };
        let [h_out, w_out] = output_size;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_avg_pool2d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool2d planes")?;
        let h_u32 = to_u32(h, "adaptive_avg_pool2d H")?;
        let w_u32 = to_u32(w, "adaptive_avg_pool2d W")?;
        let ho_u32 = to_u32(h_out, "adaptive_avg_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "adaptive_avg_pool2d W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool2d_fwd_float",
            ADAPTIVE_AVG_POOL2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, h_u32)?;
                ctx.set_arg_u32(k, 5, w_u32)?;
                ctx.set_arg_u32(k, 6, ho_u32)?;
                ctx.set_arg_u32(k, 7, wo_u32)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `adaptive_avg_pool2d` backward natively on iGPU (zero atomics).
    pub fn run_adaptive_avg_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_adaptive_pool2d_backward(&grad_out, in_shape, "adaptive_avg_pool2d_backward")?;
        let in_numel = in_shape.checked_numel()?;
        if in_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let in_bytes = checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool2d_backward",
        )?;
        if grad_out.shape.checked_numel()? == 0 {
            return Ok((self.pool.alloc_zeroed(in_bytes)?, 0, true));
        }
        let _ = to_u32(in_numel, "adaptive_avg_pool2d_bwd in_numel")?;

        let rank = in_shape.rank();
        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, h, w, h_out, w_out) = if rank == 3 {
            (in_d[0], in_d[1], in_d[2], go_d[1], go_d[2])
        } else {
            (in_d[0] * in_d[1], in_d[2], in_d[3], go_d[2], go_d[3])
        };

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(in_bytes)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool2d_bwd planes")?;
        let h_u32 = to_u32(h, "adaptive_avg_pool2d_bwd H")?;
        let w_u32 = to_u32(w, "adaptive_avg_pool2d_bwd W")?;
        let ho_u32 = to_u32(h_out, "adaptive_avg_pool2d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "adaptive_avg_pool2d_bwd W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool2d_bwd_float",
            ADAPTIVE_AVG_POOL2D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, h_u32)?;
                ctx.set_arg_u32(k, 5, w_u32)?;
                ctx.set_arg_u32(k, 6, ho_u32)?;
                ctx.set_arg_u32(k, 7, wo_u32)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    /// Runs `adaptive_max_pool2d` forward natively on iGPU returning `(shape, values, i32_indices, compile_us, hit)`.
    pub fn run_adaptive_max_pool2d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 2],
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_max_pool2d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }
        let _ = to_u32(total, "adaptive_max_pool2d total")?;

        let rank = x.shape.rank();
        let dims = x.shape.dims();
        let (planes, h, w) = if rank == 3 {
            (dims[0], dims[1], dims[2])
        } else {
            (dims[0] * dims[1], dims[2], dims[3])
        };
        let hw = h
            .checked_mul(w)
            .ok_or_else(|| FireError::InvalidArgument("adaptive_max_pool2d H*W overflow".into()))?;
        if hw > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "adaptive_max_pool2d spatial area {hw} exceeds i32::MAX"
            )));
        }
        let [h_out, w_out] = output_size;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_max_pool2d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "adaptive_max_pool2d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "adaptive_max_pool2d planes")?;
        let h_u32 = to_u32(h, "adaptive_max_pool2d H")?;
        let w_u32 = to_u32(w, "adaptive_max_pool2d W")?;
        let ho_u32 = to_u32(h_out, "adaptive_max_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "adaptive_max_pool2d W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_max_pool2d_fwd_float",
            ADAPTIVE_MAX_POOL2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, h_u32)?;
                ctx.set_arg_u32(k, 6, w_u32)?;
                ctx.set_arg_u32(k, 7, ho_u32)?;
                ctx.set_arg_u32(k, 8, wo_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    /// Runs `adaptive_max_pool2d` backward natively on iGPU via portable `atomic_add_f32` scatter.
    pub fn run_adaptive_max_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_adaptive_max_pool2d_backward(&grad_out, &indices, in_shape)?;

        let in_numel = in_shape.checked_numel()?;
        let total_out = grad_out.shape.checked_numel()?;
        if total_out == 0 {
            let in_bytes = checked_bytes(
                in_numel,
                grad_out.dtype.byte_size(),
                "adaptive_max_pool2d_backward",
            )?;
            return Ok((self.pool.alloc_zeroed(in_bytes)?, 0, true));
        }

        let rank = in_shape.rank();
        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (h_in, w_in, h_out, w_out) = if rank == 3 {
            (in_d[1], in_d[2], go_d[1], go_d[2])
        } else {
            (in_d[2], in_d[3], go_d[2], go_d[3])
        };
        let in_plane_size = h_in * w_in;
        if in_plane_size == 0 {
            return Err(FireError::OutOfBounds(
                "adaptive_max_pool2d_backward index out of bounds for empty spatial plane".into(),
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let grad_in_f32 = self.pool.alloc_zeroed(checked_bytes(
            in_numel,
            4,
            "adaptive_max_pool2d_backward f32",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in_f32)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let total_u32 = to_u32(total_out, "adaptive_max_pool2d_bwd total_out")?;
        let out_ps_u32 = to_u32(h_out * w_out, "adaptive_max_pool2d_bwd out_plane")?;
        let in_ps_u32 = to_u32(in_plane_size, "adaptive_max_pool2d_bwd in_plane")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_max_pool2d_bwd_f32",
            ADAPTIVE_MAX_POOL2D_BWD_F32_SRC,
            &[total_out],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gi_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, out_ps_u32)?;
                ctx.set_arg_u32(k, 8, in_ps_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "adaptive_max_pool2d_backward index out of bounds for plane size {in_plane_size}"
            )));
        }
        if grad_out.dtype == DType::F32 {
            return Ok((grad_in_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_in_f32, in_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    /// Runs `interpolate` forward natively on iGPU across all 5 modes (`Nearest`, `Linear`,
    /// `Bilinear`, `Bicubic`, `Trilinear`) for `F32`/`F16`/`BF16`.
    pub fn run_interpolate(
        &self,
        x: TensorView<'_>,
        out_spatial: &[usize],
        mode: InterpolateMode,
        align_corners: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_interpolate(&x, out_spatial, mode)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "interpolate total")?;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "interpolate")?)?;
        let out_mem = require_raw_mem(&out)?;

        let dims = x.shape.dims();
        let planes = dims[0] * dims[1];
        let planes_u32 = to_u32(planes, "interpolate planes")?;
        let ac_u32 = u32::from(align_corners);

        let (cu, hit) = match mode {
            InterpolateMode::Nearest => {
                let (d_in, h_in, w_in, d_out, h_out, w_out) = match x.shape.rank() {
                    3 => (1, 1, dims[2], 1, 1, out_spatial[0]),
                    4 => (1, dims[2], dims[3], 1, out_spatial[0], out_spatial[1]),
                    5 => (
                        dims[2],
                        dims[3],
                        dims[4],
                        out_spatial[0],
                        out_spatial[1],
                        out_spatial[2],
                    ),
                    _ => unreachable!(),
                };
                let di_u32 = to_u32(d_in, "interp D_in")?;
                let hi_u32 = to_u32(h_in, "interp H_in")?;
                let wi_u32 = to_u32(w_in, "interp W_in")?;
                let do_u32 = to_u32(d_out, "interp D_out")?;
                let ho_u32 = to_u32(h_out, "interp H_out")?;
                let wo_u32 = to_u32(w_out, "interp W_out")?;
                self.launch_cached_kernel(
                    "interp_nearest_nd_fwd_float",
                    INTERP_NEAREST_ND_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, di_u32)?;
                        ctx.set_arg_u32(k, 5, hi_u32)?;
                        ctx.set_arg_u32(k, 6, wi_u32)?;
                        ctx.set_arg_u32(k, 7, do_u32)?;
                        ctx.set_arg_u32(k, 8, ho_u32)?;
                        ctx.set_arg_u32(k, 9, wo_u32)?;
                        ctx.set_arg_i32(k, 10, dtype_code)
                    },
                )?
            }
            InterpolateMode::Linear => {
                let li_u32 = to_u32(dims[2], "interp L_in")?;
                let lo_u32 = to_u32(out_spatial[0], "interp L_out")?;
                self.launch_cached_kernel(
                    "interp_linear1d_fwd_float",
                    INTERP_LINEAR1D_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, li_u32)?;
                        ctx.set_arg_u32(k, 5, lo_u32)?;
                        ctx.set_arg_u32(k, 6, ac_u32)?;
                        ctx.set_arg_i32(k, 7, dtype_code)
                    },
                )?
            }
            InterpolateMode::Bilinear => {
                let hi_u32 = to_u32(dims[2], "interp H_in")?;
                let wi_u32 = to_u32(dims[3], "interp W_in")?;
                let ho_u32 = to_u32(out_spatial[0], "interp H_out")?;
                let wo_u32 = to_u32(out_spatial[1], "interp W_out")?;
                self.launch_cached_kernel(
                    "interp_bilinear2d_fwd_float",
                    INTERP_BILINEAR2D_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, hi_u32)?;
                        ctx.set_arg_u32(k, 5, wi_u32)?;
                        ctx.set_arg_u32(k, 6, ho_u32)?;
                        ctx.set_arg_u32(k, 7, wo_u32)?;
                        ctx.set_arg_u32(k, 8, ac_u32)?;
                        ctx.set_arg_i32(k, 9, dtype_code)
                    },
                )?
            }
            InterpolateMode::Bicubic => {
                let hi_u32 = to_u32(dims[2], "interp H_in")?;
                let wi_u32 = to_u32(dims[3], "interp W_in")?;
                let ho_u32 = to_u32(out_spatial[0], "interp H_out")?;
                let wo_u32 = to_u32(out_spatial[1], "interp W_out")?;
                self.launch_cached_kernel(
                    "interp_bicubic2d_fwd_float",
                    INTERP_BICUBIC2D_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, hi_u32)?;
                        ctx.set_arg_u32(k, 5, wi_u32)?;
                        ctx.set_arg_u32(k, 6, ho_u32)?;
                        ctx.set_arg_u32(k, 7, wo_u32)?;
                        ctx.set_arg_u32(k, 8, ac_u32)?;
                        ctx.set_arg_i32(k, 9, dtype_code)
                    },
                )?
            }
            InterpolateMode::Trilinear => {
                let di_u32 = to_u32(dims[2], "interp D_in")?;
                let hi_u32 = to_u32(dims[3], "interp H_in")?;
                let wi_u32 = to_u32(dims[4], "interp W_in")?;
                let do_u32 = to_u32(out_spatial[0], "interp D_out")?;
                let ho_u32 = to_u32(out_spatial[1], "interp H_out")?;
                let wo_u32 = to_u32(out_spatial[2], "interp W_out")?;
                self.launch_cached_kernel(
                    "interp_trilinear3d_fwd_float",
                    INTERP_TRILINEAR3D_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, di_u32)?;
                        ctx.set_arg_u32(k, 5, hi_u32)?;
                        ctx.set_arg_u32(k, 6, wi_u32)?;
                        ctx.set_arg_u32(k, 7, do_u32)?;
                        ctx.set_arg_u32(k, 8, ho_u32)?;
                        ctx.set_arg_u32(k, 9, wo_u32)?;
                        ctx.set_arg_u32(k, 10, ac_u32)?;
                        ctx.set_arg_i32(k, 11, dtype_code)
                    },
                )?
            }
        };
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `interpolate` backward natively on iGPU across all 5 modes (`F32`/`F16`/`BF16`).
    pub fn run_interpolate_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        mode: InterpolateMode,
        align_corners: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_interpolate_backward(&grad_out, in_shape, mode)?;

        let in_numel = in_shape.checked_numel()?;
        let total_out = grad_out.shape.checked_numel()?;
        if in_numel == 0 || total_out == 0 {
            let in_bytes =
                checked_bytes(in_numel, grad_out.dtype.byte_size(), "interpolate_backward")?;
            return Ok((self.pool.alloc_zeroed(in_bytes)?, 0, true));
        }
        let _ = to_u32(total_out, "interpolate_bwd total_out")?;

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in_f32 =
            self.pool
                .alloc_zeroed(checked_bytes(in_numel, 4, "interpolate_backward f32")?)?;
        let gi_mem = require_raw_mem(&grad_in_f32)?;

        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let planes = in_d[0] * in_d[1];
        let planes_u32 = to_u32(planes, "interpolate_bwd planes")?;
        let ac_u32 = u32::from(align_corners);

        let (cu, hit) = match mode {
            InterpolateMode::Nearest => {
                let (d_in, h_in, w_in, d_out, h_out, w_out) = match in_shape.rank() {
                    3 => (1, 1, in_d[2], 1, 1, go_d[2]),
                    4 => (1, in_d[2], in_d[3], 1, go_d[2], go_d[3]),
                    5 => (in_d[2], in_d[3], in_d[4], go_d[2], go_d[3], go_d[4]),
                    _ => unreachable!(),
                };
                let di_u32 = to_u32(d_in, "interp_bwd D_in")?;
                let hi_u32 = to_u32(h_in, "interp_bwd H_in")?;
                let wi_u32 = to_u32(w_in, "interp_bwd W_in")?;
                let do_u32 = to_u32(d_out, "interp_bwd D_out")?;
                let ho_u32 = to_u32(h_out, "interp_bwd H_out")?;
                let wo_u32 = to_u32(w_out, "interp_bwd W_out")?;
                self.launch_cached_kernel(
                    "interp_nearest_nd_bwd_f32",
                    INTERP_NEAREST_ND_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, di_u32)?;
                        ctx.set_arg_u32(k, 5, hi_u32)?;
                        ctx.set_arg_u32(k, 6, wi_u32)?;
                        ctx.set_arg_u32(k, 7, do_u32)?;
                        ctx.set_arg_u32(k, 8, ho_u32)?;
                        ctx.set_arg_u32(k, 9, wo_u32)?;
                        ctx.set_arg_i32(k, 10, dtype_code)
                    },
                )?
            }
            InterpolateMode::Linear => {
                let li_u32 = to_u32(in_d[2], "interp_bwd L_in")?;
                let lo_u32 = to_u32(go_d[2], "interp_bwd L_out")?;
                self.launch_cached_kernel(
                    "interp_linear1d_bwd_f32",
                    INTERP_LINEAR1D_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, li_u32)?;
                        ctx.set_arg_u32(k, 5, lo_u32)?;
                        ctx.set_arg_u32(k, 6, ac_u32)?;
                        ctx.set_arg_i32(k, 7, dtype_code)
                    },
                )?
            }
            InterpolateMode::Bilinear => {
                let hi_u32 = to_u32(in_d[2], "interp_bwd H_in")?;
                let wi_u32 = to_u32(in_d[3], "interp_bwd W_in")?;
                let ho_u32 = to_u32(go_d[2], "interp_bwd H_out")?;
                let wo_u32 = to_u32(go_d[3], "interp_bwd W_out")?;
                self.launch_cached_kernel(
                    "interp_bilinear2d_bwd_f32",
                    INTERP_BILINEAR2D_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, hi_u32)?;
                        ctx.set_arg_u32(k, 5, wi_u32)?;
                        ctx.set_arg_u32(k, 6, ho_u32)?;
                        ctx.set_arg_u32(k, 7, wo_u32)?;
                        ctx.set_arg_u32(k, 8, ac_u32)?;
                        ctx.set_arg_i32(k, 9, dtype_code)
                    },
                )?
            }
            InterpolateMode::Bicubic => {
                let hi_u32 = to_u32(in_d[2], "interp_bwd H_in")?;
                let wi_u32 = to_u32(in_d[3], "interp_bwd W_in")?;
                let ho_u32 = to_u32(go_d[2], "interp_bwd H_out")?;
                let wo_u32 = to_u32(go_d[3], "interp_bwd W_out")?;
                self.launch_cached_kernel(
                    "interp_bicubic2d_bwd_f32",
                    INTERP_BICUBIC2D_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, hi_u32)?;
                        ctx.set_arg_u32(k, 5, wi_u32)?;
                        ctx.set_arg_u32(k, 6, ho_u32)?;
                        ctx.set_arg_u32(k, 7, wo_u32)?;
                        ctx.set_arg_u32(k, 8, ac_u32)?;
                        ctx.set_arg_i32(k, 9, dtype_code)
                    },
                )?
            }
            InterpolateMode::Trilinear => {
                let di_u32 = to_u32(in_d[2], "interp_bwd D_in")?;
                let hi_u32 = to_u32(in_d[3], "interp_bwd H_in")?;
                let wi_u32 = to_u32(in_d[4], "interp_bwd W_in")?;
                let do_u32 = to_u32(go_d[2], "interp_bwd D_out")?;
                let ho_u32 = to_u32(go_d[3], "interp_bwd H_out")?;
                let wo_u32 = to_u32(go_d[4], "interp_bwd W_out")?;
                self.launch_cached_kernel(
                    "interp_trilinear3d_bwd_f32",
                    INTERP_TRILINEAR3D_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, di_u32)?;
                        ctx.set_arg_u32(k, 5, hi_u32)?;
                        ctx.set_arg_u32(k, 6, wi_u32)?;
                        ctx.set_arg_u32(k, 7, do_u32)?;
                        ctx.set_arg_u32(k, 8, ho_u32)?;
                        ctx.set_arg_u32(k, 9, wo_u32)?;
                        ctx.set_arg_u32(k, 10, ac_u32)?;
                        ctx.set_arg_i32(k, 11, dtype_code)
                    },
                )?
            }
        };

        if grad_out.dtype == DType::F32 {
            return Ok((grad_in_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_in_f32, in_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    /// Runs `unfold_im2col` natively on iGPU (`F32`/`F16`/`BF16`, zero atomics).
    pub fn run_unfold_im2col(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let (out_shape, h_out, w_out) =
            validate_unfold_im2col(&x, kernel_size, dilation, padding, stride)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "unfold_im2col total")?;

        let dims = x.shape.dims();
        let (n, c, h, w) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (1, dims[0], dims[1], dims[2])
        };

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "unfold_im2col")?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(n, "im2col N")?;
        let c_u32 = to_u32(c, "im2col C")?;
        let h_u32 = to_u32(h, "im2col H")?;
        let w_u32 = to_u32(w, "im2col W")?;
        let kh_u32 = to_u32(kernel_size[0], "im2col kh")?;
        let kw_u32 = to_u32(kernel_size[1], "im2col kw")?;
        let ho_u32 = to_u32(h_out, "im2col H_out")?;
        let wo_u32 = to_u32(w_out, "im2col W_out")?;
        let dh_u32 = to_u32(dilation[0], "im2col dh")?;
        let dw_u32 = to_u32(dilation[1], "im2col dw")?;
        let ph_u32 = to_u32(padding[0], "im2col ph")?;
        let pw_u32 = to_u32(padding[1], "im2col pw")?;
        let sh_u32 = to_u32(stride[0], "im2col sh")?;
        let sw_u32 = to_u32(stride[1], "im2col sw")?;

        let (cu, hit) = self.launch_cached_kernel(
            "unfold_im2col_float",
            UNFOLD_IM2COL_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, c_u32)?;
                ctx.set_arg_u32(k, 5, h_u32)?;
                ctx.set_arg_u32(k, 6, w_u32)?;
                ctx.set_arg_u32(k, 7, kh_u32)?;
                ctx.set_arg_u32(k, 8, kw_u32)?;
                ctx.set_arg_u32(k, 9, ho_u32)?;
                ctx.set_arg_u32(k, 10, wo_u32)?;
                ctx.set_arg_u32(k, 11, dh_u32)?;
                ctx.set_arg_u32(k, 12, dw_u32)?;
                ctx.set_arg_u32(k, 13, ph_u32)?;
                ctx.set_arg_u32(k, 14, pw_u32)?;
                ctx.set_arg_u32(k, 15, sh_u32)?;
                ctx.set_arg_u32(k, 16, sw_u32)?;
                ctx.set_arg_i32(k, 17, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `fold_col2im` natively on iGPU (`F32`/`F16`/`BF16`, gather-based with zero atomics).
    pub fn run_fold_col2im(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let (out_shape, h_out, w_out) =
            validate_fold_col2im(&x, output_size, kernel_size, dilation, padding, stride)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "fold_col2im total")?;

        let (n, c) = if out_shape.rank() == 4 {
            (out_shape.dims()[0], out_shape.dims()[1])
        } else {
            (1, out_shape.dims()[0])
        };

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "fold_col2im")?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(n, "col2im N")?;
        let c_u32 = to_u32(c, "col2im C")?;
        let h_u32 = to_u32(output_size[0], "col2im H")?;
        let w_u32 = to_u32(output_size[1], "col2im W")?;
        let kh_u32 = to_u32(kernel_size[0], "col2im kh")?;
        let kw_u32 = to_u32(kernel_size[1], "col2im kw")?;
        let ho_u32 = to_u32(h_out, "col2im H_out")?;
        let wo_u32 = to_u32(w_out, "col2im W_out")?;
        let dh_u32 = to_u32(dilation[0], "col2im dh")?;
        let dw_u32 = to_u32(dilation[1], "col2im dw")?;
        let ph_u32 = to_u32(padding[0], "col2im ph")?;
        let pw_u32 = to_u32(padding[1], "col2im pw")?;
        let sh_u32 = to_u32(stride[0], "col2im sh")?;
        let sw_u32 = to_u32(stride[1], "col2im sw")?;

        let (cu, hit) = self.launch_cached_kernel(
            "fold_col2im_float",
            FOLD_COL2IM_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, c_u32)?;
                ctx.set_arg_u32(k, 5, h_u32)?;
                ctx.set_arg_u32(k, 6, w_u32)?;
                ctx.set_arg_u32(k, 7, kh_u32)?;
                ctx.set_arg_u32(k, 8, kw_u32)?;
                ctx.set_arg_u32(k, 9, ho_u32)?;
                ctx.set_arg_u32(k, 10, wo_u32)?;
                ctx.set_arg_u32(k, 11, dh_u32)?;
                ctx.set_arg_u32(k, 12, dw_u32)?;
                ctx.set_arg_u32(k, 13, ph_u32)?;
                ctx.set_arg_u32(k, 14, pw_u32)?;
                ctx.set_arg_u32(k, 15, sh_u32)?;
                ctx.set_arg_u32(k, 16, sw_u32)?;
                ctx.set_arg_i32(k, 17, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `embedding_bag` forward natively on iGPU (`F32`/`F16`/`BF16`), returning
    /// `(out_shape, output_buf, Option<max_indices_i32_buf>, compile_us, hit)`.
    pub fn run_embedding_bag(
        &self,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
        offsets: Option<TensorView<'_>>,
        mode: EmbeddingBagMode,
        per_sample_weights: Option<TensorView<'_>>,
        padding_idx: Option<i64>,
    ) -> FireResult<(Shape, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(weight.dtype)?;
        let (out_shape, resolved_pad, num_bags, fixed_bag_len, is_2d) =
            validate_embedding_bag_args(
                &weight,
                &indices,
                offsets.as_ref(),
                mode,
                per_sample_weights.as_ref(),
                padding_idx,
            )?;
        let v = weight.shape.dims()[0];
        let d = weight.shape.dims()[1];
        let num_indices = indices.shape.checked_numel()?;
        let total = out_shape.checked_numel()?;
        let is_max = mode == EmbeddingBagMode::Max;

        if total == 0 {
            let (cu_v, hit_v) = self.validate_embedding_bag_igpu_indices(
                indices,
                offsets,
                v,
                num_bags,
                num_indices,
                is_2d,
                "embedding_bag",
            )?;
            let max_buf = is_max.then(|| self.pool.alloc_zeroed(0)).transpose()?;
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, max_buf, cu_v, hit_v));
        }

        if num_indices == 0 || v == 0 {
            let (cu_v, hit_v) = self.validate_embedding_bag_igpu_indices(
                indices,
                offsets,
                v,
                num_bags,
                num_indices,
                is_2d,
                "embedding_bag",
            )?;
            if v == 0 && num_indices > 0 {
                return Err(FireError::OutOfBounds(
                    "embedding_bag: index out of bounds for vocab size 0".into(),
                ));
            }
            let out_bytes = checked_bytes(total, weight.dtype.byte_size(), "embedding_bag out")?;
            let out = self.pool.alloc_zeroed(out_bytes)?;
            let (max_buf, cu_m, hit_m) = if is_max {
                let (mb, cm, hm) = self.fill_i32_buf_spatial(total, -1)?;
                (Some(mb), cm, hm)
            } else {
                (None, 0, true)
            };
            return Ok((out_shape, out, max_buf, cu_v + cu_m, hit_v && hit_m));
        }

        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(weight)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let (off_mem, off_off, off_is_i64, _ot) = match offsets {
            Some(ov) if ov.shape.numel() > 0 => {
                let (om, oo, ot) = self.ensure_contiguous_igpu(ov)?;
                (om, oo, index_is_i64(ov.dtype, "embedding_bag offsets")?, ot)
            }
            Some(ov) => (
                w_mem,
                0u32,
                index_is_i64(ov.dtype, "embedding_bag offsets")?,
                None,
            ),
            None => (w_mem, 0u32, 0i32, None),
        };
        let (psw_mem, psw_off, has_psw, _pt) = match per_sample_weights {
            Some(pv) if pv.shape.numel() > 0 => {
                let (pm, po, pt) = self.ensure_contiguous_igpu(pv)?;
                (pm, po, 1u32, pt)
            }
            Some(_) => (w_mem, 0u32, 1u32, None),
            None => (w_mem, 0u32, 0u32, None),
        };
        let idx_is_i64 = index_is_i64(indices.dtype, "embedding_bag indices")?;

        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            weight.dtype.byte_size(),
            "embedding_bag out",
        )?)?;
        let out_mem = require_raw_mem(&out)?;
        let max_buf = if is_max {
            Some(
                self.pool
                    .alloc_uninit(checked_bytes(total, 4, "embedding_bag max_indices")?)?,
            )
        } else {
            None
        };
        let max_mem = match max_buf.as_ref() {
            Some(b) => require_raw_mem(b)?,
            None => out_mem,
        };
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let mode_code: u32 = match mode {
            EmbeddingBagMode::Sum => 0,
            EmbeddingBagMode::Mean => 1,
            EmbeddingBagMode::Max => 2,
        };
        let v_u32 = to_u32(v, "embedding_bag V")?;
        let d_u32 = to_u32(d, "embedding_bag D")?;
        let nb_u32 = to_u32(num_bags, "embedding_bag num_bags")?;
        let ni_u32 = to_u32(num_indices, "embedding_bag num_indices")?;
        let fl_u32 = to_u32(fixed_bag_len, "embedding_bag fixed_bag_len")?;
        let pad_i64 = resolved_pad.map_or(-1i64, |p| p as i64);

        let (cu, hit) = self.launch_cached_kernel(
            "embedding_bag_fwd_float",
            EMBEDDING_BAG_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, w_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, off_mem)?;
                ctx.set_arg_mem(k, 3, psw_mem)?;
                ctx.set_arg_mem(k, 4, out_mem)?;
                ctx.set_arg_mem(k, 5, max_mem)?;
                ctx.set_arg_mem(k, 6, err_mem)?;
                ctx.set_arg_u32(k, 7, w_off)?;
                ctx.set_arg_u32(k, 8, idx_off)?;
                ctx.set_arg_u32(k, 9, off_off)?;
                ctx.set_arg_u32(k, 10, psw_off)?;
                ctx.set_arg_u32(k, 11, v_u32)?;
                ctx.set_arg_u32(k, 12, d_u32)?;
                ctx.set_arg_u32(k, 13, nb_u32)?;
                ctx.set_arg_u32(k, 14, ni_u32)?;
                ctx.set_arg_u32(k, 15, fl_u32)?;
                ctx.set_arg_u32(k, 16, u32::from(is_2d))?;
                ctx.set_arg_u32(k, 17, mode_code)?;
                ctx.set_arg_u32(k, 18, has_psw)?;
                ctx.set_arg_i64(k, 19, pad_i64)?;
                ctx.set_arg_i32(k, 20, idx_is_i64)?;
                ctx.set_arg_i32(k, 21, off_is_i64)?;
                ctx.set_arg_i32(k, 22, dtype_code)
            },
        )?;

        self.check_embedding_bag_err_flag(&err_buf, v, "embedding_bag")?;
        Ok((out_shape, out, max_buf, cu, hit))
    }

    /// Runs `embedding_bag` backward natively on iGPU returning
    /// `(Option<grad_weight>, Option<grad_psw>, compile_us, hit)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_embedding_bag_backward(
        &self,
        grad_out: TensorView<'_>,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
        offsets: Option<TensorView<'_>>,
        mode: EmbeddingBagMode,
        per_sample_weights: Option<TensorView<'_>>,
        max_indices: Option<TensorView<'_>>,
        padding_idx: Option<i64>,
        need_weight_grad: bool,
        need_psw_grad: bool,
    ) -> FireResult<(Option<IgpuBuffer>, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(weight.dtype)?;
        let elem_size = weight.dtype.byte_size();
        let (out_shape, resolved_pad, num_bags, fixed_bag_len, is_2d) =
            validate_embedding_bag_args(
                &weight,
                &indices,
                offsets.as_ref(),
                mode,
                per_sample_weights.as_ref(),
                padding_idx,
            )?;
        if grad_out.dtype != weight.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "embedding_bag_backward: grad_out dtype {} does not match weight dtype {}",
                grad_out.dtype, weight.dtype
            )));
        }
        if grad_out.shape != &out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "embedding_bag_backward: grad_out shape {} does not match expected {}",
                grad_out.shape, out_shape
            )));
        }
        if mode == EmbeddingBagMode::Max {
            let mv = max_indices.ok_or_else(|| {
                FireError::InvalidArgument(
                    "embedding_bag_backward: Max mode requires saved max_indices".into(),
                )
            })?;
            if mv.dtype != DType::I32 {
                return Err(FireError::DTypeMismatch(format!(
                    "embedding_bag_backward: max_indices must be I32, got {}",
                    mv.dtype
                )));
            }
            if mv.shape != &out_shape {
                return Err(FireError::ShapeMismatch(format!(
                    "embedding_bag_backward: max_indices shape {} does not match expected {}",
                    mv.shape, out_shape
                )));
            }
        }

        let v = weight.shape.dims()[0];
        let d = weight.shape.dims()[1];
        let w_numel = weight.shape.checked_numel()?;
        let num_indices = indices.shape.checked_numel()?;
        let total = out_shape.checked_numel()?;

        let mut total_cu = 0u64;
        let mut all_hit = true;

        if total == 0 || num_indices == 0 || v == 0 {
            let (cu_v, hit_v) = self.validate_embedding_bag_igpu_indices(
                indices,
                offsets,
                v,
                num_bags,
                num_indices,
                is_2d,
                "embedding_bag_backward",
            )?;
            if v == 0 && num_indices > 0 {
                return Err(FireError::OutOfBounds(
                    "embedding_bag_backward: index out of bounds for vocab size 0".into(),
                ));
            }
            let gw_bytes = checked_bytes(w_numel, elem_size, "embedding_bag_backward gw")?;
            let gpsw_bytes = checked_bytes(num_indices, elem_size, "embedding_bag_backward gpsw")?;
            let gw = need_weight_grad
                .then(|| self.pool.alloc_zeroed(gw_bytes))
                .transpose()?;
            let gpsw = (need_psw_grad && per_sample_weights.is_some())
                .then(|| self.pool.alloc_zeroed(gpsw_bytes))
                .transpose()?;
            return Ok((gw, gpsw, cu_v, hit_v));
        }

        let run_psw = need_psw_grad && per_sample_weights.is_some();
        if !need_weight_grad && !run_psw {
            let (cu_v, hit_v) = self.validate_embedding_bag_igpu_indices(
                indices,
                offsets,
                v,
                num_bags,
                num_indices,
                is_2d,
                "embedding_bag_backward",
            )?;
            return Ok((None, None, cu_v, hit_v));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let (off_mem, off_off, off_is_i64, _ot) = match offsets {
            Some(ov) if ov.shape.numel() > 0 => {
                let (om, oo, ot) = self.ensure_contiguous_igpu(ov)?;
                (
                    om,
                    oo,
                    index_is_i64(ov.dtype, "embedding_bag_bwd offsets")?,
                    ot,
                )
            }
            Some(ov) => (
                go_mem,
                0u32,
                index_is_i64(ov.dtype, "embedding_bag_bwd offsets")?,
                None,
            ),
            None => (go_mem, 0u32, 0i32, None),
        };
        let (psw_mem, psw_off, has_psw, _pt) = match per_sample_weights {
            Some(pv) => {
                let (pm, po, pt) = self.ensure_contiguous_igpu(pv)?;
                (pm, po, 1u32, pt)
            }
            None => (go_mem, 0u32, 0u32, None),
        };
        let dummy_max_buf = if mode == EmbeddingBagMode::Max {
            None
        } else {
            Some(self.pool.alloc_zeroed(4)?)
        };
        let (max_mem, max_off, _mt) = if mode == EmbeddingBagMode::Max {
            let mv = max_indices.ok_or_else(|| {
                FireError::InvalidArgument(
                    "embedding_bag_backward: Max mode requires saved max_indices".into(),
                )
            })?;
            self.ensure_contiguous_igpu(mv)?
        } else {
            let dm = dummy_max_buf.as_ref().ok_or_else(|| {
                FireError::BackendError("embedding_bag_backward: missing dummy max buffer".into())
            })?;
            (require_raw_mem(dm)?, 0u32, None)
        };

        let idx_is_i64 = index_is_i64(indices.dtype, "embedding_bag_bwd indices")?;
        let v_u32 = to_u32(v, "embedding_bag_bwd V")?;
        let d_u32 = to_u32(d, "embedding_bag_bwd D")?;
        let nb_u32 = to_u32(num_bags, "embedding_bag_bwd num_bags")?;
        let ni_u32 = to_u32(num_indices, "embedding_bag_bwd num_indices")?;
        let fl_u32 = to_u32(fixed_bag_len, "embedding_bag_bwd fixed_bag_len")?;
        let pad_i64 = resolved_pad.map_or(-1i64, |p| p as i64);
        let mode_code: u32 = match mode {
            EmbeddingBagMode::Sum => 0,
            EmbeddingBagMode::Mean => 1,
            EmbeddingBagMode::Max => 2,
        };

        let grad_weight = if need_weight_grad {
            let gw_f32 = self.pool.alloc_zeroed(checked_bytes(
                w_numel,
                4,
                "embedding_bag_backward gw_f32",
            )?)?;
            let gw_mem = require_raw_mem(&gw_f32)?;
            let err_buf = self.pool.alloc_zeroed(4)?;
            let err_mem = require_raw_mem(&err_buf)?;
            let (cu, hit) = self.launch_cached_kernel(
                "embedding_bag_bwd_weight_f32",
                EMBEDDING_BAG_BWD_WEIGHT_F32_SRC,
                &[total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, idx_mem)?;
                    ctx.set_arg_mem(k, 2, off_mem)?;
                    ctx.set_arg_mem(k, 3, psw_mem)?;
                    ctx.set_arg_mem(k, 4, max_mem)?;
                    ctx.set_arg_mem(k, 5, gw_mem)?;
                    ctx.set_arg_mem(k, 6, err_mem)?;
                    ctx.set_arg_u32(k, 7, go_off)?;
                    ctx.set_arg_u32(k, 8, idx_off)?;
                    ctx.set_arg_u32(k, 9, off_off)?;
                    ctx.set_arg_u32(k, 10, psw_off)?;
                    ctx.set_arg_u32(k, 11, max_off)?;
                    ctx.set_arg_u32(k, 12, v_u32)?;
                    ctx.set_arg_u32(k, 13, d_u32)?;
                    ctx.set_arg_u32(k, 14, nb_u32)?;
                    ctx.set_arg_u32(k, 15, ni_u32)?;
                    ctx.set_arg_u32(k, 16, fl_u32)?;
                    ctx.set_arg_u32(k, 17, u32::from(is_2d))?;
                    ctx.set_arg_u32(k, 18, mode_code)?;
                    ctx.set_arg_u32(k, 19, has_psw)?;
                    ctx.set_arg_i64(k, 20, pad_i64)?;
                    ctx.set_arg_i32(k, 21, idx_is_i64)?;
                    ctx.set_arg_i32(k, 22, off_is_i64)?;
                    ctx.set_arg_i32(k, 23, dtype_code)
                },
            )?;
            self.check_embedding_bag_err_flag(&err_buf, v, "embedding_bag_backward")?;
            total_cu += cu;
            all_hit &= hit;
            if weight.dtype == DType::F32 {
                Some(gw_f32)
            } else {
                let (casted, cu2, hit2) = self.cast_f32_to_dtype(&gw_f32, w_numel, weight.dtype)?;
                total_cu += cu2;
                all_hit &= hit2;
                Some(casted)
            }
        } else {
            None
        };

        let grad_psw = if run_psw {
            let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(weight)?;
            let gpsw = self.pool.alloc_uninit(checked_bytes(
                num_indices,
                elem_size,
                "embedding_bag_backward gpsw",
            )?)?;
            let gpsw_mem = require_raw_mem(&gpsw)?;
            let err_buf = self.pool.alloc_zeroed(4)?;
            let err_mem = require_raw_mem(&err_buf)?;
            let psw_work = if is_2d {
                num_indices
            } else {
                num_indices.max(num_bags)
            };
            let (cu, hit) = self.launch_cached_kernel(
                "embedding_bag_bwd_psw_float",
                EMBEDDING_BAG_BWD_PSW_SRC,
                &[psw_work],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, w_mem)?;
                    ctx.set_arg_mem(k, 2, idx_mem)?;
                    ctx.set_arg_mem(k, 3, off_mem)?;
                    ctx.set_arg_mem(k, 4, gpsw_mem)?;
                    ctx.set_arg_mem(k, 5, err_mem)?;
                    ctx.set_arg_u32(k, 6, go_off)?;
                    ctx.set_arg_u32(k, 7, w_off)?;
                    ctx.set_arg_u32(k, 8, idx_off)?;
                    ctx.set_arg_u32(k, 9, off_off)?;
                    ctx.set_arg_u32(k, 10, v_u32)?;
                    ctx.set_arg_u32(k, 11, d_u32)?;
                    ctx.set_arg_u32(k, 12, nb_u32)?;
                    ctx.set_arg_u32(k, 13, ni_u32)?;
                    ctx.set_arg_u32(k, 14, fl_u32)?;
                    ctx.set_arg_u32(k, 15, u32::from(is_2d))?;
                    ctx.set_arg_i64(k, 16, pad_i64)?;
                    ctx.set_arg_i32(k, 17, idx_is_i64)?;
                    ctx.set_arg_i32(k, 18, off_is_i64)?;
                    ctx.set_arg_i32(k, 19, dtype_code)
                },
            )?;
            self.check_embedding_bag_err_flag(&err_buf, v, "embedding_bag_backward")?;
            total_cu += cu;
            all_hit &= hit;
            Some(gpsw)
        } else {
            None
        };

        Ok((grad_weight, grad_psw, total_cu, all_hit))
    }

    /// Runs native OpenCL `F32`/`F16`/`BF16` CSR SpMM `C[m, n] = A_csr[m, k] @ B[k, n]`
    /// with zero CPU fallback (`cpu_fallback_ops == 0`) on `Device::Igpu`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_csr_spmm(
        &self,
        crow: TensorView<'_>,
        col: TensorView<'_>,
        values: TensorView<'_>,
        dense_b: TensorView<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(values.dtype)?;
        let out_shape = validate_csr_spmm(&crow, &col, &values, &dense_b, m, k, n)?;
        let total = out_shape.checked_numel()?;
        let nnz = values.shape.checked_numel()?;
        if total == 0 {
            let (cu_v, hit_v) = if m > 0 {
                self.validate_csr_spmm_igpu_indices(crow, col, m, k, nnz)?
            } else {
                (0, true)
            };
            return Ok((self.pool.alloc_zeroed(0)?, cu_v, hit_v));
        }
        let _ = to_u32(total, "csr_spmm total")?;

        let crow_is_i64 = index_is_i64(crow.dtype, "csr_spmm crow")?;
        let col_is_i64 = index_is_i64(col.dtype, "csr_spmm col")?;

        // `crow` always has length `m + 1 >= 1`, so `crow_mem` is guaranteed non-empty.
        let (crow_mem, crow_off, _ct) = self.ensure_contiguous_igpu(crow)?;
        let (col_mem, col_off, _colt) = if nnz > 0 {
            self.ensure_contiguous_igpu(col)?
        } else {
            (crow_mem, 0u32, None)
        };
        let (val_mem, val_off, _vt) = if nnz > 0 {
            self.ensure_contiguous_igpu(values)?
        } else {
            (crow_mem, 0u32, None)
        };

        let b_buf = require_igpu_buf(&dense_b)?;
        let elem_size = dense_b.dtype.byte_size();
        validate_view_bounds(
            dense_b.offset,
            dense_b.shape,
            dense_b.strides,
            elem_size,
            b_buf.len(),
        )?;
        let (b_mem, b_off, sb_r, sb_c) = if dense_b.shape.numel() > 0 {
            (
                require_raw_mem(b_buf)?,
                to_u32(dense_b.offset, "csr_spmm b_off")?,
                to_u32(dense_b.strides.as_slice()[0], "csr_spmm sb_r")?,
                to_u32(dense_b.strides.as_slice()[1], "csr_spmm sb_c")?,
            )
        } else {
            (crow_mem, 0u32, 0u32, 0u32)
        };

        let out = self
            .pool
            .alloc_uninit(checked_bytes(total, elem_size, "csr_spmm")?)?;
        let out_mem = require_raw_mem(&out)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let m_u32 = to_u32(m, "csr_spmm M")?;
        let k_u32 = to_u32(k, "csr_spmm K")?;
        let n_u32 = to_u32(n, "csr_spmm N")?;
        let nnz_u32 = to_u32(nnz, "csr_spmm nnz")?;

        let (cu, hit) = self.launch_cached_kernel(
            "csr_spmm_float",
            CSR_SPMM_SRC,
            &[total],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, crow_mem)?;
                ctx.set_arg_mem(kh, 1, col_mem)?;
                ctx.set_arg_mem(kh, 2, val_mem)?;
                ctx.set_arg_mem(kh, 3, b_mem)?;
                ctx.set_arg_mem(kh, 4, out_mem)?;
                ctx.set_arg_mem(kh, 5, err_mem)?;
                ctx.set_arg_u32(kh, 6, crow_off)?;
                ctx.set_arg_u32(kh, 7, col_off)?;
                ctx.set_arg_u32(kh, 8, val_off)?;
                ctx.set_arg_u32(kh, 9, b_off)?;
                ctx.set_arg_u32(kh, 10, sb_r)?;
                ctx.set_arg_u32(kh, 11, sb_c)?;
                ctx.set_arg_u32(kh, 12, m_u32)?;
                ctx.set_arg_u32(kh, 13, k_u32)?;
                ctx.set_arg_u32(kh, 14, n_u32)?;
                ctx.set_arg_u32(kh, 15, nnz_u32)?;
                ctx.set_arg_i32(kh, 16, crow_is_i64)?;
                ctx.set_arg_i32(kh, 17, col_is_i64)?;
                ctx.set_arg_i32(kh, 18, dtype_code)
            },
        )?;

        let flags = self.pool.read_u32_scalar(&err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "csr_spmm: invalid CSR crow_indices range (must satisfy 0 <= start <= end <= nnz={nnz})"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "csr_spmm: column index out of bounds for K={k}"
            )));
        }
        Ok((out, cu, hit))
    }
}
