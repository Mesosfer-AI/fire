//! Standalone HIPRTC ROCm C++ kernels for spatial backward passes and sliding-window ops:
//! Conv3d backward (input/weight/bias), ConvTranspose2d backward (input/weight),
//! im2col/unfold2d, col2im/fold2d + unfold1d backward, and adaptive 2D pooling backwards.

use fire_types::{DType, FireError, FireResult};

use crate::rocm::kernels::hip_dtype_header_str;

/// Maps Wave 13 floating-point [`DType`] (`F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, `F64`)
/// to the kernel dtype code (`0..=5`) shared across Wave 13 HIP C++ kernels.
#[inline]
pub fn wave13_float_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F8E4M3Fn => Ok(3),
        DType::F8E5M2 => Ok(4),
        DType::F64 => Ok(5),
        other => Err(FireError::DTypeMismatch(format!(
            "ROCm Wave 13 float kernel does not support dtype {other}"
        ))),
    }
}

/// Shared Wave 13 HIP device float helpers supporting `0=F32, 1=F16, 2=BF16, 3=F8E4M3Fn,
/// 4=F8E5M2, 5=F64` plus bit-exact NaN/Inf classification.
macro_rules! hip_wave13_float_helpers_str {
    () => {
        r#"
__device__ __forceinline__ unsigned long long fire_w13_f64_to_u64(double d) {
    union { unsigned long long i; double f; } x;
    x.f = d;
    return x.i;
}

__device__ __forceinline__ int fire_w13_isnan_f64(double d) {
    return (fire_w13_f64_to_u64(d) & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

__device__ __forceinline__ int fire_w13_isinf_f64(double d) {
    return (fire_w13_f64_to_u64(d) & 0x7FFFFFFFFFFFFFFFULL) == 0x7FF0000000000000ULL;
}

__device__ __forceinline__ float fire_w13_load_f32(
    const unsigned char* buf,
    unsigned long long idx,
    int dtype_code
) {
    if (dtype_code == 5) return (float)(((const double*)buf)[idx]);
    return fire_load_elem(buf, idx, dtype_code);
}

__device__ __forceinline__ void fire_w13_store_f32(
    unsigned char* buf,
    unsigned long long idx,
    int dtype_code,
    float val
) {
    if (dtype_code == 5) {
        ((double*)buf)[idx] = (double)val;
    } else {
        fire_store_elem(buf, idx, dtype_code, val);
    }
}

__device__ __forceinline__ double fire_w13_load_f64(
    const unsigned char* buf,
    unsigned long long idx,
    int dtype_code
) {
    if (dtype_code == 5) return ((const double*)buf)[idx];
    return (double)fire_load_elem(buf, idx, dtype_code);
}

__device__ __forceinline__ void fire_w13_store_f64(
    unsigned char* buf,
    unsigned long long idx,
    int dtype_code,
    double val
) {
    if (dtype_code == 5) {
        ((double*)buf)[idx] = val;
    } else {
        fire_store_elem(buf, idx, dtype_code, (float)val);
    }
}
"#
    };
}

pub(crate) use hip_wave13_float_helpers_str;

// 1. Conv3d Backward Input (`conv3d_bwd_input_kernel`)

/// 1. Gather-style race-free NCDHW 3D convolution backward with respect to input.
pub const HIP_WAVE13_CONV3D_BWD_INPUT_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv3d_bwd_input_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_offset,
    unsigned long long w_offset,
    unsigned int batch,
    unsigned int c_in,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int k_d,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int stride_d,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_d,
    unsigned int pad_h,
    unsigned int pad_w,
    unsigned int dil_d,
    unsigned int dil_h,
    unsigned int dil_w,
    unsigned int groups,
    int dtype_code
) {
    unsigned long long total = (unsigned long long)batch * c_in * d_in * h_in * w_in;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned int iw = (unsigned int)(gid % (unsigned long long)w_in);
    unsigned long long t = gid / (unsigned long long)w_in;
    unsigned int ih = (unsigned int)(t % (unsigned long long)h_in);
    t /= (unsigned long long)h_in;
    unsigned int id = (unsigned int)(t % (unsigned long long)d_in);
    t /= (unsigned long long)d_in;
    unsigned int ic = (unsigned int)(t % (unsigned long long)c_in);
    unsigned int n = (unsigned int)(t / (unsigned long long)c_in);

    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned int g = ic / c_in_g;
    unsigned int icl = ic - g * c_in_g;

    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long dhw_out = (unsigned long long)d_out * hw_out;
    unsigned long long k_hw = (unsigned long long)k_h * k_w;
    unsigned long long k_dhw = (unsigned long long)k_d * k_hw;

    double acc = 0.0;
    for (unsigned int ocl = 0u; ocl < c_out_g; ++ocl) {
        unsigned int oc = g * c_out_g + ocl;
        unsigned long long go_base = go_offset + ((unsigned long long)n * c_out + oc) * dhw_out;
        unsigned long long w_base = w_offset + ((unsigned long long)oc * c_in_g + icl) * k_dhw;
        for (unsigned int tkd = 0u; tkd < k_d; ++tkd) {
            long long num_d = (long long)id + (long long)pad_d - (long long)tkd * (long long)dil_d;
            if (num_d < 0LL || (num_d % (long long)stride_d) != 0LL) continue;
            unsigned int od = (unsigned int)(num_d / (long long)stride_d);
            if (od >= d_out) continue;
            unsigned long long go_d = go_base + (unsigned long long)od * hw_out;
            unsigned long long w_d = w_base + (unsigned long long)tkd * k_hw;
            for (unsigned int tkh = 0u; tkh < k_h; ++tkh) {
                long long num_h = (long long)ih + (long long)pad_h - (long long)tkh * (long long)dil_h;
                if (num_h < 0LL || (num_h % (long long)stride_h) != 0LL) continue;
                unsigned int oh = (unsigned int)(num_h / (long long)stride_h);
                if (oh >= h_out) continue;
                unsigned long long go_h = go_d + (unsigned long long)oh * w_out;
                unsigned long long w_h = w_d + (unsigned long long)tkh * k_w;
                for (unsigned int tkw = 0u; tkw < k_w; ++tkw) {
                    long long num_w = (long long)iw + (long long)pad_w - (long long)tkw * (long long)dil_w;
                    if (num_w < 0LL || (num_w % (long long)stride_w) != 0LL) continue;
                    unsigned int ow = (unsigned int)(num_w / (long long)stride_w);
                    if (ow >= w_out) continue;
                    double gv = fire_w13_load_f64(grad_out, go_h + ow, dtype_code);
                    double wv = fire_w13_load_f64(weight, w_h + tkw, dtype_code);
                    acc += gv * wv;
                }
            }
        }
    }
    fire_w13_store_f64(grad_x, gid, dtype_code, acc);
}
"#
);

// 2. Conv3d Backward Weight (`conv3d_bwd_weight_kernel`)

/// 2. Gather-style race-free NCDHW 3D convolution backward with respect to weight.
pub const HIP_WAVE13_CONV3D_BWD_WEIGHT_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv3d_bwd_weight_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_w,
    unsigned long long go_offset,
    unsigned long long x_offset,
    unsigned int batch,
    unsigned int c_in,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int k_d,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int stride_d,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_d,
    unsigned int pad_h,
    unsigned int pad_w,
    unsigned int dil_d,
    unsigned int dil_h,
    unsigned int dil_w,
    unsigned int groups,
    int dtype_code
) {
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long total = (unsigned long long)c_out * c_in_g * k_d * k_h * k_w;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned int tkw = (unsigned int)(gid % (unsigned long long)k_w);
    unsigned long long t = gid / (unsigned long long)k_w;
    unsigned int tkh = (unsigned int)(t % (unsigned long long)k_h);
    t /= (unsigned long long)k_h;
    unsigned int tkd = (unsigned int)(t % (unsigned long long)k_d);
    t /= (unsigned long long)k_d;
    unsigned int icl = (unsigned int)(t % (unsigned long long)c_in_g);
    unsigned int oc = (unsigned int)(t / (unsigned long long)c_in_g);

    unsigned int g = oc / c_out_g;
    unsigned int ic = g * c_in_g + icl;

    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long dhw_in = (unsigned long long)d_in * hw_in;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long dhw_out = (unsigned long long)d_out * hw_out;

    double acc = 0.0;
    for (unsigned int n = 0u; n < batch; ++n) {
        unsigned long long go_nc = go_offset + ((unsigned long long)n * c_out + oc) * dhw_out;
        unsigned long long x_nc = x_offset + ((unsigned long long)n * c_in + ic) * dhw_in;
        for (unsigned int od = 0u; od < d_out; ++od) {
            long long id = (long long)od * (long long)stride_d + (long long)tkd * (long long)dil_d - (long long)pad_d;
            if (id < 0LL || id >= (long long)d_in) continue;
            unsigned long long go_d = go_nc + (unsigned long long)od * hw_out;
            unsigned long long x_d = x_nc + (unsigned long long)id * hw_in;
            for (unsigned int oh = 0u; oh < h_out; ++oh) {
                long long ih = (long long)oh * (long long)stride_h + (long long)tkh * (long long)dil_h - (long long)pad_h;
                if (ih < 0LL || ih >= (long long)h_in) continue;
                unsigned long long go_h = go_d + (unsigned long long)oh * w_out;
                unsigned long long x_h = x_d + (unsigned long long)ih * w_in;
                for (unsigned int ow = 0u; ow < w_out; ++ow) {
                    long long iw = (long long)ow * (long long)stride_w + (long long)tkw * (long long)dil_w - (long long)pad_w;
                    if (iw < 0LL || iw >= (long long)w_in) continue;
                    double gv = fire_w13_load_f64(grad_out, go_h + ow, dtype_code);
                    double xv = fire_w13_load_f64(x, x_h + (unsigned long long)iw, dtype_code);
                    acc += gv * xv;
                }
            }
        }
    }
    fire_w13_store_f64(grad_w, gid, dtype_code, acc);
}
"#
);

// 3. Conv3d / ConvTranspose2d Backward Bias (`conv3d_bwd_bias_kernel`)

/// 3. Per-channel spatial-and-batch reduction computing `grad_bias` for Conv3d and ConvTranspose2d.
pub const HIP_WAVE13_CONV3D_BWD_BIAS_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv3d_bwd_bias_kernel(
    const unsigned char* __restrict__ grad_out,
    unsigned char* __restrict__ grad_bias,
    unsigned long long go_offset,
    unsigned int batch,
    unsigned int c_out,
    unsigned long long spatial,
    int dtype_code
) {
    unsigned int oc = (unsigned int)((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x);
    if (oc >= c_out) return;

    double acc = 0.0;
    for (unsigned int n = 0u; n < batch; ++n) {
        unsigned long long base = go_offset + ((unsigned long long)n * c_out + oc) * spatial;
        for (unsigned long long s = 0ULL; s < spatial; ++s) {
            acc += fire_w13_load_f64(grad_out, base + s, dtype_code);
        }
    }
    fire_w13_store_f64(grad_bias, (unsigned long long)oc, dtype_code, acc);
}
"#
);

// 4. ConvTranspose2d Backward Input (`conv_transpose2d_bwd_input_kernel`)

/// 4. Gather-style race-free NCHW 2D transposed convolution backward with respect to input.
pub const HIP_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv_transpose2d_bwd_input_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_offset,
    unsigned long long w_offset,
    unsigned int batch,
    unsigned int c_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_h,
    unsigned int pad_w,
    unsigned int dil_h,
    unsigned int dil_w,
    unsigned int groups,
    int dtype_code
) {
    unsigned long long total = (unsigned long long)batch * c_in * h_in * w_in;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned int iw = (unsigned int)(gid % (unsigned long long)w_in);
    unsigned long long t = gid / (unsigned long long)w_in;
    unsigned int ih = (unsigned int)(t % (unsigned long long)h_in);
    t /= (unsigned long long)h_in;
    unsigned int ic = (unsigned int)(t % (unsigned long long)c_in);
    unsigned int n = (unsigned int)(t / (unsigned long long)c_in);

    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned int g = ic / c_in_g;

    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long k_hw = (unsigned long long)k_h * k_w;

    double acc = 0.0;
    for (unsigned int ocl = 0u; ocl < c_out_g; ++ocl) {
        unsigned int oc = g * c_out_g + ocl;
        unsigned long long go_c = go_offset + ((unsigned long long)n * c_out + oc) * hw_out;
        unsigned long long w_c = w_offset + ((unsigned long long)ic * c_out_g + ocl) * k_hw;
        for (unsigned int tkh = 0u; tkh < k_h; ++tkh) {
            long long oh = (long long)ih * (long long)stride_h + (long long)tkh * (long long)dil_h - (long long)pad_h;
            if (oh < 0LL || oh >= (long long)h_out) continue;
            unsigned long long go_h = go_c + (unsigned long long)oh * w_out;
            unsigned long long w_h = w_c + (unsigned long long)tkh * k_w;
            for (unsigned int tkw = 0u; tkw < k_w; ++tkw) {
                long long ow = (long long)iw * (long long)stride_w + (long long)tkw * (long long)dil_w - (long long)pad_w;
                if (ow < 0LL || ow >= (long long)w_out) continue;
                double gv = fire_w13_load_f64(grad_out, go_h + (unsigned long long)ow, dtype_code);
                double wv = fire_w13_load_f64(weight, w_h + tkw, dtype_code);
                acc += gv * wv;
            }
        }
    }
    fire_w13_store_f64(grad_x, gid, dtype_code, acc);
}
"#
);

// 5. ConvTranspose2d Backward Weight (`conv_transpose2d_bwd_weight_kernel`)

/// 5. Gather-style race-free NCHW 2D transposed convolution backward with respect to weight.
pub const HIP_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv_transpose2d_bwd_weight_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_w,
    unsigned long long go_offset,
    unsigned long long x_offset,
    unsigned int batch,
    unsigned int c_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_h,
    unsigned int pad_w,
    unsigned int dil_h,
    unsigned int dil_w,
    unsigned int groups,
    int dtype_code
) {
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long total = (unsigned long long)c_in * c_out_g * k_h * k_w;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned int tkw = (unsigned int)(gid % (unsigned long long)k_w);
    unsigned long long t = gid / (unsigned long long)k_w;
    unsigned int tkh = (unsigned int)(t % (unsigned long long)k_h);
    t /= (unsigned long long)k_h;
    unsigned int ocl = (unsigned int)(t % (unsigned long long)c_out_g);
    unsigned int ic = (unsigned int)(t / (unsigned long long)c_out_g);

    unsigned int g = ic / c_in_g;
    unsigned int oc = g * c_out_g + ocl;

    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;

    double acc = 0.0;
    for (unsigned int n = 0u; n < batch; ++n) {
        unsigned long long go_c = go_offset + ((unsigned long long)n * c_out + oc) * hw_out;
        unsigned long long x_c = x_offset + ((unsigned long long)n * c_in + ic) * hw_in;
        for (unsigned int ih = 0u; ih < h_in; ++ih) {
            long long oh = (long long)ih * (long long)stride_h + (long long)tkh * (long long)dil_h - (long long)pad_h;
            if (oh < 0LL || oh >= (long long)h_out) continue;
            unsigned long long go_h = go_c + (unsigned long long)oh * w_out;
            unsigned long long x_h = x_c + (unsigned long long)ih * w_in;
            for (unsigned int iw = 0u; iw < w_in; ++iw) {
                long long ow = (long long)iw * (long long)stride_w + (long long)tkw * (long long)dil_w - (long long)pad_w;
                if (ow < 0LL || ow >= (long long)w_out) continue;
                double gv = fire_w13_load_f64(grad_out, go_h + (unsigned long long)ow, dtype_code);
                double xv = fire_w13_load_f64(x, x_h + iw, dtype_code);
                acc += gv * xv;
            }
        }
    }
    fire_w13_store_f64(grad_w, gid, dtype_code, acc);
}
"#
);

// 6. Im2Col Unfold2D (`im2col_unfold2d_kernel`)

/// 6. 2D sliding-window extraction (`F.unfold` / `im2col`) over `[N, C, H, W] -> [N, C*kH*kW, L]`.
pub const HIP_WAVE13_IM2COL_UNFOLD2D_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void im2col_unfold2d_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned int batch,
    unsigned int channels,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_h,
    unsigned int pad_w,
    unsigned int dil_h,
    unsigned int dil_w,
    int dtype_code
) {
    unsigned long long col_ch = (unsigned long long)channels * k_h * k_w;
    unsigned long long l_len = (unsigned long long)h_out * w_out;
    unsigned long long total = (unsigned long long)batch * col_ch * l_len;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned long long col_pos = gid % l_len;
    unsigned long long t = gid / l_len;
    unsigned long long col_row = t % col_ch;
    unsigned long long n = t / col_ch;

    unsigned int ow = (unsigned int)(col_pos % (unsigned long long)w_out);
    unsigned int oh = (unsigned int)(col_pos / (unsigned long long)w_out);
    unsigned int tkw = (unsigned int)(col_row % (unsigned long long)k_w);
    unsigned long long r = col_row / (unsigned long long)k_w;
    unsigned int tkh = (unsigned int)(r % (unsigned long long)k_h);
    unsigned int ch = (unsigned int)(r / (unsigned long long)k_h);

    long long ih = (long long)oh * (long long)stride_h + (long long)tkh * (long long)dil_h - (long long)pad_h;
    long long iw = (long long)ow * (long long)stride_w + (long long)tkw * (long long)dil_w - (long long)pad_w;
    double val = 0.0;
    if (ih >= 0LL && ih < (long long)h_in && iw >= 0LL && iw < (long long)w_in) {
        unsigned long long x_idx = x_offset
            + ((n * (unsigned long long)channels + (unsigned long long)ch) * (unsigned long long)h_in + (unsigned long long)ih) * (unsigned long long)w_in
            + (unsigned long long)iw;
        val = fire_w13_load_f64(x, x_idx, dtype_code);
    }
    fire_w13_store_f64(out, gid, dtype_code, val);
}
"#
);

// 7. Col2Im Fold2D (`col2im_fold2d_kernel`) + Bundled `unfold1d_view_bwd_kernel`

/// 7. Gather-style race-free 2D sliding-window accumulation (`F.fold` / `col2im`) plus bundled
///    1D `Tensor.unfold(dim, size, step)` backward (`unfold1d_view_bwd_kernel`).
pub const HIP_WAVE13_COL2IM_FOLD2D_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void col2im_fold2d_kernel(
    const unsigned char* __restrict__ col,
    unsigned char* __restrict__ out,
    unsigned long long col_offset,
    unsigned int batch,
    unsigned int channels,
    unsigned int h_out_img,
    unsigned int w_out_img,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int h_blocks,
    unsigned int w_blocks,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_h,
    unsigned int pad_w,
    unsigned int dil_h,
    unsigned int dil_w,
    int dtype_code
) {
    unsigned long long total = (unsigned long long)batch * channels * h_out_img * w_out_img;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned int iw = (unsigned int)(gid % (unsigned long long)w_out_img);
    unsigned long long t = gid / (unsigned long long)w_out_img;
    unsigned int ih = (unsigned int)(t % (unsigned long long)h_out_img);
    t /= (unsigned long long)h_out_img;
    unsigned int ch = (unsigned int)(t % (unsigned long long)channels);
    unsigned int n = (unsigned int)(t / (unsigned long long)channels);

    unsigned long long col_ch = (unsigned long long)channels * k_h * k_w;
    unsigned long long l_len = (unsigned long long)h_blocks * w_blocks;
    unsigned long long col_n = col_offset + (unsigned long long)n * col_ch * l_len;

    double acc = 0.0;
    for (unsigned int tkh = 0u; tkh < k_h; ++tkh) {
        long long num_h = (long long)ih + (long long)pad_h - (long long)tkh * (long long)dil_h;
        if (num_h < 0LL || (num_h % (long long)stride_h) != 0LL) continue;
        unsigned int oh = (unsigned int)(num_h / (long long)stride_h);
        if (oh >= h_blocks) continue;
        for (unsigned int tkw = 0u; tkw < k_w; ++tkw) {
            long long num_w = (long long)iw + (long long)pad_w - (long long)tkw * (long long)dil_w;
            if (num_w < 0LL || (num_w % (long long)stride_w) != 0LL) continue;
            unsigned int ow = (unsigned int)(num_w / (long long)stride_w);
            if (ow >= w_blocks) continue;
            unsigned long long row = (((unsigned long long)ch * k_h + tkh) * k_w + tkw) * l_len;
            unsigned long long pos = (unsigned long long)oh * w_blocks + ow;
            acc += fire_w13_load_f64(col, col_n + row + pos, dtype_code);
        }
    }
    fire_w13_store_f64(out, gid, dtype_code, acc);
}

extern "C" __global__ void unfold1d_view_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_offset,
    unsigned long long outer,
    unsigned long long dim_len,
    unsigned long long inner,
    unsigned long long num_windows,
    unsigned long long win_size,
    unsigned long long step,
    int dtype_code
) {
    unsigned long long total = outer * dim_len * inner;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned long long inn = gid % inner;
    unsigned long long t = gid / inner;
    unsigned long long pos = t % dim_len;
    unsigned long long o = t / dim_len;

    unsigned long long w_start = (pos >= win_size) ? ((pos - win_size) / step + 1ULL) : 0ULL;
    unsigned long long w_end = pos / step + 1ULL;
    if (w_end > num_windows) w_end = num_windows;

    if (dtype_code == 6 || dtype_code == 7) {
        double acc_re = 0.0;
        double acc_im = 0.0;
        for (unsigned long long w = w_start; w < w_end; ++w) {
            unsigned long long k = pos - w * step;
            if (k < win_size) {
                unsigned long long go_idx = go_offset + ((o * num_windows + w) * inner + inn) * win_size + k;
                if (dtype_code == 6) {
                    const float* fp = (const float*)grad_out;
                    acc_re += (double)fp[go_idx * 2ULL];
                    acc_im += (double)fp[go_idx * 2ULL + 1ULL];
                } else {
                    const double* dp = (const double*)grad_out;
                    acc_re += dp[go_idx * 2ULL];
                    acc_im += dp[go_idx * 2ULL + 1ULL];
                }
            }
        }
        if (dtype_code == 6) {
            float* outp = (float*)grad_x;
            outp[gid * 2ULL] = (float)acc_re;
            outp[gid * 2ULL + 1ULL] = (float)acc_im;
        } else {
            double* outp = (double*)grad_x;
            outp[gid * 2ULL] = acc_re;
            outp[gid * 2ULL + 1ULL] = acc_im;
        }
        return;
    }

    double acc = 0.0;
    for (unsigned long long w = w_start; w < w_end; ++w) {
        unsigned long long k = pos - w * step;
        if (k < win_size) {
            unsigned long long go_idx = go_offset + ((o * num_windows + w) * inner + inn) * win_size + k;
            acc += fire_w13_load_f64(grad_out, go_idx, dtype_code);
        }
    }
    fire_w13_store_f64(grad_x, gid, dtype_code, acc);
}
"#
);

// 8. Adaptive Avg Pool 2D Backward (`adaptive_avg_pool2d_bwd_kernel`)

/// 8. Gather-style race-free 2D adaptive average pooling backward (`[planes, H_out, W_out] -> [planes, H, W]`).
pub const HIP_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
__device__ __forceinline__ unsigned long long fire_w13_adapt_start(
    unsigned long long idx,
    unsigned long long in_sz,
    unsigned long long out_sz
) {
    return (idx * in_sz) / out_sz;
}

__device__ __forceinline__ unsigned long long fire_w13_adapt_end(
    unsigned long long idx,
    unsigned long long in_sz,
    unsigned long long out_sz
) {
    return ((idx + 1ULL) * in_sz + out_sz - 1ULL) / out_sz;
}

extern "C" __global__ void adaptive_avg_pool2d_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_offset,
    unsigned long long planes,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long h_out,
    unsigned long long w_out,
    int dtype_code
) {
    unsigned long long hw_in = h_in * w_in;
    unsigned long long total = planes * hw_in;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned long long p = gid / hw_in;
    unsigned long long rem = gid % hw_in;
    unsigned long long ih = rem / w_in;
    unsigned long long iw = rem % w_in;

    unsigned long long oh_begin = (ih * h_out) / h_in;
    unsigned long long oh_end = ((ih + 1ULL) * h_out + h_in - 1ULL) / h_in;
    if (oh_end > h_out) oh_end = h_out;
    unsigned long long ow_begin = (iw * w_out) / w_in;
    unsigned long long ow_end = ((iw + 1ULL) * w_out + w_in - 1ULL) / w_in;
    if (ow_end > w_out) ow_end = w_out;

    unsigned long long go_p = go_offset + p * h_out * w_out;
    double acc = 0.0;
    for (unsigned long long oh = oh_begin; oh < oh_end; ++oh) {
        unsigned long long ih0 = fire_w13_adapt_start(oh, h_in, h_out);
        unsigned long long ih1 = fire_w13_adapt_end(oh, h_in, h_out);
        if (ih < ih0 || ih >= ih1) continue;
        unsigned long long kh_span = ih1 - ih0;
        for (unsigned long long ow = ow_begin; ow < ow_end; ++ow) {
            unsigned long long iw0 = fire_w13_adapt_start(ow, w_in, w_out);
            unsigned long long iw1 = fire_w13_adapt_end(ow, w_in, w_out);
            if (iw < iw0 || iw >= iw1) continue;
            double denom = (double)(kh_span * (iw1 - iw0));
            double gv = fire_w13_load_f64(grad_out, go_p + oh * w_out + ow, dtype_code);
            acc += gv / denom;
        }
    }
    fire_w13_store_f64(grad_x, gid, dtype_code, acc);
}
"#
);

// 9. Adaptive Max Pool 2D Backward (`adaptive_max_pool2d_bwd_kernel`)

/// 9. Atomic-free gather-by-input-pixel 2D adaptive max pooling backward with FP64 accumulation
///    and bounds-checked `I32` index validation via `err_flag`.
pub const HIP_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void adaptive_max_pool2d_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    const int* __restrict__ indices,
    unsigned char* __restrict__ grad_x,
    unsigned int* __restrict__ err_flag,
    unsigned long long go_offset,
    unsigned long long idx_offset,
    unsigned long long planes,
    unsigned long long in_plane,
    unsigned long long out_plane,
    int dtype_code
) {
    unsigned long long total = planes * in_plane;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long p = gid / in_plane;
        unsigned long long in_pos = gid - p * in_plane;
        unsigned long long o_base = p * out_plane;
        double acc = 0.0;

        for (unsigned long long o = 0ULL; o < out_plane; ++o) {
            int idx = indices[idx_offset + o_base + o];
            if (in_pos == 0ULL && (idx < 0 || (unsigned long long)idx >= in_plane)) {
                atomicOr(err_flag, 1u);
            }
            if ((long long)idx == (long long)in_pos) {
                acc += fire_w13_load_f64(grad_out, go_offset + o_base + o, dtype_code);
            }
        }
        fire_w13_store_f64(grad_x, gid, dtype_code, acc);
    }
}
"#
);
