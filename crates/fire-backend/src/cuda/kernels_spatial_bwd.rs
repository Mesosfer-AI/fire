//! Spatial backward (`conv3d`, `conv_transpose2d`, `adaptive_avg_pool2d`, `adaptive_max_pool2d`)
//! and 2D `im2col` / `col2im` standalone NVRTC CUDA C++ kernels.

use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_moe_dtype17::cuda_wave13_float_helpers_str;

// 1. 3D Convolution Backward Input (`conv3d_bwd_input_kernel`)

/// Standalone NVRTC CUDA kernel for 3D convolution input gradient `dx` supporting
/// arbitrary strides, padding, dilation, groups, and `F32/F16/BF16/FP8/F64` (atomic-free).
pub const CUDA_WAVE13_CONV3D_BWD_INPUT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv3d_bwd_input_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long w_off,
    unsigned int n_batch,
    unsigned int c_in,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int kd,
    unsigned int kh,
    unsigned int kw,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int sd,
    unsigned int sh,
    unsigned int sw,
    unsigned int pd,
    unsigned int ph,
    unsigned int pw,
    unsigned int dd,
    unsigned int dh,
    unsigned int dw,
    unsigned int groups,
    int dtype_code
) {
    unsigned long long total = (unsigned long long)n_batch * c_in * d_in * h_in * w_in;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long dhw_out = (unsigned long long)d_out * hw_out;
    unsigned long long k_hw = (unsigned long long)kh * kw;
    unsigned long long k_dhw = (unsigned long long)kd * k_hw;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int iw = (unsigned int)(tmp % w_in); tmp /= w_in;
        unsigned int ih = (unsigned int)(tmp % h_in); tmp /= h_in;
        unsigned int id = (unsigned int)(tmp % d_in); tmp /= d_in;
        unsigned int ic = (unsigned int)(tmp % c_in); tmp /= c_in;
        unsigned int batch = (unsigned int)tmp;

        unsigned int g = ic / c_in_g;
        unsigned int icl = ic - g * c_in_g;
        unsigned long long o_n = (unsigned long long)batch * c_out * dhw_out;
        double acc = 0.0;

        for (unsigned int ocl = 0u; ocl < c_out_g; ++ocl) {
            unsigned int oc = g * c_out_g + ocl;
            unsigned long long o_c = o_n + (unsigned long long)oc * dhw_out;
            unsigned long long w_c = ((unsigned long long)oc * c_in_g + icl) * k_dhw;
            for (unsigned int tkd = 0u; tkd < kd; ++tkd) {
                long long num_d = (long long)id + (long long)pd - (long long)(tkd * dd);
                if (num_d < 0LL || (num_d % (long long)sd) != 0LL) continue;
                unsigned long long od = (unsigned long long)(num_d / (long long)sd);
                if (od >= (unsigned long long)d_out) continue;
                unsigned long long o_d = o_c + od * hw_out;
                unsigned long long w_d = w_c + (unsigned long long)tkd * k_hw;
                for (unsigned int tkh = 0u; tkh < kh; ++tkh) {
                    long long num_h = (long long)ih + (long long)ph - (long long)(tkh * dh);
                    if (num_h < 0LL || (num_h % (long long)sh) != 0LL) continue;
                    unsigned long long oh = (unsigned long long)(num_h / (long long)sh);
                    if (oh >= (unsigned long long)h_out) continue;
                    unsigned long long o_h = o_d + oh * w_out;
                    unsigned long long w_h = w_d + (unsigned long long)tkh * kw;
                    for (unsigned int tkw = 0u; tkw < kw; ++tkw) {
                        long long num_w = (long long)iw + (long long)pw - (long long)(tkw * dw);
                        if (num_w < 0LL || (num_w % (long long)sw) != 0LL) continue;
                        unsigned long long ow = (unsigned long long)(num_w / (long long)sw);
                        if (ow >= (unsigned long long)w_out) continue;
                        double gv = fire_w13_load_f64(grad_out, go_off + o_h + ow, dtype_code);
                        double wv = fire_w13_load_f64(weight, w_off + w_h + tkw, dtype_code);
                        acc += gv * wv;
                    }
                }
            }
        }
        fire_w13_store_f64(grad_x, gid, dtype_code, acc);
    }
}
"#
);

// 2. 3D Convolution Backward Weight (`conv3d_bwd_weight_kernel`)

/// Standalone NVRTC CUDA kernel for 3D convolution weight gradient `dw` (atomic-free).
pub const CUDA_WAVE13_CONV3D_BWD_WEIGHT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv3d_bwd_weight_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_w,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned int n_batch,
    unsigned int c_in,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int kd,
    unsigned int kh,
    unsigned int kw,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int sd,
    unsigned int sh,
    unsigned int sw,
    unsigned int pd,
    unsigned int ph,
    unsigned int pw,
    unsigned int dd,
    unsigned int dh,
    unsigned int dw,
    unsigned int groups,
    int dtype_code
) {
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long total = (unsigned long long)c_out * c_in_g * kd * kh * kw;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long dhw_in = (unsigned long long)d_in * hw_in;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long dhw_out = (unsigned long long)d_out * hw_out;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int tkw = (unsigned int)(tmp % kw); tmp /= kw;
        unsigned int tkh = (unsigned int)(tmp % kh); tmp /= kh;
        unsigned int tkd = (unsigned int)(tmp % kd); tmp /= kd;
        unsigned int icl = (unsigned int)(tmp % c_in_g); tmp /= c_in_g;
        unsigned int oc = (unsigned int)tmp;

        unsigned int g = oc / c_out_g;
        unsigned int ic = g * c_in_g + icl;
        double acc = 0.0;

        for (unsigned int batch = 0u; batch < n_batch; ++batch) {
            unsigned long long o_c = ((unsigned long long)batch * c_out + oc) * dhw_out;
            unsigned long long x_c = ((unsigned long long)batch * c_in + ic) * dhw_in;
            for (unsigned int od = 0u; od < d_out; ++od) {
                long long id = (long long)(od * sd + tkd * dd) - (long long)pd;
                if (id < 0LL || id >= (long long)d_in) continue;
                unsigned long long o_d = o_c + (unsigned long long)od * hw_out;
                unsigned long long x_d = x_c + (unsigned long long)id * hw_in;
                for (unsigned int oh = 0u; oh < h_out; ++oh) {
                    long long ih = (long long)(oh * sh + tkh * dh) - (long long)ph;
                    if (ih < 0LL || ih >= (long long)h_in) continue;
                    unsigned long long o_h = o_d + (unsigned long long)oh * w_out;
                    unsigned long long x_h = x_d + (unsigned long long)ih * w_in;
                    for (unsigned int ow = 0u; ow < w_out; ++ow) {
                        long long iw = (long long)(ow * sw + tkw * dw) - (long long)pw;
                        if (iw < 0LL || iw >= (long long)w_in) continue;
                        double gv = fire_w13_load_f64(grad_out, go_off + o_h + ow, dtype_code);
                        double xv = fire_w13_load_f64(x, x_off + x_h + (unsigned long long)iw, dtype_code);
                        acc += gv * xv;
                    }
                }
            }
        }
        fire_w13_store_f64(grad_w, gid, dtype_code, acc);
    }
}
"#
);

// 3. Convolution Backward Bias (`conv3d_bwd_bias_kernel`)

/// Standalone NVRTC CUDA kernel for 3D/2D convolution bias gradient `db[c_out]`
/// reducing over `(N, spatial)` without atomics.
pub const CUDA_WAVE13_CONV3D_BWD_BIAS_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv3d_bwd_bias_kernel(
    const unsigned char* __restrict__ grad_out,
    unsigned char* __restrict__ grad_b,
    unsigned long long go_off,
    unsigned int n_batch,
    unsigned int c_out,
    unsigned long long spatial_out,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long oc = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         oc < (unsigned long long)c_out;
         oc += step) {
        double acc = 0.0;
        for (unsigned int batch = 0u; batch < n_batch; ++batch) {
            unsigned long long base = ((unsigned long long)batch * c_out + oc) * spatial_out;
            for (unsigned long long s = 0ULL; s < spatial_out; ++s) {
                acc += fire_w13_load_f64(grad_out, go_off + base + s, dtype_code);
            }
        }
        fire_w13_store_f64(grad_b, oc, dtype_code, acc);
    }
}
"#
);

// 4. 2D Transposed Convolution Backward Input (`conv_transpose2d_bwd_input_kernel`)

/// Standalone NVRTC CUDA kernel for 2D transposed convolution input gradient `dx` (atomic-free).
pub const CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv_transpose2d_bwd_input_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long w_off,
    unsigned int n_batch,
    unsigned int c_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int kh,
    unsigned int kw,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int sh,
    unsigned int sw,
    unsigned int ph,
    unsigned int pw,
    unsigned int dh,
    unsigned int dw,
    unsigned int groups,
    int dtype_code
) {
    unsigned long long total = (unsigned long long)n_batch * c_in * h_in * w_in;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long k_hw = (unsigned long long)kh * kw;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int iw = (unsigned int)(tmp % w_in); tmp /= w_in;
        unsigned int ih = (unsigned int)(tmp % h_in); tmp /= h_in;
        unsigned int ic = (unsigned int)(tmp % c_in); tmp /= c_in;
        unsigned int batch = (unsigned int)tmp;

        unsigned int g = ic / c_in_g;
        unsigned long long o_n = (unsigned long long)batch * c_out * hw_out;
        unsigned long long w_ic = (unsigned long long)ic * c_out_g * k_hw;
        double acc = 0.0;

        for (unsigned int ocl = 0u; ocl < c_out_g; ++ocl) {
            unsigned int oc = g * c_out_g + ocl;
            unsigned long long o_c = o_n + (unsigned long long)oc * hw_out;
            unsigned long long w_c = w_ic + (unsigned long long)ocl * k_hw;
            for (unsigned int tkh = 0u; tkh < kh; ++tkh) {
                long long oh = (long long)(ih * sh + tkh * dh) - (long long)ph;
                if (oh < 0LL || oh >= (long long)h_out) continue;
                unsigned long long o_h = o_c + (unsigned long long)oh * w_out;
                unsigned long long w_h = w_c + (unsigned long long)tkh * kw;
                for (unsigned int tkw = 0u; tkw < kw; ++tkw) {
                    long long ow = (long long)(iw * sw + tkw * dw) - (long long)pw;
                    if (ow < 0LL || ow >= (long long)w_out) continue;
                    double gv = fire_w13_load_f64(grad_out, go_off + o_h + (unsigned long long)ow, dtype_code);
                    double wv = fire_w13_load_f64(weight, w_off + w_h + tkw, dtype_code);
                    acc += gv * wv;
                }
            }
        }
        fire_w13_store_f64(grad_x, gid, dtype_code, acc);
    }
}
"#
);

// 5. 2D Transposed Convolution Backward Weight (`conv_transpose2d_bwd_weight_kernel`)

/// Standalone NVRTC CUDA kernel for 2D transposed convolution weight gradient `dw` (atomic-free).
pub const CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void conv_transpose2d_bwd_weight_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_w,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned int n_batch,
    unsigned int c_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int kh,
    unsigned int kw,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int sh,
    unsigned int sw,
    unsigned int ph,
    unsigned int pw,
    unsigned int dh,
    unsigned int dw,
    unsigned int groups,
    int dtype_code
) {
    unsigned int c_in_g = c_in / groups;
    unsigned int c_out_g = c_out / groups;
    unsigned long long total = (unsigned long long)c_in * c_out_g * kh * kw;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int tkw = (unsigned int)(tmp % kw); tmp /= kw;
        unsigned int tkh = (unsigned int)(tmp % kh); tmp /= kh;
        unsigned int ocl = (unsigned int)(tmp % c_out_g); tmp /= c_out_g;
        unsigned int ic = (unsigned int)tmp;

        unsigned int g = ic / c_in_g;
        unsigned int oc = g * c_out_g + ocl;
        double acc = 0.0;

        for (unsigned int batch = 0u; batch < n_batch; ++batch) {
            unsigned long long o_c = ((unsigned long long)batch * c_out + oc) * hw_out;
            unsigned long long x_c = ((unsigned long long)batch * c_in + ic) * hw_in;
            for (unsigned int ih = 0u; ih < h_in; ++ih) {
                long long oh = (long long)(ih * sh + tkh * dh) - (long long)ph;
                if (oh < 0LL || oh >= (long long)h_out) continue;
                unsigned long long o_h = o_c + (unsigned long long)oh * w_out;
                unsigned long long x_h = x_c + (unsigned long long)ih * w_in;
                for (unsigned int iw = 0u; iw < w_in; ++iw) {
                    long long ow = (long long)(iw * sw + tkw * dw) - (long long)pw;
                    if (ow < 0LL || ow >= (long long)w_out) continue;
                    double gv = fire_w13_load_f64(grad_out, go_off + o_h + (unsigned long long)ow, dtype_code);
                    double xv = fire_w13_load_f64(x, x_off + x_h + iw, dtype_code);
                    acc += gv * xv;
                }
            }
        }
        fire_w13_store_f64(grad_w, gid, dtype_code, acc);
    }
}
"#
);

// 6. 2D Sliding-Window Unfold / im2col (`im2col_unfold2d_kernel`)

/// Standalone NVRTC CUDA kernel for 2D `F.unfold` / `im2col`.
pub const CUDA_WAVE13_IM2COL_UNFOLD2D_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void im2col_unfold2d_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned int n_batch,
    unsigned int channels,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int kh,
    unsigned int kw,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int sh,
    unsigned int sw,
    unsigned int ph,
    unsigned int pw,
    unsigned int dh,
    unsigned int dw,
    int dtype_code
) {
    unsigned long long l_len = (unsigned long long)h_out * w_out;
    unsigned long long col_ch = (unsigned long long)channels * kh * kw;
    unsigned long long total = (unsigned long long)n_batch * col_ch * l_len;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned long long l_idx = tmp % l_len; tmp /= l_len;
        unsigned long long col_idx = tmp % col_ch; tmp /= col_ch;
        unsigned int batch = (unsigned int)tmp;

        unsigned int ow = (unsigned int)(l_idx % w_out);
        unsigned int oh = (unsigned int)(l_idx / w_out);
        unsigned int tkw = (unsigned int)(col_idx % kw);
        unsigned long long ctmp = col_idx / kw;
        unsigned int tkh = (unsigned int)(ctmp % kh);
        unsigned int ch = (unsigned int)(ctmp / kh);

        long long ih = (long long)(oh * sh + tkh * dh) - (long long)ph;
        long long iw = (long long)(ow * sw + tkw * dw) - (long long)pw;

        double val = 0.0;
        if (ih >= 0LL && ih < (long long)h_in && iw >= 0LL && iw < (long long)w_in) {
            unsigned long long src_idx =
                ((unsigned long long)batch * channels + ch) * hw_in
                + (unsigned long long)ih * w_in
                + (unsigned long long)iw;
            val = fire_w13_load_f64(x, x_off + src_idx, dtype_code);
        }
        fire_w13_store_f64(out, gid, dtype_code, val);
    }
}
"#
);

// 7. 2D Fold / col2im (`col2im_fold2d_kernel`)

/// Standalone NVRTC CUDA kernel for 2D `F.fold` / `col2im` using race-free gather-by-output-pixel.
pub const CUDA_WAVE13_COL2IM_FOLD2D_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void col2im_fold2d_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned int n_batch,
    unsigned int channels,
    unsigned int h_out_img,
    unsigned int w_out_img,
    unsigned int kh,
    unsigned int kw,
    unsigned int h_col,
    unsigned int w_col,
    unsigned int sh,
    unsigned int sw,
    unsigned int ph,
    unsigned int pw,
    unsigned int dh,
    unsigned int dw,
    int dtype_code
) {
    unsigned long long total = (unsigned long long)n_batch * channels * h_out_img * w_out_img;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long l_len = (unsigned long long)h_col * w_col;
    unsigned long long col_ch = (unsigned long long)channels * kh * kw;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int iw = (unsigned int)(tmp % w_out_img); tmp /= w_out_img;
        unsigned int ih = (unsigned int)(tmp % h_out_img); tmp /= h_out_img;
        unsigned int ch = (unsigned int)(tmp % channels); tmp /= channels;
        unsigned int batch = (unsigned int)tmp;

        unsigned long long x_n = (unsigned long long)batch * col_ch * l_len;
        double acc = 0.0;

        for (unsigned int tkh = 0u; tkh < kh; ++tkh) {
            long long num_h = (long long)ih + (long long)ph - (long long)(tkh * dh);
            if (num_h < 0LL || (num_h % (long long)sh) != 0LL) continue;
            unsigned long long oh = (unsigned long long)(num_h / (long long)sh);
            if (oh >= (unsigned long long)h_col) continue;
            for (unsigned int tkw = 0u; tkw < kw; ++tkw) {
                long long num_w = (long long)iw + (long long)pw - (long long)(tkw * dw);
                if (num_w < 0LL || (num_w % (long long)sw) != 0LL) continue;
                unsigned long long ow = (unsigned long long)(num_w / (long long)sw);
                if (ow >= (unsigned long long)w_col) continue;
                unsigned long long col_row = ((unsigned long long)ch * kh + tkh) * kw + tkw;
                unsigned long long col_pos = x_n + col_row * l_len + oh * w_col + ow;
                acc += fire_w13_load_f64(x, x_off + col_pos, dtype_code);
            }
        }
        fire_w13_store_f64(out, gid, dtype_code, acc);
    }
}
"#
);

// 8. Adaptive Avg Pool 2D Backward (`adaptive_avg_pool2d_bwd_kernel`)

/// Standalone NVRTC CUDA kernel for `adaptive_avg_pool2d_backward` (gather-by-input-pixel,
/// zero atomics, exact PyTorch adaptive window bounds).
pub const CUDA_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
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
    unsigned char* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long planes,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    int dtype_code
) {
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long hw_out = (unsigned long long)h_out * w_out;
    unsigned long long total = planes * hw_in;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long p = gid / hw_in;
        unsigned long long rem = gid - p * hw_in;
        unsigned long long ih = rem / (unsigned long long)w_in;
        unsigned long long iw = rem - ih * (unsigned long long)w_in;

        unsigned long long oh0 = (ih * (unsigned long long)h_out) / (unsigned long long)h_in;
        unsigned long long oh1 = ((ih + 1ULL) * (unsigned long long)h_out + (unsigned long long)h_in - 1ULL) / (unsigned long long)h_in;
        if (oh1 > (unsigned long long)h_out) oh1 = (unsigned long long)h_out;
        unsigned long long ow0 = (iw * (unsigned long long)w_out) / (unsigned long long)w_in;
        unsigned long long ow1 = ((iw + 1ULL) * (unsigned long long)w_out + (unsigned long long)w_in - 1ULL) / (unsigned long long)w_in;
        if (ow1 > (unsigned long long)w_out) ow1 = (unsigned long long)w_out;

        unsigned long long o_base = p * hw_out;
        double acc = 0.0;
        for (unsigned long long oh = oh0; oh < oh1; ++oh) {
            unsigned long long ih_s = fire_w13_adapt_start(oh, h_in, h_out);
            unsigned long long ih_e = fire_w13_adapt_end(oh, h_in, h_out);
            if (ih < ih_s || ih >= ih_e) continue;
            unsigned long long kh = ih_e - ih_s;
            for (unsigned long long ow = ow0; ow < ow1; ++ow) {
                unsigned long long iw_s = fire_w13_adapt_start(ow, w_in, w_out);
                unsigned long long iw_e = fire_w13_adapt_end(ow, w_in, w_out);
                if (iw < iw_s || iw >= iw_e) continue;
                unsigned long long kw = iw_e - iw_s;
                double denom = (double)(kh * kw);
                double gv = fire_w13_load_f64(grad_out, go_off + o_base + oh * w_out + ow, dtype_code);
                acc += gv / denom;
            }
        }
        fire_w13_store_f64(grad_in, gid, dtype_code, acc);
    }
}
"#
);

// 9. Adaptive Max Pool 2D Backward (`adaptive_max_pool2d_bwd_kernel`)

/// Standalone NVRTC CUDA kernel for `adaptive_max_pool2d_backward` (atomic-free
/// gather-by-input-pixel with bounds-checked index validation via `oob_flag`).
pub const CUDA_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
extern "C" __global__ void adaptive_max_pool2d_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    const int* __restrict__ indices,
    unsigned char* __restrict__ grad_in,
    unsigned int* __restrict__ oob_flag,
    unsigned long long go_off,
    unsigned long long idx_off,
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
            int idx = indices[idx_off + o_base + o];
            if (in_pos == 0ULL && (idx < 0 || (unsigned long long)idx >= in_plane)) {
                atomicOr(oob_flag, 1u);
            }
            if ((long long)idx == (long long)in_pos) {
                acc += fire_w13_load_f64(grad_out, go_off + o_base + o, dtype_code);
            }
        }
        fire_w13_store_f64(grad_in, gid, dtype_code, acc);
    }
}
"#
);
