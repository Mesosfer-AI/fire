//! Standalone NVRTC CUDA C++ kernels for 2D spatial/vision and low-bit quantization ops.

use crate::cuda::kernels::cuda_dtype_header_str;

// 3. Spatial & Vision

/// CUDA C++ NCHW 2D convolution forward kernel (`fire_cuda_conv2d_fwd`) supporting groups, stride, padding, dilation, and bias.
pub const CUDA_CONV2D_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_conv2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned int n,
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
    int has_bias,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)n * c_out * h_out * w_out;
    if (gid >= total || groups == 0u || c_in < groups || c_out < groups) return;

    unsigned long long tmp = gid;
    unsigned int ow = (unsigned int)(tmp % w_out);
    tmp /= w_out;
    unsigned int oh = (unsigned int)(tmp % h_out);
    tmp /= h_out;
    unsigned int oc = (unsigned int)(tmp % c_out);
    unsigned int b = (unsigned int)(tmp / c_out);

    unsigned int c_in_per_group = c_in / groups;
    unsigned int c_out_per_group = c_out / groups;
    unsigned int g = oc / c_out_per_group;
    unsigned int ic_start = g * c_in_per_group;

    float acc = (has_bias != 0) ? fire_load_elem(bias, oc, dtype_code) : 0.0f;
    for (unsigned int ic = 0u; ic < c_in_per_group; ++ic) {
        unsigned long long in_c_base = ((unsigned long long)b * c_in + (ic_start + ic)) * h_in * w_in;
        unsigned long long w_c_base = ((unsigned long long)oc * c_in_per_group + ic) * k_h * k_w;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            long long ih = (long long)oh * stride_h - (long long)pad_h + (long long)kh * dil_h;
            if (ih < 0LL || ih >= (long long)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                long long iw = (long long)ow * stride_w - (long long)pad_w + (long long)kw * dil_w;
                if (iw < 0LL || iw >= (long long)w_in) continue;
                float iv = fire_load_elem(input, in_c_base + (unsigned long long)ih * w_in + (unsigned long long)iw, dtype_code);
                float wv = fire_load_elem(weight, w_c_base + (unsigned long long)kh * k_w + kw, dtype_code);
                acc += iv * wv;
            }
        }
    }
    fire_store_elem(out, gid, dtype_code, acc);
}
"#
);

/// CUDA C++ NCHW 2D max/avg pooling forward kernel (`fire_cuda_pool2d_fwd`).
pub const CUDA_POOL2D_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_pool2d_fwd(
    const unsigned char* __restrict__ input,
    unsigned char* __restrict__ out,
    int* __restrict__ max_indices,
    unsigned int n,
    unsigned int c,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_h,
    unsigned int pad_w,
    int pool_mode,
    int count_include_pad,
    int write_indices,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)n * c * h_out * w_out;
    if (gid >= total) return;

    unsigned long long tmp = gid;
    unsigned int ow = (unsigned int)(tmp % w_out);
    tmp /= w_out;
    unsigned int oh = (unsigned int)(tmp % h_out);
    tmp /= h_out;
    unsigned int ch = (unsigned int)(tmp % c);
    unsigned int b = (unsigned int)(tmp / c);

    unsigned long long base = ((unsigned long long)b * c + ch) * h_in * w_in;
    if (pool_mode == 0) {
        float best = __uint_as_float(0xFF800000u);
        int best_idx = 0;
        bool initialized = false;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            long long ih = (long long)oh * stride_h - (long long)pad_h + (long long)kh;
            if (ih < 0LL || ih >= (long long)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                long long iw = (long long)ow * stride_w - (long long)pad_w + (long long)kw;
                if (iw < 0LL || iw >= (long long)w_in) continue;
                unsigned long long spatial = (unsigned long long)ih * w_in + (unsigned long long)iw;
                float v = fire_load_elem(input, base + spatial, dtype_code);
                if (!initialized || (!isnan(best) && (isnan(v) || v > best))) {
                    best = v;
                    best_idx = (int)spatial;
                    initialized = true;
                }
            }
        }
        fire_store_elem(out, gid, dtype_code, best);
        if (write_indices != 0) max_indices[gid] = best_idx;
    } else {
        float acc = 0.0f;
        unsigned int valid = 0u;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            long long ih = (long long)oh * stride_h - (long long)pad_h + (long long)kh;
            if (ih < 0LL || ih >= (long long)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                long long iw = (long long)ow * stride_w - (long long)pad_w + (long long)kw;
                if (iw < 0LL || iw >= (long long)w_in) continue;
                acc += fire_load_elem(input, base + (unsigned long long)ih * w_in + (unsigned long long)iw, dtype_code);
                valid += 1u;
            }
        }
        unsigned int denom = (count_include_pad != 0) ? (k_h * k_w) : valid;
        float avg = (denom > 0u) ? (acc / (float)denom) : 0.0f;
        fire_store_elem(out, gid, dtype_code, avg);
    }
}
"#
);

/// CUDA C++ 2D affine sampling grid generator (`fire_cuda_affine_grid_2d`).
pub const CUDA_AFFINE_GRID_2D_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_affine_grid_2d(
    const unsigned char* __restrict__ theta,
    unsigned char* __restrict__ grid,
    unsigned int n,
    unsigned int h,
    unsigned int w,
    int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)n * h * w;
    if (gid >= total) return;

    unsigned long long tmp = gid;
    unsigned int x = (unsigned int)(tmp % w);
    tmp /= w;
    unsigned int y = (unsigned int)(tmp % h);
    unsigned int b = (unsigned int)(tmp / h);

    float bx = 0.0f;
    float by = 0.0f;
    if (align_corners != 0) {
        bx = (w > 1u) ? (-1.0f + 2.0f * (float)x / (float)(w - 1u)) : 0.0f;
        by = (h > 1u) ? (-1.0f + 2.0f * (float)y / (float)(h - 1u)) : 0.0f;
    } else {
        bx = (w > 0u) ? ((2.0f * (float)x + 1.0f) / (float)w - 1.0f) : 0.0f;
        by = (h > 0u) ? ((2.0f * (float)y + 1.0f) / (float)h - 1.0f) : 0.0f;
    }

    unsigned long long t_base = (unsigned long long)b * 6ULL;
    float t00 = fire_load_elem(theta, t_base + 0ULL, dtype_code);
    float t01 = fire_load_elem(theta, t_base + 1ULL, dtype_code);
    float t02 = fire_load_elem(theta, t_base + 2ULL, dtype_code);
    float t10 = fire_load_elem(theta, t_base + 3ULL, dtype_code);
    float t11 = fire_load_elem(theta, t_base + 4ULL, dtype_code);
    float t12 = fire_load_elem(theta, t_base + 5ULL, dtype_code);

    unsigned long long out_base = gid * 2ULL;
    fire_store_elem(grid, out_base + 0ULL, dtype_code, t00 * bx + t01 * by + t02);
    fire_store_elem(grid, out_base + 1ULL, dtype_code, t10 * bx + t11 * by + t12);
}
"#
);

/// CUDA C++ 4D NCHW grid_sample forward kernel (`fire_cuda_grid_sample_2d_fwd`) supporting bilinear/nearest/bicubic and zeros/border/reflection padding.
pub const CUDA_GRID_SAMPLE_2D_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_gs_unnorm(float coord, unsigned int size, int align_corners) {
    if (align_corners != 0) {
        return ((coord + 1.0f) * 0.5f) * (float)(size - 1u);
    }
    return ((coord + 1.0f) * (float)size - 1.0f) * 0.5f;
}

__device__ __forceinline__ float fire_gs_clip(float v, unsigned int size) {
    if (v < 0.0f) return 0.0f;
    float hi = (float)(size - 1u);
    return (v > hi) ? hi : v;
}

__device__ __forceinline__ float fire_gs_reflect(float v, long long twice_low, long long twice_high) {
    if (twice_low == twice_high) return 0.0f;
    float min_v = (float)twice_low * 0.5f;
    float span = (float)(twice_high - twice_low) * 0.5f;
    float rel = fabsf(v - min_v);
    float extra = fmodf(rel, span);
    int odd = (fmodf(floorf(rel / span), 2.0f) != 0.0f) ? 1 : 0;
    return (odd == 0) ? (extra + min_v) : (span - extra + min_v);
}

__device__ __forceinline__ float fire_gs_coord(float coord, unsigned int size, int pad_mode, int align_corners) {
    float c = fire_gs_unnorm(coord, size, align_corners);
    if (pad_mode == 1) return fire_gs_clip(c, size);
    if (pad_mode == 2) {
        long long tl = (align_corners != 0) ? 0LL : -1LL;
        long long th = (align_corners != 0) ? (2LL * ((long long)size - 1LL)) : (2LL * (long long)size - 1LL);
        return fire_gs_clip(fire_gs_reflect(c, tl, th), size);
    }
    return c;
}

__device__ __forceinline__ float fire_gs_sample_pt(
    const unsigned char* input,
    unsigned long long base,
    long long iy,
    long long ix,
    unsigned int h_in,
    unsigned int w_in,
    int pad_mode,
    int dtype_code
) {
    if (pad_mode == 1) {
        if (iy < 0LL) iy = 0LL;
        if (iy >= (long long)h_in) iy = (long long)h_in - 1LL;
        if (ix < 0LL) ix = 0LL;
        if (ix >= (long long)w_in) ix = (long long)w_in - 1LL;
        return fire_load_elem(input, base + (unsigned long long)iy * w_in + (unsigned long long)ix, dtype_code);
    }
    if (iy >= 0LL && iy < (long long)h_in && ix >= 0LL && ix < (long long)w_in) {
        return fire_load_elem(input, base + (unsigned long long)iy * w_in + (unsigned long long)ix, dtype_code);
    }
    return 0.0f;
}

__device__ __forceinline__ float fire_gs_cubic_interp(float p0, float p1, float p2, float p3, float t) {
    const float A = -0.75f;
    float x1 = t;
    float x2 = 1.0f - t;
    float c0 = ((A * (x1 + 1.0f) - 5.0f * A) * (x1 + 1.0f) + 8.0f * A) * (x1 + 1.0f) - 4.0f * A;
    float c1 = ((A + 2.0f) * x1 - (A + 3.0f)) * x1 * x1 + 1.0f;
    float c2 = ((A + 2.0f) * x2 - (A + 3.0f)) * x2 * x2 + 1.0f;
    float c3 = ((A * (x2 + 1.0f) - 5.0f * A) * (x2 + 1.0f) + 8.0f * A) * (x2 + 1.0f) - 4.0f * A;
    return p0 * c0 + p1 * c1 + p2 * c2 + p3 * c3;
}

extern "C" __global__ void fire_cuda_grid_sample_2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ grid,
    unsigned char* __restrict__ out,
    unsigned int n,
    unsigned int c,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    int mode,
    int padding_mode,
    int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)n * c * h_out * w_out;
    if (gid >= total || h_in == 0u || w_in == 0u) return;

    unsigned long long tmp = gid;
    unsigned int ox = (unsigned int)(tmp % w_out);
    tmp /= w_out;
    unsigned int oy = (unsigned int)(tmp % h_out);
    tmp /= h_out;
    unsigned int ch = (unsigned int)(tmp % c);
    unsigned int b = (unsigned int)(tmp / c);

    unsigned long long g_idx = (((unsigned long long)b * h_out + oy) * w_out + ox) * 2ULL;
    float gx = fire_load_elem(grid, g_idx, dtype_code);
    float gy = fire_load_elem(grid, g_idx + 1ULL, dtype_code);

    float ix = fire_gs_coord(gx, w_in, padding_mode, align_corners);
    float iy = fire_gs_coord(gy, h_in, padding_mode, align_corners);
    unsigned long long in_base = ((unsigned long long)b * c + ch) * h_in * w_in;

    float val = 0.0f;
    if (mode == 1) {
        long long nx = isfinite(ix) ? (long long)rintf(ix) : -10LL;
        long long ny = isfinite(iy) ? (long long)rintf(iy) : -10LL;
        val = fire_gs_sample_pt(input, in_base, ny, nx, h_in, w_in, padding_mode, dtype_code);
    } else if (mode == 2) {
        long long ix0 = isfinite(ix) ? (long long)floorf(ix) : -10LL;
        long long iy0 = isfinite(iy) ? (long long)floorf(iy) : -10LL;
        float tx = ix - (float)ix0;
        float ty = iy - (float)iy0;
        float rows[4];
        for (int r = 0; r < 4; ++r) {
            long long ry = iy0 - 1LL + r;
            float p0 = fire_gs_sample_pt(input, in_base, ry, ix0 - 1LL, h_in, w_in, padding_mode, dtype_code);
            float p1 = fire_gs_sample_pt(input, in_base, ry, ix0, h_in, w_in, padding_mode, dtype_code);
            float p2 = fire_gs_sample_pt(input, in_base, ry, ix0 + 1LL, h_in, w_in, padding_mode, dtype_code);
            float p3 = fire_gs_sample_pt(input, in_base, ry, ix0 + 2LL, h_in, w_in, padding_mode, dtype_code);
            rows[r] = fire_gs_cubic_interp(p0, p1, p2, p3, tx);
        }
        val = fire_gs_cubic_interp(rows[0], rows[1], rows[2], rows[3], ty);
    } else {
        long long ix0 = isfinite(ix) ? (long long)floorf(ix) : -10LL;
        long long iy0 = isfinite(iy) ? (long long)floorf(iy) : -10LL;
        float dx = ix - (float)ix0;
        float dy = iy - (float)iy0;
        float nw = fire_gs_sample_pt(input, in_base, iy0, ix0, h_in, w_in, padding_mode, dtype_code);
        float ne = fire_gs_sample_pt(input, in_base, iy0, ix0 + 1LL, h_in, w_in, padding_mode, dtype_code);
        float sw = fire_gs_sample_pt(input, in_base, iy0 + 1LL, ix0, h_in, w_in, padding_mode, dtype_code);
        float se = fire_gs_sample_pt(input, in_base, iy0 + 1LL, ix0 + 1LL, h_in, w_in, padding_mode, dtype_code);
        val = (1.0f - dy) * ((1.0f - dx) * nw + dx * ne) + dy * ((1.0f - dx) * sw + dx * se);
    }
    fire_store_elem(out, gid, dtype_code, val);
}
"#
);

// 4. Low-Bit Quantization

/// CUDA C++ per-channel INT8 weight linear kernel (`fire_cuda_int8_linear`).
pub const CUDA_INT8_LINEAR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_int8_linear(
    const unsigned char* __restrict__ x,
    const signed char* __restrict__ w_i8,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long s_off,
    unsigned long long b_off,
    unsigned int m,
    unsigned int out_features,
    unsigned int in_features,
    int has_bias,
    int dtype_code
) {
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || o >= out_features) return;

    unsigned long long x_base = x_off + (unsigned long long)row * in_features;
    unsigned long long w_base = w_off + (unsigned long long)o * in_features;
    float scale = scales[s_off + (unsigned long long)o];

    float acc = 0.0f;
    for (unsigned int k = 0u; k < in_features; ++k) {
        float xv = fire_load_elem(x, x_base + k, dtype_code);
        float wv = (float)w_i8[w_base + k];
        acc += xv * wv;
    }
    float res = acc * scale;
    if (has_bias != 0) {
        res += fire_load_elem(bias, b_off + (unsigned long long)o, dtype_code);
    }
    fire_store_elem(out, (unsigned long long)row * out_features + o, dtype_code, res);
}
"#
);

/// CUDA C++ packed group-quantized INT4 linear kernel (`fire_cuda_int4_linear`).
pub const CUDA_INT4_LINEAR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_int4_linear(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w_packed,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ zeros,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long s_off,
    unsigned long long z_off,
    unsigned long long b_off,
    unsigned int m,
    unsigned int out_features,
    unsigned int in_features,
    unsigned int packed_cols,
    unsigned int group_size,
    unsigned int num_groups,
    int has_zeros,
    int has_bias,
    int dtype_code
) {
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || o >= out_features || group_size == 0u) return;

    unsigned long long x_base = x_off + (unsigned long long)row * in_features;
    unsigned long long w_row = w_off + (unsigned long long)o * packed_cols;
    unsigned long long g_row = (unsigned long long)o * num_groups;

    float acc = 0.0f;
    for (unsigned int k = 0u; k < in_features; ++k) {
        unsigned int packed = (unsigned int)w_packed[w_row + (k >> 1u)];
        unsigned int nibble = ((k & 1u) == 0u) ? (packed & 0x0Fu) : ((packed >> 4u) & 0x0Fu);
        unsigned long long g_idx = g_row + (unsigned long long)(k / group_size);
        float s = scales[s_off + g_idx];
        float zp = (has_zeros != 0) ? (float)zeros[z_off + g_idx] : 8.0f;
        float w_hat = ((float)nibble - zp) * s;
        float xv = fire_load_elem(x, x_base + k, dtype_code);
        acc += xv * w_hat;
    }
    if (has_bias != 0) {
        acc += fire_load_elem(bias, b_off + (unsigned long long)o, dtype_code);
    }
    fire_store_elem(out, (unsigned long long)row * out_features + o, dtype_code, acc);
}
"#
);

/// CUDA C++ QLoRA NF4 linear kernel (`fire_cuda_nf4_linear`) with exact 16-entry codebook and optional double quantization.
pub const CUDA_NF4_LINEAR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_nf4_codebook(unsigned int nibble) {
    const float cb[16] = {
        -1.0f,
        -0.6961928009986877f,
        -0.5250730514526367f,
        -0.39491748809814453f,
        -0.28444138169288635f,
        -0.18477343022823334f,
        -0.09105003625154495f,
        0.0f,
        0.07958029955625534f,
        0.16093020141124725f,
        0.24611230194568634f,
        0.33791524171829224f,
        0.44070982933044434f,
        0.5626170039176941f,
        0.7229568362236023f,
        1.0f
    };
    return cb[nibble & 0x0Fu];
}

extern "C" __global__ void fire_cuda_nf4_linear(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w_packed,
    const unsigned char* __restrict__ absmax,
    const float* __restrict__ dq_scales,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long abs_off,
    unsigned long long dq_off,
    unsigned long long b_off,
    unsigned int m,
    unsigned int out_features,
    unsigned int in_features,
    unsigned long long block_size,
    unsigned long long dq_block_size,
    int has_dq,
    int has_bias,
    int dtype_code
) {
    unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || o >= out_features || block_size == 0ULL) return;
    if (has_dq != 0 && dq_block_size == 0ULL) return;

    unsigned long long x_base = x_off + (unsigned long long)row * in_features;
    unsigned long long w_row_elem = (unsigned long long)o * in_features;

    float acc = 0.0f;
    for (unsigned int k = 0u; k < in_features; ++k) {
        unsigned long long flat = w_row_elem + k;
        unsigned int packed = (unsigned int)w_packed[w_off + (flat >> 1ULL)];
        unsigned int nibble = ((flat & 1ULL) == 0ULL) ? (packed & 0x0Fu) : ((packed >> 4u) & 0x0Fu);
        unsigned long long blk = flat / block_size;
        float s;
        if (has_dq != 0) {
            float q_abs = (float)absmax[abs_off + blk];
            float s2 = dq_scales[dq_off + (blk / dq_block_size)];
            s = q_abs * s2;
        } else {
            s = ((const float*)absmax)[abs_off + blk];
        }
        float w_hat = fire_nf4_codebook(nibble) * s;
        float xv = fire_load_elem(x, x_base + k, dtype_code);
        acc += xv * w_hat;
    }
    if (has_bias != 0) {
        acc += fire_load_elem(bias, b_off + (unsigned long long)o, dtype_code);
    }
    fire_store_elem(out, (unsigned long long)row * out_features + o, dtype_code, acc);
}
"#
);

/// CUDA C++ per-tensor fake quantization kernel (`fire_cuda_fake_quantize_per_tensor`) with optional STE mask.
pub const CUDA_FAKE_QUANTIZE_PER_TENSOR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_fake_quantize_per_tensor(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned char* __restrict__ mask_out,
    unsigned long long x_off,
    unsigned long long n,
    float scale,
    int zero_point,
    int quant_min,
    int quant_max,
    int write_mask,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float v = fire_load_elem(x, x_off + idx, dtype_code);
    float q = rintf(v / scale) + (float)zero_point;
    float qmin = (float)quant_min;
    float qmax = (float)quant_max;
    unsigned char in_range = (q >= qmin && q <= qmax) ? (unsigned char)1u : (unsigned char)0u;
    float qc = fminf(fmaxf(q, qmin), qmax);
    float dq = (qc - (float)zero_point) * scale;
    fire_store_elem(out, idx, dtype_code, dq);
    if (write_mask != 0) {
        mask_out[idx] = in_range;
    }
}
"#
);

/// CUDA C++ per-channel fake quantization kernel (`fire_cuda_fake_quantize_per_channel`) with optional STE mask.
pub const CUDA_FAKE_QUANTIZE_PER_CHANNEL_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_fake_quantize_per_channel(
    const unsigned char* __restrict__ x,
    const float* __restrict__ scales,
    const int* __restrict__ zero_points,
    unsigned char* __restrict__ out,
    unsigned char* __restrict__ mask_out,
    unsigned long long x_off,
    unsigned long long n,
    unsigned long long channels,
    unsigned long long inner,
    int quant_min,
    int quant_max,
    int write_mask,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || channels == 0ULL || inner == 0ULL) return;

    unsigned long long ch = (idx / inner) % channels;
    float scale = scales[ch];
    int zp = zero_points[ch];
    float v = fire_load_elem(x, x_off + idx, dtype_code);
    float q = rintf(v / scale) + (float)zp;
    float qmin = (float)quant_min;
    float qmax = (float)quant_max;
    unsigned char in_range = (q >= qmin && q <= qmax) ? (unsigned char)1u : (unsigned char)0u;
    float qc = fminf(fmaxf(q, qmin), qmax);
    float dq = (qc - (float)zp) * scale;
    fire_store_elem(out, idx, dtype_code, dq);
    if (write_mask != 0) {
        mask_out[idx] = in_range;
    }
}
"#
);
