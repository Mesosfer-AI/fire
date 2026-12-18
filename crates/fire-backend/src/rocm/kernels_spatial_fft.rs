//! Standalone HIPRTC ROCm C++ kernels for 3D convolution, transposed 2D convolution,
//! grid sampling / affine grid, 1D FFT, and CSR SpMM (4 standalone kernel modules).
//!
//! Every kernel source compiles standalone through AMD HIPRTC with zero external `#include`
//! directives and reuses the shared dtype conversion and helper preambles.

use crate::rocm::kernels::hip_dtype_header_str;
use crate::rocm::kernels_reduce_scatter::{
    hip_wave12_helpers_str, HIP_WAVE12_AMAX_AMIN_BWD_SRC, HIP_WAVE12_AMAX_AMIN_FWD_SRC,
    HIP_WAVE12_BINARY_FUSED_SRC, HIP_WAVE12_LOGSUMEXP_BWD_SRC, HIP_WAVE12_LOGSUMEXP_FWD_SRC,
    HIP_WAVE12_NAN_REDUCE_SRC, HIP_WAVE12_ORDER_STATS_SRC, HIP_WAVE12_PROD_BWD_SRC,
    HIP_WAVE12_PROD_FWD_SRC, HIP_WAVE12_SCATTER_REDUCE_BWD_SRC, HIP_WAVE12_SCATTER_REDUCE_FWD_SRC,
    HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC, HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC,
    HIP_WAVE12_UNARY_PRED_SRC,
};

/// 15. 3D grouped dilated convolution forward (`fire_hip_wave12_conv3d_fwd`).
pub const HIP_WAVE12_CONV3D_FWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_conv3d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long w_offset,
    unsigned long long b_offset,
    int has_bias,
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
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * c_out * d_out * h_out * w_out;
    if (idx >= total || groups == 0u || c_out < groups) return;

    unsigned int ow = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oh = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int od = (unsigned int)(t % d_out);
    t /= d_out;
    unsigned int oc = (unsigned int)(t % c_out);
    unsigned int n = (unsigned int)(t / c_out);

    unsigned int c_out_g = c_out / groups;
    unsigned int c_in_g = c_in / groups;
    unsigned int g = oc / c_out_g;
    unsigned int ic_start = g * c_in_g;

    float acc = (has_bias != 0) ? fire_load_elem(bias, b_offset + oc, dtype_code) : 0.0f;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long dhw_in = (unsigned long long)d_in * hw_in;
    unsigned long long k_hw = (unsigned long long)k_h * k_w;
    unsigned long long k_dhw = (unsigned long long)k_d * k_hw;
    unsigned long long x_n_base = x_offset + (unsigned long long)n * c_in * dhw_in;
    unsigned long long w_oc_base = w_offset + (unsigned long long)oc * c_in_g * k_dhw;

    for (unsigned int icl = 0u; icl < c_in_g; ++icl) {
        unsigned long long x_c = x_n_base + (unsigned long long)(ic_start + icl) * dhw_in;
        unsigned long long w_c = w_oc_base + (unsigned long long)icl * k_dhw;
        for (unsigned int kd = 0u; kd < k_d; ++kd) {
            long long id = (long long)od * (long long)stride_d + (long long)kd * (long long)dil_d - (long long)pad_d;
            if (id < 0LL || id >= (long long)d_in) continue;
            unsigned long long x_d = x_c + (unsigned long long)id * hw_in;
            unsigned long long w_d = w_c + (unsigned long long)kd * k_hw;
            for (unsigned int kh = 0u; kh < k_h; ++kh) {
                long long ih = (long long)oh * (long long)stride_h + (long long)kh * (long long)dil_h - (long long)pad_h;
                if (ih < 0LL || ih >= (long long)h_in) continue;
                unsigned long long x_h = x_d + (unsigned long long)ih * w_in;
                unsigned long long w_h = w_d + (unsigned long long)kh * k_w;
                for (unsigned int kw = 0u; kw < k_w; ++kw) {
                    long long iw = (long long)ow * (long long)stride_w + (long long)kw * (long long)dil_w - (long long)pad_w;
                    if (iw >= 0LL && iw < (long long)w_in) {
                        acc += fire_load_elem(input, x_h + (unsigned long long)iw, dtype_code)
                             * fire_load_elem(weight, w_h + kw, dtype_code);
                    }
                }
            }
        }
    }
    fire_store_elem(out, idx, dtype_code, acc);
}
"#
);

/// 16. 2D grouped dilated transposed convolution forward (`fire_hip_wave12_conv_transpose2d_fwd`).
pub const HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_conv_transpose2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long w_offset,
    unsigned long long b_offset,
    int has_bias,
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
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * c_out * h_out * w_out;
    if (idx >= total || groups == 0u || c_out < groups) return;

    unsigned int ow = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oh = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int oc = (unsigned int)(t % c_out);
    unsigned int n = (unsigned int)(t / c_out);

    unsigned int c_out_g = c_out / groups;
    unsigned int c_in_g = c_in / groups;
    unsigned int g = oc / c_out_g;
    unsigned int ocl = oc % c_out_g;
    unsigned int ic_start = g * c_in_g;

    float acc = (has_bias != 0) ? fire_load_elem(bias, b_offset + oc, dtype_code) : 0.0f;
    unsigned long long hw_in = (unsigned long long)h_in * w_in;
    unsigned long long k_hw = (unsigned long long)k_h * k_w;
    unsigned long long x_n = x_offset + (unsigned long long)n * c_in * hw_in;

    for (unsigned int icl = 0u; icl < c_in_g; ++icl) {
        unsigned int ic = ic_start + icl;
        unsigned long long x_c = x_n + (unsigned long long)ic * hw_in;
        unsigned long long w_c = w_offset + ((unsigned long long)ic * c_out_g + ocl) * k_hw;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            long long nh = (long long)oh + (long long)pad_h - (long long)kh * (long long)dil_h;
            if (nh < 0LL || (nh % (long long)stride_h) != 0LL) continue;
            long long ih = nh / (long long)stride_h;
            if (ih >= (long long)h_in) continue;
            unsigned long long x_row = x_c + (unsigned long long)ih * w_in;
            unsigned long long w_row = w_c + (unsigned long long)kh * k_w;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                long long nw = (long long)ow + (long long)pad_w - (long long)kw * (long long)dil_w;
                if (nw >= 0LL && (nw % (long long)stride_w) == 0LL) {
                    long long iw = nw / (long long)stride_w;
                    if (iw < (long long)w_in) {
                        acc += fire_load_elem(input, x_row + (unsigned long long)iw, dtype_code)
                             * fire_load_elem(weight, w_row + kw, dtype_code);
                    }
                }
            }
        }
    }
    fire_store_elem(out, idx, dtype_code, acc);
}
"#
);

/// 17. 4D/5D `grid_sample` forward & backward and 4D/5D `affine_grid`
///     (`fire_hip_wave12_grid_sample_fwd`, `fire_hip_wave12_grid_sample_bwd`,
///     `fire_hip_wave12_affine_grid`, and `fire_hip_wave12_cast_f32_to_dtype`).
pub const HIP_WAVE12_GRID_SAMPLE_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
__device__ __forceinline__ float fire_gs_unnormalize_grad(
    float coord,
    unsigned int size,
    unsigned int align_corners,
    float* grad_out
) {
    if (align_corners != 0u) {
        float s = (size > 0u) ? (float)(size - 1u) : 0.0f;
        *grad_out = s * 0.5f;
        return ((coord + 1.0f) * 0.5f) * s;
    } else {
        float s = (float)size;
        *grad_out = s * 0.5f;
        return ((coord + 1.0f) * s - 1.0f) * 0.5f;
    }
}

__device__ __forceinline__ float fire_gs_clip_grad(float val, unsigned int size, float* grad_out) {
    if (val <= 0.0f) {
        *grad_out = 0.0f;
        return 0.0f;
    }
    float max_v = (size > 0u) ? (float)(size - 1u) : 0.0f;
    if (val >= max_v) {
        *grad_out = 0.0f;
        return max_v;
    }
    if (fire_isnan_f32(val) != 0 || fire_isinf_f32(val) != 0) {
        *grad_out = 0.0f;
        return val;
    }
    *grad_out = 1.0f;
    return val;
}

__device__ __forceinline__ float fire_gs_reflect_grad(
    float val,
    long long twice_low,
    long long twice_high,
    float* grad_out
) {
    if (twice_low == twice_high) {
        *grad_out = 0.0f;
        return 0.0f;
    }
    float min_v = (float)twice_low * 0.5f;
    float span = (float)(twice_high - twice_low) * 0.5f;
    float v = val - min_v;
    float gm = 1.0f;
    if (v < 0.0f) {
        gm = -1.0f;
        v = -v;
    }
    float extra = fmodf(v, span);
    int odd = (fmodf(floorf(v / span), 2.0f) != 0.0f) ? 1 : 0;
    if (odd == 0) {
        *grad_out = gm;
        return extra + min_v;
    } else {
        *grad_out = -gm;
        return span - extra + min_v;
    }
}

__device__ __forceinline__ float fire_gs_compute_coords(
    float coord,
    unsigned int size,
    unsigned int pad_mode,
    unsigned int align_corners
) {
    float dummy = 0.0f;
    if (pad_mode == 1u) {
        return fire_gs_clip_grad(coord, size, &dummy);
    } else if (pad_mode == 2u) {
        long long tl = (align_corners != 0u) ? 0LL : -1LL;
        long long th = (align_corners != 0u) ? (2LL * ((long long)size - 1LL)) : (2LL * (long long)size - 1LL);
        float r = fire_gs_reflect_grad(coord, tl, th, &dummy);
        return fire_gs_clip_grad(r, size, &dummy);
    }
    return coord;
}

__device__ __forceinline__ float fire_gs_source_index_grad(
    float coord,
    unsigned int size,
    unsigned int pad_mode,
    unsigned int align_corners,
    float* grad_out
) {
    float c = fire_gs_unnormalize_grad(coord, size, align_corners, grad_out);
    if (pad_mode == 1u) {
        float gc = 0.0f;
        c = fire_gs_clip_grad(c, size, &gc);
        *grad_out = (*grad_out) * gc;
    } else if (pad_mode == 2u) {
        long long tl = (align_corners != 0u) ? 0LL : -1LL;
        long long th = (align_corners != 0u) ? (2LL * ((long long)size - 1LL)) : (2LL * (long long)size - 1LL);
        float gr = 0.0f;
        float gc = 0.0f;
        c = fire_gs_reflect_grad(c, tl, th, &gr);
        c = fire_gs_clip_grad(c, size, &gc);
        *grad_out = (*grad_out) * gr * gc;
    }
    return c;
}

__device__ __forceinline__ long long fire_gs_safe_floor(float v, unsigned int size) {
    if (fire_isfinite_f32(v) != 0 && v >= -2.0f && v <= (float)size + 1.0f) {
        return (long long)floorf(v);
    }
    return -10LL;
}

__device__ __forceinline__ long long fire_gs_safe_nearest(float v, unsigned int size) {
    if (fire_isfinite_f32(v) != 0 && v >= -1.0f && v <= (float)size) {
        return (long long)rintf(v);
    }
    return -10LL;
}

__device__ __forceinline__ float fire_gs_cubic_c1(float x) {
    const float A = -0.75f;
    return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
}

__device__ __forceinline__ float fire_gs_cubic_c2(float x) {
    const float A = -0.75f;
    return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
}

__device__ __forceinline__ void fire_gs_cubic_coeffs(float t, float c[4]) {
    float x1 = t;
    float x2 = 1.0f - t;
    c[0] = fire_gs_cubic_c2(x1 + 1.0f);
    c[1] = fire_gs_cubic_c1(x1);
    c[2] = fire_gs_cubic_c1(x2);
    c[3] = fire_gs_cubic_c2(x2 + 1.0f);
}

__device__ __forceinline__ void fire_gs_cubic_coeffs_grad(float t, float cg[4]) {
    const float A = -0.75f;
    float x0 = -1.0f - t;
    float x1 = -t;
    float x2 = 1.0f - t;
    float x3 = 2.0f - t;
    cg[0] = (-3.0f * A * x0 - 10.0f * A) * x0 - 8.0f * A;
    cg[1] = (-3.0f * (A + 2.0f) * x1 - 2.0f * (A + 3.0f)) * x1;
    cg[2] = (3.0f * (A + 2.0f) * x2 - 2.0f * (A + 3.0f)) * x2;
    cg[3] = (3.0f * A * x3 - 10.0f * A) * x3 + 8.0f * A;
}

__device__ __forceinline__ long long fire_gs_resolve_cubic_tap(
    float tap,
    unsigned int size,
    unsigned int pad_mode,
    unsigned int align_corners
) {
    float mapped = fire_gs_compute_coords(tap, size, pad_mode, align_corners);
    if (fire_isfinite_f32(mapped) != 0 && mapped >= 0.0f && mapped < (float)size) {
        long long idx = (long long)mapped;
        return (idx < (long long)size) ? idx : -1LL;
    }
    return -1LL;
}

__device__ __forceinline__ float fire_ag_base_coord(
    unsigned long long idx,
    unsigned int len,
    unsigned int align_corners
) {
    if (len <= 1u) return 0.0f;
    float step = 2.0f / (float)(len - 1u);
    float lin = (idx < (unsigned long long)(len / 2u))
        ? (-1.0f + (float)idx * step)
        : (1.0f - (float)((unsigned long long)(len - 1u) - idx) * step);
    return (align_corners != 0u) ? lin : ((lin * (float)(len - 1u)) / (float)len);
}

extern "C" __global__ void fire_hip_wave12_grid_sample_fwd(
    const unsigned char* __restrict__ inp,
    const unsigned char* __restrict__ grid,
    unsigned char* __restrict__ out,
    unsigned long long inp_offset,
    unsigned long long grid_offset,
    unsigned int batch,
    unsigned int channels,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int is_5d,
    unsigned int mode,
    unsigned int pad_mode,
    unsigned int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long out_spatial = (is_5d != 0u)
        ? ((unsigned long long)d_out * h_out * w_out)
        : ((unsigned long long)h_out * w_out);
    unsigned long long total = (unsigned long long)batch * channels * out_spatial;
    if (gid >= total || out_spatial == 0ULL) return;

    unsigned long long spatial = gid % out_spatial;
    unsigned long long tmp = gid / out_spatial;
    unsigned long long c = tmp % channels;
    unsigned long long n = tmp / channels;

    if (is_5d == 0u) {
        unsigned long long g_idx = grid_offset + (n * out_spatial + spatial) * 2ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        unsigned long long in_hw = (unsigned long long)h_in * w_in;
        unsigned long long in_base = inp_offset + (n * channels + c) * in_hw;
        float res = 0.0f;

        if (mode == 0u) {
            float dummy = 0.0f;
            float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &dummy);
            float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &dummy);
            long long ix0 = fire_gs_safe_floor(ix, w_in);
            long long iy0 = fire_gs_safe_floor(iy, h_in);
            long long ix1 = ix0 + 1LL;
            long long iy1 = iy0 + 1LL;
            float nw = ((float)ix1 - ix) * ((float)iy1 - iy);
            float ne = (ix - (float)ix0) * ((float)iy1 - iy);
            float sw = ((float)ix1 - ix) * (iy - (float)iy0);
            float se = (ix - (float)ix0) * (iy - (float)iy0);
            if (iy0 >= 0LL && iy0 < (long long)h_in && ix0 >= 0LL && ix0 < (long long)w_in)
                res += fire_load_elem(inp, in_base + (unsigned long long)iy0 * w_in + (unsigned long long)ix0, dtype_code) * nw;
            if (iy0 >= 0LL && iy0 < (long long)h_in && ix1 >= 0LL && ix1 < (long long)w_in)
                res += fire_load_elem(inp, in_base + (unsigned long long)iy0 * w_in + (unsigned long long)ix1, dtype_code) * ne;
            if (iy1 >= 0LL && iy1 < (long long)h_in && ix0 >= 0LL && ix0 < (long long)w_in)
                res += fire_load_elem(inp, in_base + (unsigned long long)iy1 * w_in + (unsigned long long)ix0, dtype_code) * sw;
            if (iy1 >= 0LL && iy1 < (long long)h_in && ix1 >= 0LL && ix1 < (long long)w_in)
                res += fire_load_elem(inp, in_base + (unsigned long long)iy1 * w_in + (unsigned long long)ix1, dtype_code) * se;
        } else if (mode == 1u) {
            float dummy = 0.0f;
            float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &dummy);
            float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &dummy);
            long long ix_n = fire_gs_safe_nearest(ix, w_in);
            long long iy_n = fire_gs_safe_nearest(iy, h_in);
            if (iy_n >= 0LL && iy_n < (long long)h_in && ix_n >= 0LL && ix_n < (long long)w_in) {
                res = fire_load_elem(inp, in_base + (unsigned long long)iy_n * w_in + (unsigned long long)ix_n, dtype_code);
            }
        } else {
            float dummy = 0.0f;
            float ix = fire_gs_unnormalize_grad(x, w_in, align_corners, &dummy);
            float iy = fire_gs_unnormalize_grad(y, h_in, align_corners, &dummy);
            float ix_nw = floorf(ix);
            float iy_nw = floorf(iy);
            float xc[4];
            float yc[4];
            fire_gs_cubic_coeffs(ix - ix_nw, xc);
            fire_gs_cubic_coeffs(iy - iy_nw, yc);
            for (int j = 0; j < 4; ++j) {
                long long ty = fire_gs_resolve_cubic_tap(iy_nw - 1.0f + (float)j, h_in, pad_mode, align_corners);
                if (ty < 0LL) continue;
                unsigned long long row = in_base + (unsigned long long)ty * w_in;
                for (int i = 0; i < 4; ++i) {
                    long long tx = fire_gs_resolve_cubic_tap(ix_nw - 1.0f + (float)i, w_in, pad_mode, align_corners);
                    if (tx >= 0LL) {
                        res += fire_load_elem(inp, row + (unsigned long long)tx, dtype_code) * xc[i] * yc[j];
                    }
                }
            }
        }
        fire_store_elem(out, gid, dtype_code, res);
    } else {
        unsigned long long g_idx = grid_offset + (n * out_spatial + spatial) * 3ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        float z = fire_load_elem(grid, g_idx + 2ULL, dtype_code);

        float dummy = 0.0f;
        float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &dummy);
        float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &dummy);
        float iz = fire_gs_source_index_grad(z, d_in, pad_mode, align_corners, &dummy);

        unsigned long long in_hw = (unsigned long long)h_in * w_in;
        unsigned long long in_dhw = (unsigned long long)d_in * in_hw;
        unsigned long long in_base = inp_offset + (n * channels + c) * in_dhw;
        float res = 0.0f;

        if (mode == 0u) {
            long long ix0 = fire_gs_safe_floor(ix, w_in);
            long long iy0 = fire_gs_safe_floor(iy, h_in);
            long long iz0 = fire_gs_safe_floor(iz, d_in);
            long long ds[2] = { iz0, iz0 + 1LL };
            long long hs[2] = { iy0, iy0 + 1LL };
            long long ws[2] = { ix0, ix0 + 1LL };
            float wds[2] = { (float)(iz0 + 1LL) - iz, iz - (float)iz0 };
            float whs[2] = { (float)(iy0 + 1LL) - iy, iy - (float)iy0 };
            float wws[2] = { (float)(ix0 + 1LL) - ix, ix - (float)ix0 };
            for (int a = 0; a < 2; ++a) {
                if (ds[a] < 0LL || ds[a] >= (long long)d_in) continue;
                unsigned long long d_off = in_base + (unsigned long long)ds[a] * in_hw;
                for (int b = 0; b < 2; ++b) {
                    if (hs[b] < 0LL || hs[b] >= (long long)h_in) continue;
                    unsigned long long h_off = d_off + (unsigned long long)hs[b] * w_in;
                    float w_dh = wds[a] * whs[b];
                    for (int k = 0; k < 2; ++k) {
                        if (ws[k] >= 0LL && ws[k] < (long long)w_in) {
                            res += fire_load_elem(inp, h_off + (unsigned long long)ws[k], dtype_code) * (w_dh * wws[k]);
                        }
                    }
                }
            }
        } else {
            long long ix_n = fire_gs_safe_nearest(ix, w_in);
            long long iy_n = fire_gs_safe_nearest(iy, h_in);
            long long iz_n = fire_gs_safe_nearest(iz, d_in);
            if (iz_n >= 0LL && iz_n < (long long)d_in && iy_n >= 0LL && iy_n < (long long)h_in && ix_n >= 0LL && ix_n < (long long)w_in) {
                res = fire_load_elem(inp, in_base + (unsigned long long)iz_n * in_hw + (unsigned long long)iy_n * w_in + (unsigned long long)ix_n, dtype_code);
            }
        }
        fire_store_elem(out, gid, dtype_code, res);
    }
}

extern "C" __global__ void fire_hip_wave12_grid_sample_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ inp,
    const unsigned char* __restrict__ grid,
    float* __restrict__ grad_in_f32,
    unsigned char* __restrict__ grad_grid,
    unsigned long long go_offset,
    unsigned long long inp_offset,
    unsigned long long grid_offset,
    unsigned int batch,
    unsigned int channels,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int is_5d,
    unsigned int mode,
    unsigned int pad_mode,
    unsigned int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long out_spatial = (is_5d != 0u)
        ? ((unsigned long long)d_out * h_out * w_out)
        : ((unsigned long long)h_out * w_out);
    unsigned long long total = (unsigned long long)batch * out_spatial;
    if (gid >= total || out_spatial == 0ULL) return;

    unsigned long long spatial = gid % out_spatial;
    unsigned long long n = gid / out_spatial;

    if (is_5d == 0u) {
        unsigned long long g_idx = grid_offset + gid * 2ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        unsigned long long in_hw = (unsigned long long)h_in * w_in;

        if (mode == 0u) {
            float gix_mult = 0.0f;
            float giy_mult = 0.0f;
            float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &gix_mult);
            float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &giy_mult);

            long long ix0 = fire_gs_safe_floor(ix, w_in);
            long long iy0 = fire_gs_safe_floor(iy, h_in);
            long long ix1 = ix0 + 1LL;
            long long iy1 = iy0 + 1LL;

            float nw = ((float)ix1 - ix) * ((float)iy1 - iy);
            float ne = (ix - (float)ix0) * ((float)iy1 - iy);
            float sw = ((float)ix1 - ix) * (iy - (float)iy0);
            float se = (ix - (float)ix0) * (iy - (float)iy0);

            int ok_nw = (iy0 >= 0LL && iy0 < (long long)h_in && ix0 >= 0LL && ix0 < (long long)w_in) ? 1 : 0;
            int ok_ne = (iy0 >= 0LL && iy0 < (long long)h_in && ix1 >= 0LL && ix1 < (long long)w_in) ? 1 : 0;
            int ok_sw = (iy1 >= 0LL && iy1 < (long long)h_in && ix0 >= 0LL && ix0 < (long long)w_in) ? 1 : 0;
            int ok_se = (iy1 >= 0LL && iy1 < (long long)h_in && ix1 >= 0LL && ix1 < (long long)w_in) ? 1 : 0;

            float gix = 0.0f;
            float giy = 0.0f;
            for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                unsigned long long gi_base = (n * channels + c) * in_hw;
                unsigned long long in_base = inp_offset + gi_base;
                if (ok_nw != 0) {
                    unsigned long long rel = (unsigned long long)iy0 * w_in + (unsigned long long)ix0;
                    atomicAdd(&grad_in_f32[gi_base + rel], nw * g_out);
                    float v = fire_load_elem(inp, in_base + rel, dtype_code);
                    gix -= v * ((float)iy1 - iy) * g_out;
                    giy -= v * ((float)ix1 - ix) * g_out;
                }
                if (ok_ne != 0) {
                    unsigned long long rel = (unsigned long long)iy0 * w_in + (unsigned long long)ix1;
                    atomicAdd(&grad_in_f32[gi_base + rel], ne * g_out);
                    float v = fire_load_elem(inp, in_base + rel, dtype_code);
                    gix += v * ((float)iy1 - iy) * g_out;
                    giy -= v * (ix - (float)ix0) * g_out;
                }
                if (ok_sw != 0) {
                    unsigned long long rel = (unsigned long long)iy1 * w_in + (unsigned long long)ix0;
                    atomicAdd(&grad_in_f32[gi_base + rel], sw * g_out);
                    float v = fire_load_elem(inp, in_base + rel, dtype_code);
                    gix -= v * (iy - (float)iy0) * g_out;
                    giy += v * ((float)ix1 - ix) * g_out;
                }
                if (ok_se != 0) {
                    unsigned long long rel = (unsigned long long)iy1 * w_in + (unsigned long long)ix1;
                    atomicAdd(&grad_in_f32[gi_base + rel], se * g_out);
                    float v = fire_load_elem(inp, in_base + rel, dtype_code);
                    gix += v * (iy - (float)iy0) * g_out;
                    giy += v * (ix - (float)ix0) * g_out;
                }
            }
            fire_store_elem(grad_grid, gid * 2ULL + 0ULL, dtype_code, gix_mult * gix);
            fire_store_elem(grad_grid, gid * 2ULL + 1ULL, dtype_code, giy_mult * giy);
        } else if (mode == 1u) {
            float dummy = 0.0f;
            float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &dummy);
            float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &dummy);
            long long ix_n = fire_gs_safe_nearest(ix, w_in);
            long long iy_n = fire_gs_safe_nearest(iy, h_in);
            if (iy_n >= 0LL && iy_n < (long long)h_in && ix_n >= 0LL && ix_n < (long long)w_in) {
                unsigned long long rel = (unsigned long long)iy_n * w_in + (unsigned long long)ix_n;
                for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                    float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                    atomicAdd(&grad_in_f32[(n * channels + c) * in_hw + rel], g_out);
                }
            }
            fire_store_elem(grad_grid, gid * 2ULL + 0ULL, dtype_code, 0.0f);
            fire_store_elem(grad_grid, gid * 2ULL + 1ULL, dtype_code, 0.0f);
        } else {
            float gix_mult = 0.0f;
            float giy_mult = 0.0f;
            float ix = fire_gs_unnormalize_grad(x, w_in, align_corners, &gix_mult);
            float iy = fire_gs_unnormalize_grad(y, h_in, align_corners, &giy_mult);
            float ix_nw = floorf(ix);
            float iy_nw = floorf(iy);
            float xc[4];
            float yc[4];
            float xcg[4];
            float ycg[4];
            fire_gs_cubic_coeffs(ix - ix_nw, xc);
            fire_gs_cubic_coeffs(iy - iy_nw, yc);
            fire_gs_cubic_coeffs_grad(ix - ix_nw, xcg);
            fire_gs_cubic_coeffs_grad(iy - iy_nw, ycg);
            long long xtaps[4];
            long long ytaps[4];
            for (int k = 0; k < 4; ++k) {
                xtaps[k] = fire_gs_resolve_cubic_tap(ix_nw - 1.0f + (float)k, w_in, pad_mode, align_corners);
                ytaps[k] = fire_gs_resolve_cubic_tap(iy_nw - 1.0f + (float)k, h_in, pad_mode, align_corners);
            }
            float gix = 0.0f;
            float giy = 0.0f;
            for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                unsigned long long gi_base = (n * channels + c) * in_hw;
                unsigned long long in_base = inp_offset + gi_base;
                for (int j = 0; j < 4; ++j) {
                    if (ytaps[j] < 0LL) continue;
                    unsigned long long row = (unsigned long long)ytaps[j] * w_in;
                    for (int i = 0; i < 4; ++i) {
                        if (xtaps[i] < 0LL) continue;
                        unsigned long long rel = row + (unsigned long long)xtaps[i];
                        atomicAdd(&grad_in_f32[gi_base + rel], g_out * xc[i] * yc[j]);
                        float val = fire_load_elem(inp, in_base + rel, dtype_code);
                        gix -= val * xcg[i] * yc[j] * g_out;
                        giy -= val * ycg[j] * xc[i] * g_out;
                    }
                }
            }
            fire_store_elem(grad_grid, gid * 2ULL + 0ULL, dtype_code, gix_mult * gix);
            fire_store_elem(grad_grid, gid * 2ULL + 1ULL, dtype_code, giy_mult * giy);
        }
    } else {
        unsigned long long g_idx = grid_offset + gid * 3ULL;
        float x = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
        float y = fire_load_elem(grid, g_idx + 1ULL, dtype_code);
        float z = fire_load_elem(grid, g_idx + 2ULL, dtype_code);

        float gix_mult = 0.0f;
        float giy_mult = 0.0f;
        float giz_mult = 0.0f;
        float ix = fire_gs_source_index_grad(x, w_in, pad_mode, align_corners, &gix_mult);
        float iy = fire_gs_source_index_grad(y, h_in, pad_mode, align_corners, &giy_mult);
        float iz = fire_gs_source_index_grad(z, d_in, pad_mode, align_corners, &giz_mult);

        unsigned long long in_hw = (unsigned long long)h_in * w_in;
        unsigned long long in_dhw = (unsigned long long)d_in * in_hw;

        if (mode == 0u) {
            long long ix0 = fire_gs_safe_floor(ix, w_in);
            long long iy0 = fire_gs_safe_floor(iy, h_in);
            long long iz0 = fire_gs_safe_floor(iz, d_in);
            long long ds[2] = { iz0, iz0 + 1LL };
            long long hs[2] = { iy0, iy0 + 1LL };
            long long ws[2] = { ix0, ix0 + 1LL };
            float wds[2] = { (float)(iz0 + 1LL) - iz, iz - (float)iz0 };
            float whs[2] = { (float)(iy0 + 1LL) - iy, iy - (float)iy0 };
            float wws[2] = { (float)(ix0 + 1LL) - ix, ix - (float)ix0 };
            float sgn[2] = { -1.0f, 1.0f };

            float gix = 0.0f;
            float giy = 0.0f;
            float giz = 0.0f;
            for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                unsigned long long gi_base = (n * channels + c) * in_dhw;
                unsigned long long in_base = inp_offset + gi_base;
                for (int a = 0; a < 2; ++a) {
                    if (ds[a] < 0LL || ds[a] >= (long long)d_in) continue;
                    unsigned long long d_off = (unsigned long long)ds[a] * in_hw;
                    for (int b = 0; b < 2; ++b) {
                        if (hs[b] < 0LL || hs[b] >= (long long)h_in) continue;
                        unsigned long long dh_off = d_off + (unsigned long long)hs[b] * w_in;
                        for (int k = 0; k < 2; ++k) {
                            if (ws[k] < 0LL || ws[k] >= (long long)w_in) continue;
                            unsigned long long rel = dh_off + (unsigned long long)ws[k];
                            atomicAdd(&grad_in_f32[gi_base + rel], wds[a] * whs[b] * wws[k] * g_out);
                            float v = fire_load_elem(inp, in_base + rel, dtype_code);
                            gix += v * (sgn[k] * whs[b] * wds[a]) * g_out;
                            giy += v * (wws[k] * sgn[b] * wds[a]) * g_out;
                            giz += v * (wws[k] * whs[b] * sgn[a]) * g_out;
                        }
                    }
                }
            }
            fire_store_elem(grad_grid, gid * 3ULL + 0ULL, dtype_code, gix_mult * gix);
            fire_store_elem(grad_grid, gid * 3ULL + 1ULL, dtype_code, giy_mult * giy);
            fire_store_elem(grad_grid, gid * 3ULL + 2ULL, dtype_code, giz_mult * giz);
        } else {
            long long ix_n = fire_gs_safe_nearest(ix, w_in);
            long long iy_n = fire_gs_safe_nearest(iy, h_in);
            long long iz_n = fire_gs_safe_nearest(iz, d_in);
            if (iz_n >= 0LL && iz_n < (long long)d_in && iy_n >= 0LL && iy_n < (long long)h_in && ix_n >= 0LL && ix_n < (long long)w_in) {
                unsigned long long rel = (unsigned long long)iz_n * in_hw + (unsigned long long)iy_n * w_in + (unsigned long long)ix_n;
                for (unsigned long long c = 0ULL; c < (unsigned long long)channels; ++c) {
                    float g_out = fire_load_elem(grad_out, go_offset + (n * channels + c) * out_spatial + spatial, dtype_code);
                    atomicAdd(&grad_in_f32[(n * channels + c) * in_dhw + rel], g_out);
                }
            }
            fire_store_elem(grad_grid, gid * 3ULL + 0ULL, dtype_code, 0.0f);
            fire_store_elem(grad_grid, gid * 3ULL + 1ULL, dtype_code, 0.0f);
            fire_store_elem(grad_grid, gid * 3ULL + 2ULL, dtype_code, 0.0f);
        }
    }
}

extern "C" __global__ void fire_hip_wave12_affine_grid(
    const unsigned char* __restrict__ theta,
    unsigned char* __restrict__ out,
    unsigned long long th_offset,
    unsigned int batch,
    unsigned int depth,
    unsigned int height,
    unsigned int width,
    unsigned int is_5d,
    unsigned int align_corners,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (is_5d != 0u)
        ? ((unsigned long long)batch * depth * height * width)
        : ((unsigned long long)batch * height * width);
    if (gid >= total) return;

    if (is_5d == 0u) {
        unsigned long long w = gid % width;
        unsigned long long tmp = gid / width;
        unsigned long long h = tmp % height;
        unsigned long long n = tmp / height;

        float xw = fire_ag_base_coord(w, width, align_corners);
        float yh = fire_ag_base_coord(h, height, align_corners);
        unsigned long long tb = th_offset + n * 6ULL;
        float t00 = fire_load_elem(theta, tb + 0ULL, dtype_code);
        float t01 = fire_load_elem(theta, tb + 1ULL, dtype_code);
        float t02 = fire_load_elem(theta, tb + 2ULL, dtype_code);
        float t10 = fire_load_elem(theta, tb + 3ULL, dtype_code);
        float t11 = fire_load_elem(theta, tb + 4ULL, dtype_code);
        float t12 = fire_load_elem(theta, tb + 5ULL, dtype_code);

        unsigned long long dst = gid * 2ULL;
        fire_store_elem(out, dst + 0ULL, dtype_code, t00 * xw + t01 * yh + t02);
        fire_store_elem(out, dst + 1ULL, dtype_code, t10 * xw + t11 * yh + t12);
    } else {
        unsigned long long w = gid % width;
        unsigned long long tmp = gid / width;
        unsigned long long h = tmp % height;
        tmp /= height;
        unsigned long long d = tmp % depth;
        unsigned long long n = tmp / depth;

        float xw = fire_ag_base_coord(w, width, align_corners);
        float yh = fire_ag_base_coord(h, height, align_corners);
        float zd = fire_ag_base_coord(d, depth, align_corners);
        unsigned long long tb = th_offset + n * 12ULL;
        unsigned long long dst = gid * 3ULL;
        for (unsigned long long r = 0ULL; r < 3ULL; ++r) {
            unsigned long long rb = tb + r * 4ULL;
            float v = fire_load_elem(theta, rb + 0ULL, dtype_code) * xw
                    + fire_load_elem(theta, rb + 1ULL, dtype_code) * yh
                    + fire_load_elem(theta, rb + 2ULL, dtype_code) * zd
                    + fire_load_elem(theta, rb + 3ULL, dtype_code);
            fire_store_elem(out, dst + r, dtype_code, v);
        }
    }
}

extern "C" __global__ void fire_hip_wave12_cast_f32_to_dtype(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long n,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    fire_store_elem(dst, gid, dtype_code, src[gid]);
}
"#
);

/// 18. Arbitrary-length 1D Complex64/real DFT (`fire_hip_wave12_fft1d`) and CSR SpMM
///     (`fire_hip_wave12_csr_spmm`).
pub const HIP_WAVE12_FFT_SPMM_SRC: &str = concat!(
    hip_dtype_header_str!(),
    hip_wave12_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_wave12_fft1d(
    const unsigned char* __restrict__ x,
    float* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    int input_is_complex,
    int inverse,
    float norm_scale,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * axis_len * inner;
    if (gid >= total || axis_len == 0ULL || inner == 0ULL) return;

    unsigned long long i = gid % inner;
    unsigned long long tmp = gid / inner;
    unsigned long long k = tmp % axis_len;
    unsigned long long o = tmp / axis_len;
    unsigned long long base = x_offset + o * axis_len * inner + i;

    const float TWO_PI = 6.2831853071795865f;
    float sign = (inverse != 0) ? 1.0f : -1.0f;
    float inv_n = 1.0f / (float)axis_len;

    float acc_re = 0.0f;
    float acc_im = 0.0f;
    for (unsigned long long j = 0ULL; j < axis_len; ++j) {
        unsigned long long pos = base + j * inner;
        float x_re;
        float x_im;
        if (input_is_complex != 0) {
            const float* xf = (const float*)x;
            x_re = xf[pos * 2ULL + 0ULL];
            x_im = xf[pos * 2ULL + 1ULL];
        } else {
            x_re = fire_load_elem(x, pos, dtype_code);
            x_im = 0.0f;
        }
        unsigned long long rem = (j * k) % axis_len;
        float angle = sign * TWO_PI * ((float)rem * inv_n);
        float c = cosf(angle);
        float s = sinf(angle);
        acc_re += x_re * c - x_im * s;
        acc_im += x_re * s + x_im * c;
    }

    out[gid * 2ULL + 0ULL] = acc_re * norm_scale;
    out[gid * 2ULL + 1ULL] = acc_im * norm_scale;
}

extern "C" __global__ void fire_hip_wave12_csr_spmm(
    const unsigned char* __restrict__ crow,
    const unsigned char* __restrict__ col,
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ rhs,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long crow_offset,
    unsigned long long col_offset,
    unsigned long long val_offset,
    unsigned long long rhs_offset,
    unsigned long long rhs_stride_r,
    unsigned long long rhs_stride_c,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long nnz,
    int crow_is_i64,
    int col_is_i64,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n == 0ULL) {
        if (gid >= m) return;
        unsigned long long row = gid;
        long long start = fire_w12_load_idx(crow, crow_offset + row, crow_is_i64);
        long long end = fire_w12_load_idx(crow, crow_offset + row + 1ULL, crow_is_i64);
        if (start < 0LL || end < start || (unsigned long long)end > nnz
            || (row == 0ULL && start != 0LL)
            || (row + 1ULL == m && (unsigned long long)end != nnz)) {
            atomicOr(err_flag, 1u);
            return;
        }
        for (long long p = start; p < end; ++p) {
            long long c = fire_w12_load_idx(col, col_offset + (unsigned long long)p, col_is_i64);
            if (c < 0LL || (unsigned long long)c >= k) {
                atomicOr(err_flag, 2u);
                return;
            }
        }
        return;
    }

    unsigned long long total = m * n;
    if (gid >= total) return;

    unsigned long long row = gid / n;
    unsigned long long col_j = gid % n;

    long long start = fire_w12_load_idx(crow, crow_offset + row, crow_is_i64);
    long long end = fire_w12_load_idx(crow, crow_offset + row + 1ULL, crow_is_i64);
    if (start < 0LL || end < start || (unsigned long long)end > nnz
        || (row == 0ULL && start != 0LL)
        || (row + 1ULL == m && (unsigned long long)end != nnz)) {
        atomicOr(err_flag, 1u);
        return;
    }

    float acc = 0.0f;
    for (long long p = start; p < end; ++p) {
        long long c = fire_w12_load_idx(col, col_offset + (unsigned long long)p, col_is_i64);
        if (c < 0LL || (unsigned long long)c >= k) {
            atomicOr(err_flag, 2u);
            return;
        }
        float av = fire_load_elem(values, val_offset + (unsigned long long)p, dtype_code);
        unsigned long long b_pos = rhs_offset + (unsigned long long)c * rhs_stride_r + col_j * rhs_stride_c;
        float bv = fire_load_elem(rhs, b_pos, dtype_code);
        acc += av * bv;
    }
    fire_store_elem(out, gid, dtype_code, acc);
}
"#
);

/// Returns all 18 Wave 12 standalone HIPRTC ROCm C++ `(entry_symbol_name, source)` pairs.
pub fn wave12_kernel_catalog() -> [(&'static str, &'static str); 18] {
    [
        ("fire_hip_wave12_unary_pred", HIP_WAVE12_UNARY_PRED_SRC),
        ("fire_hip_wave12_binary_fused", HIP_WAVE12_BINARY_FUSED_SRC),
        (
            "fire_hip_wave12_logsumexp_fwd",
            HIP_WAVE12_LOGSUMEXP_FWD_SRC,
        ),
        (
            "fire_hip_wave12_logsumexp_bwd",
            HIP_WAVE12_LOGSUMEXP_BWD_SRC,
        ),
        (
            "fire_hip_wave12_amax_amin_fwd",
            HIP_WAVE12_AMAX_AMIN_FWD_SRC,
        ),
        (
            "fire_hip_wave12_amax_amin_bwd",
            HIP_WAVE12_AMAX_AMIN_BWD_SRC,
        ),
        ("fire_hip_wave12_nan_reduce", HIP_WAVE12_NAN_REDUCE_SRC),
        ("fire_hip_wave12_prod_fwd", HIP_WAVE12_PROD_FWD_SRC),
        ("fire_hip_wave12_prod_bwd", HIP_WAVE12_PROD_BWD_SRC),
        (
            "fire_hip_wave12_scatter_reduce_fwd",
            HIP_WAVE12_SCATTER_REDUCE_FWD_SRC,
        ),
        (
            "fire_hip_wave12_scatter_reduce_bwd",
            HIP_WAVE12_SCATTER_REDUCE_BWD_SRC,
        ),
        (
            "fire_hip_wave12_segment_reduce_fwd",
            HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC,
        ),
        (
            "fire_hip_wave12_segment_reduce_bwd",
            HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC,
        ),
        ("fire_hip_wave12_order_stats", HIP_WAVE12_ORDER_STATS_SRC),
        ("fire_hip_wave12_conv3d_fwd", HIP_WAVE12_CONV3D_FWD_SRC),
        (
            "fire_hip_wave12_conv_transpose2d_fwd",
            HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC,
        ),
        (
            "fire_hip_wave12_grid_sample_fwd",
            HIP_WAVE12_GRID_SAMPLE_SRC,
        ),
        ("fire_hip_wave12_fft1d", HIP_WAVE12_FFT_SPMM_SRC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::kernels::{full_kernel_catalog, rocm_kernel_names};
    use std::collections::HashSet;

    fn assert_balanced_delimiters(entry: &str, src: &str) {
        let mut brace_depth: i64 = 0;
        let mut paren_depth: i64 = 0;
        for ch in src.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth -= 1;
                    assert!(
                        brace_depth >= 0,
                        "HIP kernel '{entry}' has unbalanced closing brace"
                    );
                }
                '(' => paren_depth += 1,
                ')' => {
                    paren_depth -= 1;
                    assert!(
                        paren_depth >= 0,
                        "HIP kernel '{entry}' has unbalanced closing paren"
                    );
                }
                _ => {}
            }
        }
        assert_eq!(
            brace_depth, 0,
            "HIP kernel '{entry}' has unclosed braces (depth={brace_depth})"
        );
        assert_eq!(
            paren_depth, 0,
            "HIP kernel '{entry}' has unclosed parens (depth={paren_depth})"
        );
    }

    #[test]
    fn wave12_catalog_has_18_unique_standalone_hiprtc_kernels() {
        let w12 = wave12_kernel_catalog();
        assert_eq!(w12.len(), 18);

        let mut names = HashSet::new();
        for &(entry, src) in &w12 {
            assert!(
                entry.starts_with("fire_hip_wave12_"),
                "Unexpected Wave 12 ROCm kernel entry name '{entry}'"
            );
            assert!(names.insert(entry), "Duplicate Wave 12 kernel '{entry}'");
            assert!(!src.is_empty(), "Empty source for '{entry}'");
            assert!(
                !src.contains("#include"),
                "Wave 12 HIP kernel '{entry}' must have zero #include directives"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "Wave 12 HIP kernel '{entry}' missing signature '{sig}'"
            );
            assert_balanced_delimiters(entry, src);
        }

        // Verify secondary entry points bundled in multi-kernel Wave 12 sources.
        for &(entry, src) in &[
            (
                "fire_hip_wave12_grid_sample_bwd",
                HIP_WAVE12_GRID_SAMPLE_SRC,
            ),
            ("fire_hip_wave12_affine_grid", HIP_WAVE12_GRID_SAMPLE_SRC),
            (
                "fire_hip_wave12_cast_f32_to_dtype",
                HIP_WAVE12_GRID_SAMPLE_SRC,
            ),
            ("fire_hip_wave12_csr_spmm", HIP_WAVE12_FFT_SPMM_SRC),
        ] {
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "Bundled Wave 12 HIP kernel '{entry}' missing signature '{sig}'"
            );
        }
    }

    #[test]
    fn full_rocm_catalog_has_56_unique_balanced_standalone_kernels() {
        let full = full_kernel_catalog();
        assert_eq!(full.len(), 56);
        let names = rocm_kernel_names();
        assert_eq!(names.len(), 56);

        let mut unique = HashSet::new();
        for &(entry, src) in full {
            assert!(
                unique.insert(entry),
                "Duplicate kernel entry '{entry}' in full_kernel_catalog"
            );
            assert!(
                !src.contains("#include"),
                "Kernel '{entry}' in full_kernel_catalog must not contain #include"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "Kernel '{entry}' missing expected signature '{sig}'"
            );
            assert_balanced_delimiters(entry, src);
        }
    }
}
