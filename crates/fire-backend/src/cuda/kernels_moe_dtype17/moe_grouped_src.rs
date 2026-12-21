//! Standalone NVRTC CUDA C++ kernels for MoE grouped GEMM forward, scaled, and backward.

use super::cuda_wave13_float_helpers_str;
use crate::cuda::kernels::cuda_dtype_header_str;

// 10. MoE Grouped GEMM Forward + Scaled + Backward (`grouped_mm_kernel`)

/// Standalone NVRTC CUDA module for MoE grouped GEMM (`grouped_mm_kernel`) supporting all 4
/// PyTorch rank modes (`0=3D×3D`, `1=2D×3D`, `2=3D×2D`, `3=2D×2D`), `I32`/`I64` `offs`,
/// optional `bias`, optional `scale_a`/`scale_b`, plus bundled companion backward entry points
/// (`grouped_mm_bwd_a_kernel`, `grouped_mm_bwd_b_kernel`, `grouped_mm_bwd_bias_kernel`).
pub const CUDA_WAVE13_GROUPED_MM_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    r#"
__device__ __forceinline__ unsigned long long fire_gmm_read_off(
    const unsigned char* offs,
    unsigned long long off_base,
    unsigned long long idx,
    int offs_is_i64
) {
    if (offs_is_i64 != 0) {
        long long v = ((const long long*)offs)[off_base + idx];
        return (v > 0LL) ? (unsigned long long)v : 0ULL;
    }
    int v = ((const int*)offs)[off_base + idx];
    return (v > 0) ? (unsigned long long)v : 0ULL;
}

__device__ __forceinline__ unsigned long long fire_gmm_find_group(
    const unsigned char* offs,
    unsigned long long off_base,
    unsigned long long groups,
    int offs_is_i64,
    unsigned long long coord
) {
    unsigned long long lo = 0ULL;
    unsigned long long hi = groups;
    while (lo < hi) {
        unsigned long long mid = lo + ((hi - lo) >> 1ULL);
        unsigned long long end_v = fire_gmm_read_off(offs, off_base, mid, offs_is_i64);
        if (coord < end_v) {
            hi = mid;
        } else {
            lo = mid + 1ULL;
        }
    }
    return lo;
}

__device__ __forceinline__ double fire_gmm_read_scale(
    const unsigned char* buf,
    unsigned long long base_off,
    unsigned int mode,
    unsigned long long g_stride,
    unsigned long long a_stride,
    unsigned long long g_idx,
    unsigned long long axis_idx,
    int dt
) {
    if (mode == 0u || buf == 0) return 1.0;
    unsigned long long idx = base_off;
    if (mode == 2u) idx += g_idx * g_stride;
    else if (mode == 3u) idx += axis_idx * a_stride;
    else if (mode == 4u) idx += g_idx * g_stride + axis_idx * a_stride;
    return fire_w13_load_f64(buf, idx, dt);
}

__device__ __forceinline__ double fire_gmm_read_bias(
    const unsigned char* buf,
    unsigned long long base_off,
    unsigned int mode,
    unsigned long long g_stride,
    unsigned long long n_stride,
    unsigned long long g_idx,
    unsigned long long c_idx,
    int dt
) {
    if (mode == 0u || buf == 0) return 0.0;
    unsigned long long idx = base_off;
    if (mode == 1u) idx += g_idx * g_stride + c_idx * n_stride;
    else if (mode == 2u) idx += c_idx * n_stride;
    else if (mode == 3u) idx += g_idx * g_stride;
    return fire_w13_load_f64(buf, idx, dt);
}

extern "C" __global__ void grouped_mm_kernel(
    const unsigned char* __restrict__ mat_a,
    const unsigned char* __restrict__ mat_b,
    const unsigned char* __restrict__ offs,
    const unsigned char* __restrict__ bias,
    const unsigned char* __restrict__ scale_a,
    const unsigned char* __restrict__ scale_b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long offs_off,
    unsigned long long bias_off,
    unsigned long long sa_off,
    unsigned long long sb_off,
    unsigned int mode,
    unsigned long long groups,
    unsigned long long dim_m,
    unsigned long long dim_k,
    unsigned long long dim_n,
    int offs_is_i64,
    unsigned int bias_mode,
    unsigned long long bias_gs,
    unsigned long long bias_ns,
    unsigned int sa_mode,
    unsigned long long sa_gs,
    unsigned long long sa_as,
    unsigned int sb_mode,
    unsigned long long sb_gs,
    unsigned long long sb_as,
    int a_dt,
    int b_dt,
    int out_dt,
    int bias_dt,
    int sa_dt,
    int sb_dt
) {
    unsigned long long total = (mode == 0u || mode == 3u)
        ? (groups * dim_m * dim_n)
        : (dim_m * dim_n);
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        double acc = 0.0;
        unsigned long long g_idx = 0ULL;
        unsigned long long r_idx = 0ULL;
        unsigned long long c_idx = 0ULL;

        if (mode == 0u) {
            c_idx = gid % dim_n;
            unsigned long long tmp = gid / dim_n;
            r_idx = tmp % dim_m;
            g_idx = tmp / dim_m;
            unsigned long long a_row = (g_idx * dim_m + r_idx) * dim_k;
            unsigned long long b_grp = g_idx * dim_k * dim_n;
            for (unsigned long long p = 0ULL; p < dim_k; ++p) {
                double va = fire_w13_load_f64(mat_a, a_off + a_row + p, a_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + b_grp + p * dim_n + c_idx, b_dt);
                acc += va * vb;
            }
        } else if (mode == 1u) {
            r_idx = gid / dim_n;
            c_idx = gid - r_idx * dim_n;
            g_idx = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, r_idx);
            if (g_idx >= groups) {
                fire_w13_store_f64(out, gid, out_dt, 0.0);
                continue;
            }
            unsigned long long a_row = r_idx * dim_k;
            unsigned long long b_grp = g_idx * dim_k * dim_n;
            for (unsigned long long p = 0ULL; p < dim_k; ++p) {
                double va = fire_w13_load_f64(mat_a, a_off + a_row + p, a_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + b_grp + p * dim_n + c_idx, b_dt);
                acc += va * vb;
            }
        } else if (mode == 2u) {
            r_idx = gid / dim_n;
            c_idx = gid - r_idx * dim_n;
            g_idx = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, c_idx);
            if (g_idx >= groups) {
                fire_w13_store_f64(out, gid, out_dt, 0.0);
                continue;
            }
            unsigned long long a_row = (g_idx * dim_m + r_idx) * dim_k;
            for (unsigned long long p = 0ULL; p < dim_k; ++p) {
                double va = fire_w13_load_f64(mat_a, a_off + a_row + p, a_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + p * dim_n + c_idx, b_dt);
                acc += va * vb;
            }
        } else {
            c_idx = gid % dim_n;
            unsigned long long tmp = gid / dim_n;
            r_idx = tmp % dim_m;
            g_idx = tmp / dim_m;
            unsigned long long k_start = (g_idx == 0ULL)
                ? 0ULL
                : fire_gmm_read_off(offs, offs_off, g_idx - 1ULL, offs_is_i64);
            unsigned long long k_end = fire_gmm_read_off(offs, offs_off, g_idx, offs_is_i64);
            unsigned long long a_row = r_idx * dim_k;
            for (unsigned long long p = k_start; p < k_end; ++p) {
                double va = fire_w13_load_f64(mat_a, a_off + a_row + p, a_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + p * dim_n + c_idx, b_dt);
                acc += va * vb;
            }
        }

        double sc_a = fire_gmm_read_scale(scale_a, sa_off, sa_mode, sa_gs, sa_as, g_idx, r_idx, sa_dt);
        double sc_b = fire_gmm_read_scale(scale_b, sb_off, sb_mode, sb_gs, sb_as, g_idx, c_idx, sb_dt);
        double bv = fire_gmm_read_bias(bias, bias_off, bias_mode, bias_gs, bias_ns, g_idx, c_idx, bias_dt);
        fire_w13_store_f64(out, gid, out_dt, acc * (sc_a * sc_b) + bv);
    }
}

extern "C" __global__ void grouped_mm_bwd_a_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ mat_b,
    const unsigned char* __restrict__ offs,
    unsigned char* __restrict__ grad_a,
    unsigned long long go_off,
    unsigned long long b_off,
    unsigned long long offs_off,
    unsigned int mode,
    unsigned long long groups,
    unsigned long long dim_m,
    unsigned long long dim_k,
    unsigned long long dim_n,
    int offs_is_i64,
    int go_dt,
    int b_dt,
    int out_dt
) {
    unsigned long long total = (mode == 0u || mode == 2u)
        ? (groups * dim_m * dim_k)
        : (dim_m * dim_k);
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        double acc = 0.0;
        if (mode == 0u) {
            unsigned long long p = gid % dim_k;
            unsigned long long tmp = gid / dim_k;
            unsigned long long r = tmp % dim_m;
            unsigned long long g = tmp / dim_m;
            unsigned long long go_row = (g * dim_m + r) * dim_n;
            unsigned long long b_row = (g * dim_k + p) * dim_n;
            for (unsigned long long c = 0ULL; c < dim_n; ++c) {
                double gv = fire_w13_load_f64(grad_out, go_off + go_row + c, go_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + b_row + c, b_dt);
                acc += gv * vb;
            }
        } else if (mode == 1u) {
            unsigned long long r = gid / dim_k;
            unsigned long long p = gid - r * dim_k;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, r);
            if (g < groups) {
                unsigned long long go_row = r * dim_n;
                unsigned long long b_row = (g * dim_k + p) * dim_n;
                for (unsigned long long c = 0ULL; c < dim_n; ++c) {
                    double gv = fire_w13_load_f64(grad_out, go_off + go_row + c, go_dt);
                    double vb = fire_w13_load_f64(mat_b, b_off + b_row + c, b_dt);
                    acc += gv * vb;
                }
            }
        } else if (mode == 2u) {
            unsigned long long p = gid % dim_k;
            unsigned long long tmp = gid / dim_k;
            unsigned long long r = tmp % dim_m;
            unsigned long long g = tmp / dim_m;
            unsigned long long c_start = (g == 0ULL)
                ? 0ULL
                : fire_gmm_read_off(offs, offs_off, g - 1ULL, offs_is_i64);
            unsigned long long c_end = fire_gmm_read_off(offs, offs_off, g, offs_is_i64);
            unsigned long long go_row = r * dim_n;
            unsigned long long b_row = p * dim_n;
            for (unsigned long long c = c_start; c < c_end; ++c) {
                double gv = fire_w13_load_f64(grad_out, go_off + go_row + c, go_dt);
                double vb = fire_w13_load_f64(mat_b, b_off + b_row + c, b_dt);
                acc += gv * vb;
            }
        } else {
            unsigned long long r = gid / dim_k;
            unsigned long long p = gid - r * dim_k;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, p);
            if (g < groups) {
                unsigned long long go_row = (g * dim_m + r) * dim_n;
                unsigned long long b_row = p * dim_n;
                for (unsigned long long c = 0ULL; c < dim_n; ++c) {
                    double gv = fire_w13_load_f64(grad_out, go_off + go_row + c, go_dt);
                    double vb = fire_w13_load_f64(mat_b, b_off + b_row + c, b_dt);
                    acc += gv * vb;
                }
            }
        }
        fire_w13_store_f64(grad_a, gid, out_dt, acc);
    }
}

extern "C" __global__ void grouped_mm_bwd_b_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ mat_a,
    const unsigned char* __restrict__ offs,
    unsigned char* __restrict__ grad_b,
    unsigned long long go_off,
    unsigned long long a_off,
    unsigned long long offs_off,
    unsigned int mode,
    unsigned long long groups,
    unsigned long long dim_m,
    unsigned long long dim_k,
    unsigned long long dim_n,
    int offs_is_i64,
    int go_dt,
    int a_dt,
    int out_dt
) {
    unsigned long long total = (mode == 0u || mode == 1u)
        ? (groups * dim_k * dim_n)
        : (dim_k * dim_n);
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        double acc = 0.0;
        if (mode == 0u) {
            unsigned long long c = gid % dim_n;
            unsigned long long tmp = gid / dim_n;
            unsigned long long p = tmp % dim_k;
            unsigned long long g = tmp / dim_k;
            for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                double va = fire_w13_load_f64(mat_a, a_off + (g * dim_m + r) * dim_k + p, a_dt);
                double gv = fire_w13_load_f64(grad_out, go_off + (g * dim_m + r) * dim_n + c, go_dt);
                acc += va * gv;
            }
        } else if (mode == 1u) {
            unsigned long long c = gid % dim_n;
            unsigned long long tmp = gid / dim_n;
            unsigned long long p = tmp % dim_k;
            unsigned long long g = tmp / dim_k;
            unsigned long long r_start = (g == 0ULL)
                ? 0ULL
                : fire_gmm_read_off(offs, offs_off, g - 1ULL, offs_is_i64);
            unsigned long long r_end = fire_gmm_read_off(offs, offs_off, g, offs_is_i64);
            for (unsigned long long r = r_start; r < r_end; ++r) {
                double va = fire_w13_load_f64(mat_a, a_off + r * dim_k + p, a_dt);
                double gv = fire_w13_load_f64(grad_out, go_off + r * dim_n + c, go_dt);
                acc += va * gv;
            }
        } else if (mode == 2u) {
            unsigned long long p = gid / dim_n;
            unsigned long long c = gid - p * dim_n;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, c);
            if (g < groups) {
                for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                    double va = fire_w13_load_f64(mat_a, a_off + (g * dim_m + r) * dim_k + p, a_dt);
                    double gv = fire_w13_load_f64(grad_out, go_off + r * dim_n + c, go_dt);
                    acc += va * gv;
                }
            }
        } else {
            unsigned long long p = gid / dim_n;
            unsigned long long c = gid - p * dim_n;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, p);
            if (g < groups) {
                for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                    double va = fire_w13_load_f64(mat_a, a_off + r * dim_k + p, a_dt);
                    double gv = fire_w13_load_f64(grad_out, go_off + (g * dim_m + r) * dim_n + c, go_dt);
                    acc += va * gv;
                }
            }
        }
        fire_w13_store_f64(grad_b, gid, out_dt, acc);
    }
}

extern "C" __global__ void grouped_mm_bwd_bias_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ offs,
    unsigned char* __restrict__ grad_bias,
    unsigned long long go_off,
    unsigned long long offs_off,
    unsigned int mode,
    unsigned long long groups,
    unsigned long long dim_m,
    unsigned long long dim_n,
    int offs_is_i64,
    int go_dt,
    int out_dt
) {
    unsigned long long total = (mode == 2u) ? dim_n : (groups * dim_n);
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        double acc = 0.0;
        if (mode == 0u || mode == 3u) {
            unsigned long long g = gid / dim_n;
            unsigned long long c = gid - g * dim_n;
            for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                acc += fire_w13_load_f64(grad_out, go_off + (g * dim_m + r) * dim_n + c, go_dt);
            }
        } else if (mode == 1u) {
            unsigned long long g = gid / dim_n;
            unsigned long long c = gid - g * dim_n;
            unsigned long long r_start = (g == 0ULL)
                ? 0ULL
                : fire_gmm_read_off(offs, offs_off, g - 1ULL, offs_is_i64);
            unsigned long long r_end = fire_gmm_read_off(offs, offs_off, g, offs_is_i64);
            for (unsigned long long r = r_start; r < r_end; ++r) {
                acc += fire_w13_load_f64(grad_out, go_off + r * dim_n + c, go_dt);
            }
        } else {
            unsigned long long c = gid;
            unsigned long long g = fire_gmm_find_group(offs, offs_off, groups, offs_is_i64, c);
            if (g < groups) {
                for (unsigned long long r = 0ULL; r < dim_m; ++r) {
                    acc += fire_w13_load_f64(grad_out, go_off + r * dim_n + c, go_dt);
                }
            }
        }
        fire_w13_store_f64(grad_bias, gid, out_dt, acc);
    }
}
"#
);
