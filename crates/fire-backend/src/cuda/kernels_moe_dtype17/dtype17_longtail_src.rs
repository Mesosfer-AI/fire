//! Standalone NVRTC CUDA C++ kernels for N-D Kronecker product, 1D unfold view backward,
//! Lp renorm, hardshrink, and 17-dtype cast/copy/integer/compare/reduce/where/gather ops.

use super::{cuda_wave13_dtype17_helpers_str, cuda_wave13_float_helpers_str};
use crate::cuda::kernels::cuda_dtype_header_str;

// 11. N-D Kronecker Product & 1D Unfold View Backward (`kron_nd_kernel`)

/// Standalone NVRTC CUDA module for N-D Kronecker product (`kron_nd_kernel`, all 17 dtypes)
/// and race-free gather-by-input-element `unfold1d_view_backward_kernel` (all float + complex dtypes).
pub const CUDA_WAVE13_KRON_ND_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    r#"
extern "C" __global__ void kron_nd_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    const unsigned long long* __restrict__ meta,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long out_numel,
    unsigned int max_rank,
    int a_dt,
    int b_dt,
    int out_dt
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < out_numel;
         gid += step) {
        unsigned long long rem = gid;
        unsigned long long a_idx = a_off;
        unsigned long long b_idx = b_off;
        for (int d = (int)max_rank - 1; d >= 0; --d) {
            unsigned long long od = meta[(unsigned int)d];
            unsigned long long coord = rem % od;
            rem /= od;
            unsigned long long bd = meta[max_rank * 2u + (unsigned int)d];
            unsigned long long a_coord = coord / bd;
            unsigned long long b_coord = coord - a_coord * bd;
            a_idx += a_coord * meta[max_rank + (unsigned int)d];
            b_idx += b_coord * meta[max_rank * 3u + (unsigned int)d];
        }

        if (fire_dt17_is_complex(out_dt) != 0) {
            double ar = fire_dt17_load_real_f64(a, a_idx, a_dt);
            double ai = fire_dt17_load_imag_f64(a, a_idx, a_dt);
            double br = fire_dt17_load_real_f64(b, b_idx, b_dt);
            double bi = fire_dt17_load_imag_f64(b, b_idx, b_dt);
            fire_dt17_store_complex_f64(out, gid, out_dt, ar * br - ai * bi, ar * bi + ai * br);
        } else if (fire_dt17_is_float(out_dt) != 0) {
            double va = fire_dt17_load_real_f64(a, a_idx, a_dt);
            double vb = fire_dt17_load_real_f64(b, b_idx, b_dt);
            fire_dt17_store_from_f64(out, gid, out_dt, va * vb);
        } else if (out_dt == 6) {
            unsigned long long va = fire_dt17_load_u64(a, a_idx, a_dt);
            unsigned long long vb = fire_dt17_load_u64(b, b_idx, b_dt);
            out[gid] = (va != 0ULL && vb != 0ULL) ? (unsigned char)1u : (unsigned char)0u;
        } else {
            unsigned long long va = fire_dt17_load_u64(a, a_idx, a_dt);
            unsigned long long vb = fire_dt17_load_u64(b, b_idx, b_dt);
            fire_dt17_store_from_u64(out, gid, out_dt, va * vb);
        }
    }
}

extern "C" __global__ void unfold1d_view_backward_kernel(
    const unsigned char* __restrict__ grad_out,
    unsigned char* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long outer,
    unsigned long long in_dim_len,
    unsigned long long inner,
    unsigned long long num_windows,
    unsigned long long win_size,
    unsigned long long win_step,
    int dt17
) {
    unsigned long long total = outer * in_dim_len * inner;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_cplx = fire_dt17_is_complex(dt17);

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long i = gid % inner;
        unsigned long long tmp = gid / inner;
        unsigned long long d_idx = tmp % in_dim_len;
        unsigned long long o = tmp / in_dim_len;

        double acc_re = 0.0;
        double acc_im = 0.0;
        if (win_size > 0ULL && num_windows > 0ULL) {
            unsigned long long w_start = (d_idx + 1ULL > win_size)
                ? ((d_idx - win_size + win_step) / win_step)
                : 0ULL;
            unsigned long long w_end = d_idx / win_step + 1ULL;
            if (w_end > num_windows) w_end = num_windows;
            for (unsigned long long w = w_start; w < w_end; ++w) {
                unsigned long long base_d = w * win_step;
                if (d_idx < base_d || d_idx >= base_d + win_size) continue;
                unsigned long long k = d_idx - base_d;
                unsigned long long g_idx = (((o * num_windows + w) * inner + i) * win_size) + k;
                acc_re += fire_dt17_load_real_f64(grad_out, go_off + g_idx, dt17);
                if (is_cplx != 0) {
                    acc_im += fire_dt17_load_imag_f64(grad_out, go_off + g_idx, dt17);
                }
            }
        }
        if (is_cplx != 0) {
            fire_dt17_store_complex_f64(grad_in, gid, dt17, acc_re, acc_im);
        } else {
            fire_dt17_store_from_f64(grad_in, gid, dt17, acc_re);
        }
    }
}
"#
);

// 12. Renorm Lp + Hardshrink Fwd/Bwd + 17-DType Ops (`renorm_lp_kernel`)

/// Standalone NVRTC CUDA module for sub-tensor Lp norm clamping (`renorm_lp_kernel` &
/// `renorm_lp_bwd_kernel`), `hardshrink_fwd_kernel` & `hardshrink_bwd_kernel`, plus the full
/// 17-dtype CUDA primitives (`cast_17dtype_kernel`, `contiguous_copy_17dtype_kernel`,
/// `int17_unary_kernel`, `int17_binary_kernel`, `int17_bitwise_kernel`, `int17_compare_kernel`,
/// `int17_reduce_kernel`, `int17_pred_kernel`, `int17_where_kernel`, `int17_gather_kernel`,
/// `int17_index_select_kernel`).
pub const CUDA_WAVE13_RENORM_LP_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_wave13_float_helpers_str!(),
    cuda_wave13_dtype17_helpers_str!(),
    r#"
__device__ __forceinline__ double fire_w13_sign_f64(double x) {
    if (fire_w13_isnan_f64(x) != 0) return x;
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0;
}

__device__ __forceinline__ double fire_w13_slice_pnorm(
    const unsigned char* x,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    unsigned long long slice_i,
    double p,
    int dtype_code
) {
    double max_abs = 0.0;
    int has_nan = 0;
    for (unsigned long long o = 0ULL; o < outer; ++o) {
        unsigned long long base = (o * axis_len + slice_i) * inner;
        for (unsigned long long k = 0ULL; k < inner; ++k) {
            double v = fire_w13_load_f64(x, x_off + base + k, dtype_code);
            if (fire_w13_isnan_f64(v) != 0) {
                has_nan = 1;
            } else {
                double a = fabs(v);
                if (a > max_abs) max_abs = a;
            }
        }
    }
    if (has_nan != 0) return fire_w13_nan_f64();
    if (fire_w13_isinf_f64(p) != 0 || max_abs == 0.0 || fire_w13_isinf_f64(max_abs) != 0) {
        return max_abs;
    }
    if (p == 1.0) {
        double sum = 0.0;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                sum += fabs(fire_w13_load_f64(x, x_off + base + k, dtype_code));
            }
        }
        return sum;
    }
    if (p == 2.0) {
        double sum_sq = 0.0;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                double sc = fabs(fire_w13_load_f64(x, x_off + base + k, dtype_code)) / max_abs;
                sum_sq += sc * sc;
            }
        }
        return max_abs * sqrt(sum_sq);
    }
    double sum_p = 0.0;
    for (unsigned long long o = 0ULL; o < outer; ++o) {
        unsigned long long base = (o * axis_len + slice_i) * inner;
        for (unsigned long long k = 0ULL; k < inner; ++k) {
            double sc = fabs(fire_w13_load_f64(x, x_off + base + k, dtype_code)) / max_abs;
            sum_p += pow(sc, p);
        }
    }
    return max_abs * pow(sum_p, 1.0 / p);
}

extern "C" __global__ void renorm_lp_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    double p,
    double maxnorm,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long slice_i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         slice_i < axis_len;
         slice_i += step) {
        double norm = fire_w13_slice_pnorm(x, x_off, outer, axis_len, inner, slice_i, p, dtype_code);
        double scale = (norm > maxnorm) ? (maxnorm / (norm + 1.0e-7)) : 1.0;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                double v = fire_w13_load_f64(x, x_off + base + k, dtype_code);
                fire_w13_store_f64(out, base + k, dtype_code, v * scale);
            }
        }
    }
}

extern "C" __global__ void renorm_lp_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis_len,
    unsigned long long inner,
    double p,
    double maxnorm,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int p_is_inf = fire_w13_isinf_f64(p);
    for (unsigned long long slice_i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         slice_i < axis_len;
         slice_i += step) {
        double norm = fire_w13_slice_pnorm(x, x_off, outer, axis_len, inner, slice_i, p, dtype_code);
        if (fire_w13_isnan_f64(norm) != 0 || norm <= maxnorm) {
            for (unsigned long long o = 0ULL; o < outer; ++o) {
                unsigned long long base = (o * axis_len + slice_i) * inner;
                for (unsigned long long k = 0ULL; k < inner; ++k) {
                    double gv = fire_w13_load_f64(grad_out, go_off + base + k, dtype_code);
                    fire_w13_store_f64(grad_in, base + k, dtype_code, gv);
                }
            }
            continue;
        }
        double dot_gx = 0.0;
        unsigned long long inf_ties = 0ULL;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                double gv = fire_w13_load_f64(grad_out, go_off + base + k, dtype_code);
                double xv = fire_w13_load_f64(x, x_off + base + k, dtype_code);
                dot_gx += gv * xv;
                if (p_is_inf != 0 && (fabs(xv) == norm || fire_w13_isnan_f64(xv) != 0)) {
                    inf_ties += 1ULL;
                }
            }
        }
        double invnorm = 1.0 / (norm + 1.0e-7);
        double scale = maxnorm * invnorm;
        for (unsigned long long o = 0ULL; o < outer; ++o) {
            unsigned long long base = (o * axis_len + slice_i) * inner;
            for (unsigned long long k = 0ULL; k < inner; ++k) {
                double gv = fire_w13_load_f64(grad_out, go_off + base + k, dtype_code);
                double xv = fire_w13_load_f64(x, x_off + base + k, dtype_code);
                double nb = 0.0;
                if (p == 1.0) {
                    nb = fire_w13_sign_f64(xv) * dot_gx;
                } else if (p == 2.0) {
                    nb = (norm == 0.0) ? 0.0 : (dot_gx * (xv / norm));
                } else if (p_is_inf != 0) {
                    if ((fabs(xv) == norm || fire_w13_isnan_f64(xv) != 0) && inf_ties > 0ULL) {
                        nb = fire_w13_sign_f64(xv) * (dot_gx / (double)inf_ties);
                    }
                } else if (xv != 0.0 && norm != 0.0) {
                    nb = fire_w13_sign_f64(xv) * pow(fabs(xv) / norm, p - 1.0) * dot_gx;
                }
                double dx = scale * (gv - invnorm * nb);
                fire_w13_store_f64(grad_in, base + k, dtype_code, dx);
            }
        }
    }
}

extern "C" __global__ void hardshrink_fwd_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    double lambd,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        double v = fire_w13_load_f64(x, x_off + gid, dtype_code);
        double res = (v >= -lambd && v <= lambd) ? 0.0 : v;
        fire_w13_store_f64(out, gid, dtype_code, res);
    }
}

extern "C" __global__ void hardshrink_bwd_kernel(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long n,
    double lambd,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        double g = fire_w13_load_f64(grad_out, go_off + gid, dtype_code);
        double v = fire_w13_load_f64(x, x_off + gid, dtype_code);
        double res = (v >= -lambd && v <= lambd) ? 0.0 : g;
        fire_w13_store_f64(grad_in, gid, dtype_code, res);
    }
}

extern "C" __global__ void cast_17dtype_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    const unsigned long long* __restrict__ meta,
    unsigned long long src_off,
    unsigned long long n,
    unsigned int rank,
    int is_contig,
    int src_dt,
    int dst_dt
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        unsigned long long s_idx = src_off + gid;
        if (is_contig == 0 && rank > 0u) {
            unsigned long long rem = gid;
            s_idx = src_off;
            for (int d = (int)rank - 1; d >= 0; --d) {
                unsigned long long dim_d = meta[(unsigned int)d];
                unsigned long long coord = rem % dim_d;
                rem /= dim_d;
                s_idx += coord * meta[rank + (unsigned int)d];
            }
        }
        if (fire_dt17_is_complex(src_dt) != 0) {
            double re = fire_dt17_load_real_f64(src, s_idx, src_dt);
            double im = fire_dt17_load_imag_f64(src, s_idx, src_dt);
            if (fire_dt17_is_complex(dst_dt) != 0) {
                fire_dt17_store_complex_f64(dst, gid, dst_dt, re, im);
            } else if (dst_dt == 6) {
                dst[gid] = (re != 0.0 || im != 0.0) ? (unsigned char)1u : (unsigned char)0u;
            } else {
                fire_dt17_store_from_f64(dst, gid, dst_dt, re);
            }
        } else if (fire_dt17_is_float(src_dt) != 0) {
            double v = fire_dt17_load_real_f64(src, s_idx, src_dt);
            fire_dt17_store_from_f64(dst, gid, dst_dt, v);
        } else if (fire_dt17_is_unsigned_int(src_dt) != 0) {
            unsigned long long v = fire_dt17_load_u64(src, s_idx, src_dt);
            fire_dt17_store_from_u64(dst, gid, dst_dt, v);
        } else {
            long long v = fire_dt17_load_i64(src, s_idx, src_dt);
            fire_dt17_store_from_i64(dst, gid, dst_dt, v);
        }
    }
}

extern "C" __global__ void contiguous_copy_17dtype_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    const unsigned long long* __restrict__ meta,
    unsigned long long src_off,
    unsigned long long n,
    unsigned int rank,
    unsigned int elem_bytes
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        unsigned long long s_idx = src_off;
        if (rank > 0u) {
            unsigned long long rem = gid;
            for (int d = (int)rank - 1; d >= 0; --d) {
                unsigned long long dim_d = meta[(unsigned int)d];
                unsigned long long coord = rem % dim_d;
                rem /= dim_d;
                s_idx += coord * meta[rank + (unsigned int)d];
            }
        }
        unsigned long long sb = s_idx * (unsigned long long)elem_bytes;
        unsigned long long db = gid * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            dst[db + k] = src[sb + k];
        }
    }
}

extern "C" __global__ void int17_unary_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    unsigned int op_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        if (is_u != 0) {
            unsigned long long v = fire_dt17_load_u64(x, x_off + gid, dt17);
            unsigned long long r = v;
            if (op_code == 0u) r = (unsigned long long)(0ULL - v);
            else if (op_code == 1u || op_code == 8u) r = v;
            else if (op_code == 13u) r = v * v;
            else if (op_code == 28u) r = (v > 0ULL) ? 1ULL : 0ULL;
            fire_dt17_store_from_u64(out, gid, dt17, r);
        } else {
            long long v = fire_dt17_load_i64(x, x_off + gid, dt17);
            long long r = v;
            if (op_code == 0u) r = (long long)(0ULL - (unsigned long long)v);
            else if (op_code == 1u) r = (v < 0LL) ? (long long)(0ULL - (unsigned long long)v) : v;
            else if (op_code == 8u) r = (v > 0LL) ? v : 0LL;
            else if (op_code == 13u) r = (long long)((unsigned long long)v * (unsigned long long)v);
            else if (op_code == 28u) r = (v > 0LL) ? 1LL : ((v < 0LL) ? -1LL : 0LL);
            fire_dt17_store_from_i64(out, gid, dt17, r);
        }
    }
}

extern "C" __global__ void int17_binary_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        if (is_u != 0) {
            unsigned long long av = fire_dt17_load_u64(a, a_off + gid, dt17);
            unsigned long long bv = fire_dt17_load_u64(b, b_off + gid, dt17);
            unsigned long long r = 0ULL;
            if (op_code == 0u) r = av + bv;
            else if (op_code == 1u) r = av - bv;
            else if (op_code == 2u) r = av * bv;
            else if (op_code == 3u) r = (bv != 0ULL) ? (av / bv) : 0ULL;
            else if (op_code == 4u) r = (av > bv) ? av : bv;
            else r = (av < bv) ? av : bv;
            fire_dt17_store_from_u64(out, gid, dt17, r);
        } else {
            long long av = fire_dt17_load_i64(a, a_off + gid, dt17);
            long long bv = fire_dt17_load_i64(b, b_off + gid, dt17);
            long long r = 0LL;
            if (op_code == 0u) r = (long long)((unsigned long long)av + (unsigned long long)bv);
            else if (op_code == 1u) r = (long long)((unsigned long long)av - (unsigned long long)bv);
            else if (op_code == 2u) r = (long long)((unsigned long long)av * (unsigned long long)bv);
            else if (op_code == 3u) {
                if (bv == 0LL) r = 0LL;
                else if (av == (-9223372036854775807LL - 1LL) && bv == -1LL) r = av;
                else r = av / bv;
            } else if (op_code == 4u) r = (av > bv) ? av : bv;
            else r = (av < bv) ? av : bv;
            fire_dt17_store_from_i64(out, gid, dt17, r);
        }
    }
}

extern "C" __global__ void int17_bitwise_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    unsigned int bits = 64u;
    if (dt17 == 4 || dt17 == 5 || dt17 == 6) bits = 8u;
    else if (dt17 == 13 || dt17 == 14) bits = 16u;
    else if (dt17 == 3 || dt17 == 15) bits = 32u;
    unsigned long long mask = (bits == 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << bits) - 1ULL);
    int is_u = fire_dt17_is_unsigned_int(dt17);

    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        if (dt17 == 6) {
            unsigned char av = (a[a_off + gid] != 0u) ? 1u : 0u;
            unsigned char bv = (b != 0 && b[b_off + gid] != 0u) ? 1u : 0u;
            unsigned char r = 0u;
            if (op_code == 0u) r = (unsigned char)(av & bv);
            else if (op_code == 1u) r = (unsigned char)(av | bv);
            else if (op_code == 2u) r = (unsigned char)(av ^ bv);
            else if (op_code == 3u) r = (av == 0u) ? 1u : 0u;
            out[gid] = r;
            continue;
        }
        unsigned long long au = fire_dt17_load_u64(a, a_off + gid, dt17) & mask;
        unsigned long long bu = (b != 0) ? (fire_dt17_load_u64(b, b_off + gid, dt17) & mask) : 0ULL;
        if (op_code == 0u) {
            fire_dt17_store_from_u64(out, gid, dt17, (au & bu) & mask);
        } else if (op_code == 1u) {
            fire_dt17_store_from_u64(out, gid, dt17, (au | bu) & mask);
        } else if (op_code == 2u) {
            fire_dt17_store_from_u64(out, gid, dt17, (au ^ bu) & mask);
        } else if (op_code == 3u) {
            fire_dt17_store_from_u64(out, gid, dt17, (~au) & mask);
        } else if (op_code == 4u) {
            unsigned long long res = (bu < (unsigned long long)bits) ? ((au << bu) & mask) : 0ULL;
            fire_dt17_store_from_u64(out, gid, dt17, res);
        } else if (op_code == 6u || is_u != 0) {
            unsigned long long res = (bu < (unsigned long long)bits) ? (au >> bu) : 0ULL;
            fire_dt17_store_from_u64(out, gid, dt17, res);
        } else {
            long long ai = fire_dt17_load_i64(a, a_off + gid, dt17);
            long long bi = (b != 0) ? fire_dt17_load_i64(b, b_off + gid, dt17) : 0LL;
            long long res = 0LL;
            if (bi >= 0LL && bi < (long long)bits) {
                res = ai >> (unsigned int)bi;
            } else if (ai < 0LL) {
                res = -1LL;
            }
            fire_dt17_store_from_i64(out, gid, dt17, res);
        }
    }
}

extern "C" __global__ void int17_compare_kernel(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int cmp_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_flt = fire_dt17_is_float(dt17);
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        int res = 0;
        if (is_flt != 0) {
            double av = fire_dt17_load_real_f64(a, a_off + gid, dt17);
            double bv = fire_dt17_load_real_f64(b, b_off + gid, dt17);
            if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
            else res = (av >= bv) ? 1 : 0;
        } else if (is_u != 0 || dt17 == 6) {
            unsigned long long av = fire_dt17_load_u64(a, a_off + gid, dt17);
            unsigned long long bv = fire_dt17_load_u64(b, b_off + gid, dt17);
            if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
            else res = (av >= bv) ? 1 : 0;
        } else {
            long long av = fire_dt17_load_i64(a, a_off + gid, dt17);
            long long bv = fire_dt17_load_i64(b, b_off + gid, dt17);
            if (cmp_code == 0u) res = (av == bv) ? 1 : 0;
            else if (cmp_code == 1u) res = (av != bv) ? 1 : 0;
            else if (cmp_code == 2u) res = (av < bv) ? 1 : 0;
            else if (cmp_code == 3u) res = (av <= bv) ? 1 : 0;
            else if (cmp_code == 4u) res = (av > bv) ? 1 : 0;
            else res = (av >= bv) ? 1 : 0;
        }
        out[gid] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
    }
}

extern "C" __global__ void int17_reduce_kernel(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int op_code,
    int in_dt17,
    int out_dt17
) {
    unsigned long long total = outer * inner;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_u = fire_dt17_is_unsigned_int(in_dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long o = gid / inner;
        unsigned long long inn = gid - o * inner;
        unsigned long long base = x_off + o * axis * inner + inn;
        if (is_u != 0) {
            unsigned long long acc = (op_code == 1u) ? 1ULL : 0ULL;
            if ((op_code == 2u || op_code == 3u) && axis > 0ULL) {
                acc = fire_dt17_load_u64(x, base, in_dt17);
            }
            for (unsigned long long k = 0ULL; k < axis; ++k) {
                unsigned long long v = fire_dt17_load_u64(x, base + k * inner, in_dt17);
                if (op_code == 0u) acc += v;
                else if (op_code == 1u) acc *= v;
                else if (op_code == 2u) { if (v > acc) acc = v; }
                else { if (v < acc) acc = v; }
            }
            fire_dt17_store_from_u64(out, gid, out_dt17, acc);
        } else {
            long long acc = (op_code == 1u) ? 1LL : 0LL;
            if ((op_code == 2u || op_code == 3u) && axis > 0ULL) {
                acc = fire_dt17_load_i64(x, base, in_dt17);
            }
            for (unsigned long long k = 0ULL; k < axis; ++k) {
                long long v = fire_dt17_load_i64(x, base + k * inner, in_dt17);
                if (op_code == 0u) acc = (long long)((unsigned long long)acc + (unsigned long long)v);
                else if (op_code == 1u) acc = (long long)((unsigned long long)acc * (unsigned long long)v);
                else if (op_code == 2u) { if (v > acc) acc = v; }
                else { if (v < acc) acc = v; }
            }
            fire_dt17_store_from_i64(out, gid, out_dt17, acc);
        }
    }
}

extern "C" __global__ void int17_pred_kernel(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ y,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long y_off,
    unsigned long long n,
    unsigned int op_code,
    double param0,
    double param1,
    double param2,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    int is_flt = fire_dt17_is_float(dt17);
    int is_u = fire_dt17_is_unsigned_int(dt17);
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        if (is_flt != 0) {
            double v = fire_dt17_load_real_f64(x, x_off + gid, dt17);
            if (op_code == 5u) {
                double r = v;
                if (fire_w13_isnan_f64(v) != 0) r = param0;
                else if (fire_w13_isinf_f64(v) != 0) r = (v > 0.0) ? param1 : param2;
                fire_dt17_store_from_f64(out, gid, dt17, r);
                continue;
            }
            int res = 0;
            if (op_code == 0u) res = fire_w13_isnan_f64(v);
            else if (op_code == 1u) res = fire_w13_isinf_f64(v);
            else if (op_code == 2u) res = (fire_w13_isnan_f64(v) == 0 && fire_w13_isinf_f64(v) == 0) ? 1 : 0;
            else if (op_code == 3u) res = (fire_w13_isinf_f64(v) != 0 && v > 0.0) ? 1 : 0;
            else if (op_code == 4u) res = (fire_w13_isinf_f64(v) != 0 && v < 0.0) ? 1 : 0;
            else {
                double w = (y != 0) ? fire_dt17_load_real_f64(y, y_off + gid, dt17) : 0.0;
                int equal_nan = (param2 != 0.0) ? 1 : 0;
                if (fire_w13_isnan_f64(v) != 0 && fire_w13_isnan_f64(w) != 0) res = equal_nan;
                else if (fire_w13_isnan_f64(v) != 0 || fire_w13_isnan_f64(w) != 0) res = 0;
                else if (v == w) res = 1;
                else if (fire_w13_isinf_f64(v) != 0 || fire_w13_isinf_f64(w) != 0) res = 0;
                else res = (fabs(v - w) <= (param1 + param0 * fabs(w))) ? 1 : 0;
            }
            out[gid] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
        } else {
            if (op_code == 5u) {
                if (is_u != 0) {
                    fire_dt17_store_from_u64(out, gid, dt17, fire_dt17_load_u64(x, x_off + gid, dt17));
                } else {
                    fire_dt17_store_from_i64(out, gid, dt17, fire_dt17_load_i64(x, x_off + gid, dt17));
                }
                continue;
            }
            int res = 0;
            if (op_code == 2u) {
                res = 1;
            } else if (op_code == 6u) {
                double v = fire_dt17_load_real_f64(x, x_off + gid, dt17);
                double w = (y != 0) ? fire_dt17_load_real_f64(y, y_off + gid, dt17) : 0.0;
                res = (fabs(v - w) <= (param1 + param0 * fabs(w))) ? 1 : 0;
            }
            out[gid] = (res != 0) ? (unsigned char)1u : (unsigned char)0u;
        }
    }
}

extern "C" __global__ void int17_where_kernel(
    const unsigned char* __restrict__ cond,
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long c_off,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int elem_bytes
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < n;
         gid += step) {
        int take_a = (cond[c_off + gid] != (unsigned char)0u) ? 1 : 0;
        const unsigned char* src = (take_a != 0) ? a : b;
        unsigned long long s_elem = (take_a != 0) ? (a_off + gid) : (b_off + gid);
        unsigned long long sb = s_elem * (unsigned long long)elem_bytes;
        unsigned long long db = gid * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            out[db + k] = src[sb + k];
        }
    }
}

extern "C" __global__ void int17_gather_kernel(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ index,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long x_off,
    unsigned long long idx_off,
    unsigned long long outer,
    unsigned long long src_dim,
    unsigned long long idx_dim,
    unsigned long long inner,
    int idx_is_i64,
    unsigned int elem_bytes
) {
    unsigned long long total = outer * idx_dim * inner;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long inn = gid % inner;
        unsigned long long tmp = gid / inner;
        unsigned long long o = tmp / idx_dim;
        long long raw_idx = (idx_is_i64 != 0)
            ? ((const long long*)index)[idx_off + gid]
            : (long long)(((const int*)index)[idx_off + gid]);
        if (raw_idx < 0LL || (unsigned long long)raw_idx >= src_dim) {
            atomicOr(err_flag, 1u);
            continue;
        }
        unsigned long long src_elem = x_off + (o * src_dim + (unsigned long long)raw_idx) * inner + inn;
        unsigned long long sb = src_elem * (unsigned long long)elem_bytes;
        unsigned long long db = gid * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            out[db + k] = x[sb + k];
        }
    }
}

extern "C" __global__ void int17_index_select_kernel(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ index,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long x_off,
    unsigned long long idx_off,
    unsigned long long outer,
    unsigned long long src_dim,
    unsigned long long idx_len,
    unsigned long long inner,
    int idx_is_i64,
    unsigned int elem_bytes
) {
    unsigned long long total = outer * idx_len * inner;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long inn = gid % inner;
        unsigned long long tmp = gid / inner;
        unsigned long long pos = tmp % idx_len;
        unsigned long long o = tmp / idx_len;
        long long raw_idx = (idx_is_i64 != 0)
            ? ((const long long*)index)[idx_off + pos]
            : (long long)(((const int*)index)[idx_off + pos]);
        if (raw_idx < 0LL || (unsigned long long)raw_idx >= src_dim) {
            atomicOr(err_flag, 1u);
            continue;
        }
        unsigned long long src_elem = x_off + (o * src_dim + (unsigned long long)raw_idx) * inner + inn;
        unsigned long long sb = src_elem * (unsigned long long)elem_bytes;
        unsigned long long db = gid * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            out[db + k] = x[sb + k];
        }
    }
}
"#
);
