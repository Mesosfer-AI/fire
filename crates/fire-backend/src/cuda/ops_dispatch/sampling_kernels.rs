//! Standalone NVRTC CUDA C++ kernels for `topk` (radix selection + bitonic sort)
//! and `multinomial` (inline-uniform / buffer CDF sampling and Gumbel-top-k scoring).
//!
//! Every kernel compiles standalone via NVRTC with zero `#include` directives and
//! reuses the IEEE-754 half/bfloat16/fp8 conversion preamble from [`crate::cuda::kernels`].

use crate::cuda::kernels::cuda_dtype_header_str;

/// Standalone NVRTC CUDA C++ source for `topk` across all 15 non-complex dtypes:
/// `fire_cuda_topk_radix` (`k <= 512` single-CTA radix select + bitonic sort),
/// `fire_cuda_topk_init_pairs`, `fire_cuda_bitonic_step`, and
/// `fire_cuda_topk_gather_pairs` (arbitrary `k > 512` multi-launch GPU bitonic sort).
pub(crate) const CUDA_TOPK_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ unsigned long long fire_topk_f64_to_u64(double d) {
    union {
        unsigned long long i;
        double f;
    } x;
    x.f = d;
    return x.i;
}

__device__ __forceinline__ unsigned int fire_topk_f32_to_key32(float v) {
    unsigned int bits = __float_as_uint(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0xFFFFFFFFu;
    }
    if ((bits & 0x7FFFFFFFu) == 0u) {
        bits = 0u;
    }
    return ((bits & 0x80000000u) != 0u) ? ~bits : (bits ^ 0x80000000u);
}

// Maps any of the 15 non-complex Fire dtypes (by DType::to_u8()) to an unsigned
// 64-bit sortable key whose ascending order matches exact PyTorch sort/topk order
// (NaN > +Inf, -0.0 == +0.0). All 32-bit-or-smaller dtypes keep upper 32 bits 0
// even when `largest != 0` so 4-pass radix selection resolves the exact full key.
__device__ __forceinline__ unsigned long long fire_elem_to_sortable_u64(
    const unsigned char* src,
    unsigned long long elem_idx,
    int dt,
    int largest
) {
    if (dt == 7) {
        long long s = ((const long long*)src)[elem_idx];
        unsigned long long k = ((unsigned long long)s) ^ 0x8000000000000000ULL;
        return (largest != 0) ? ~k : k;
    }
    if (dt == 8) {
        double v = ((const double*)src)[elem_idx];
        unsigned long long bits = fire_topk_f64_to_u64(v);
        unsigned long long k;
        if ((bits & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) {
            k = 0xFFFFFFFFFFFFFFFFULL;
        } else {
            if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
                bits = 0ULL;
            }
            k = ((bits & 0x8000000000000000ULL) != 0ULL)
                ? ~bits
                : (bits ^ 0x8000000000000000ULL);
        }
        return (largest != 0) ? ~k : k;
    }
    if (dt == 16) {
        unsigned long long k = ((const unsigned long long*)src)[elem_idx];
        return (largest != 0) ? ~k : k;
    }

    unsigned int k32 = 0u;
    if (dt == 0) {
        k32 = fire_topk_f32_to_key32(((const float*)src)[elem_idx]);
    } else if (dt == 1) {
        k32 = fire_topk_f32_to_key32(fire_f16_to_f32(((const unsigned short*)src)[elem_idx]));
    } else if (dt == 2) {
        k32 = fire_topk_f32_to_key32(fire_bf16_to_f32(((const unsigned short*)src)[elem_idx]));
    } else if (dt == 3) {
        int s = ((const int*)src)[elem_idx];
        k32 = ((unsigned int)s) ^ 0x80000000u;
    } else if (dt == 4) {
        int s = (int)(((const signed char*)src)[elem_idx]);
        k32 = ((unsigned int)s) ^ 0x80000000u;
    } else if (dt == 5) {
        k32 = (unsigned int)src[elem_idx];
    } else if (dt == 6) {
        k32 = (src[elem_idx] != (unsigned char)0u) ? 1u : 0u;
    } else if (dt == 9) {
        k32 = fire_topk_f32_to_key32(fire_f8e4m3fn_to_f32(src[elem_idx]));
    } else if (dt == 10) {
        k32 = fire_topk_f32_to_key32(fire_f8e5m2_to_f32(src[elem_idx]));
    } else if (dt == 13) {
        int s = (int)(((const short*)src)[elem_idx]);
        k32 = ((unsigned int)s) ^ 0x80000000u;
    } else if (dt == 14) {
        k32 = (unsigned int)(((const unsigned short*)src)[elem_idx]);
    } else if (dt == 15) {
        k32 = ((const unsigned int*)src)[elem_idx];
    }
    if (largest != 0) {
        k32 = ~k32;
    }
    return (unsigned long long)k32;
}

extern "C" __global__ void fire_cuda_topk_radix(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long src_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int k,
    unsigned int elem_bytes,
    int dt,
    int largest
) {
    __shared__ unsigned int s_hist[256];
    __shared__ unsigned long long s_cand_keys[512];
    __shared__ int s_cand_idxs[512];
    __shared__ unsigned long long s_prefix_val;
    __shared__ unsigned long long s_prefix_mask;
    __shared__ unsigned int s_rem_k;
    __shared__ unsigned int s_strict_cnt;
    __shared__ unsigned int s_write_pos;
    __shared__ unsigned int s_eq_written;
    __shared__ unsigned int s_warp_cnt[8];
    __shared__ unsigned int s_warp_off[8];

    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane_id = tid & 31u;
    unsigned int lane_mask_lt = (1u << lane_id) - 1u;
    unsigned long long lanes = outer * inner;
    int is_32bit = (dt == 7 || dt == 8 || dt == 16) ? 0 : 1;
    int pass_start = (is_32bit != 0) ? 4 : 0;

    unsigned int pad_k = 1u;
    while (pad_k < k) {
        pad_k <<= 1u;
    }

    for (unsigned long long lane = (unsigned long long)blockIdx.x;
         lane < lanes;
         lane += (unsigned long long)gridDim.x) {
        unsigned long long o = lane / inner;
        unsigned long long in_idx = lane % inner;

        if (tid == 0u) {
            s_prefix_val = 0ULL;
            s_prefix_mask = (is_32bit != 0) ? 0xFFFFFFFF00000000ULL : 0ULL;
            s_rem_k = k;
            s_strict_cnt = 0u;
            s_write_pos = 0u;
            s_eq_written = 0u;
        }
        __syncthreads();

        // MSB-first 8-bit radix selection for exact k-th key and strict count.
        for (int pass = pass_start; pass < 8; ++pass) {
            unsigned int shift = (unsigned int)((7 - pass) * 8);
            s_hist[tid] = 0u;
            __syncthreads();

            unsigned long long p_mask = s_prefix_mask;
            unsigned long long p_val = s_prefix_val;
            for (unsigned long long a = (unsigned long long)tid; a < axis; a += 256ULL) {
                unsigned long long elem_idx = src_off + (o * axis + a) * inner + in_idx;
                unsigned long long key = fire_elem_to_sortable_u64(src, elem_idx, dt, largest);
                if ((key & p_mask) == p_val) {
                    unsigned int bucket = (unsigned int)((key >> shift) & 0xFFULL);
                    atomicAdd(&s_hist[bucket], 1u);
                }
            }
            __syncthreads();

            if (tid == 0u) {
                unsigned int acc = 0u;
                unsigned int rem = s_rem_k;
                unsigned int chosen = 255u;
                for (unsigned int b = 0u; b < 256u; ++b) {
                    unsigned int c = s_hist[b];
                    if (acc + c >= rem) {
                        chosen = b;
                        break;
                    }
                    acc += c;
                }
                s_strict_cnt += acc;
                s_rem_k = rem - acc;
                s_prefix_val |= ((unsigned long long)chosen) << shift;
                s_prefix_mask |= 0xFFULL << shift;
            }
            __syncthreads();
        }

        unsigned long long target_key = s_prefix_val;
        unsigned int strict_cnt = s_strict_cnt;
        unsigned int need_eq = k - strict_cnt;

        // Collect all elements strictly smaller than target_key.
        if (strict_cnt > 0u) {
            for (unsigned long long a = (unsigned long long)tid; a < axis; a += 256ULL) {
                unsigned long long elem_idx = src_off + (o * axis + a) * inner + in_idx;
                unsigned long long key = fire_elem_to_sortable_u64(src, elem_idx, dt, largest);
                if (key < target_key) {
                    unsigned int pos = atomicAdd(&s_write_pos, 1u);
                    if (pos < k) {
                        s_cand_keys[pos] = key;
                        s_cand_idxs[pos] = (int)a;
                    }
                }
            }
            __syncthreads();
        }

        // Deterministically collect the earliest `need_eq` ties in ascending axis order.
        for (unsigned long long base = 0ULL; base < axis; base += 256ULL) {
            unsigned int eq_done = s_eq_written;
            if (eq_done >= need_eq) {
                break;
            }
            unsigned long long a = base + (unsigned long long)tid;
            int is_eq = 0;
            if (a < axis) {
                unsigned long long elem_idx = src_off + (o * axis + a) * inner + in_idx;
                unsigned long long key = fire_elem_to_sortable_u64(src, elem_idx, dt, largest);
                is_eq = (key == target_key) ? 1 : 0;
            }
            unsigned int warp_mask = __ballot_sync(0xFFFFFFFFu, is_eq != 0);
            unsigned int intra_warp_rank = (unsigned int)__popc(warp_mask & lane_mask_lt);
            if (lane_id == 0u) {
                s_warp_cnt[warp_id] = (unsigned int)__popc(warp_mask);
            }
            __syncthreads();

            if (tid == 0u) {
                unsigned int wsum = 0u;
                for (unsigned int w = 0u; w < 8u; ++w) {
                    s_warp_off[w] = wsum;
                    wsum += s_warp_cnt[w];
                }
                s_eq_written = eq_done + wsum;
            }
            __syncthreads();

            if (is_eq != 0) {
                unsigned int eq_rank = eq_done + s_warp_off[warp_id] + intra_warp_rank;
                if (eq_rank < need_eq) {
                    unsigned int dst_slot = strict_cnt + eq_rank;
                    s_cand_keys[dst_slot] = target_key;
                    s_cand_idxs[dst_slot] = (int)a;
                }
            }
            __syncthreads();
        }

        // Pad to next power of two with strict maximum sentinel (0xFFFFFFFFFFFFFFFF, INT_MAX).
        for (unsigned int i = tid; i < pad_k; i += 256u) {
            if (i >= k) {
                s_cand_keys[i] = 0xFFFFFFFFFFFFFFFFULL;
                s_cand_idxs[i] = 0x7FFFFFFF;
            }
        }
        __syncthreads();

        // Parallel bitonic sort on `pad_k <= 512` pairs by (key asc, idx asc).
        unsigned int half_pad = pad_k >> 1u;
        for (unsigned int size = 2u; size <= pad_k; size <<= 1u) {
            for (unsigned int stride = size >> 1u; stride > 0u; stride >>= 1u) {
                if (tid < half_pad) {
                    unsigned int mask = stride - 1u;
                    unsigned int i = ((tid & ~mask) << 1u) | (tid & mask);
                    unsigned int j = i | stride;
                    int asc = ((i & size) == 0u) ? 1 : 0;
                    unsigned long long ki = s_cand_keys[i];
                    unsigned long long kj = s_cand_keys[j];
                    int ii = s_cand_idxs[i];
                    int ij = s_cand_idxs[j];
                    int swap_pair = (asc != 0)
                        ? ((ki > kj || (ki == kj && ii > ij)) ? 1 : 0)
                        : ((ki < kj || (ki == kj && ii < ij)) ? 1 : 0);
                    if (swap_pair != 0) {
                        s_cand_keys[i] = kj;
                        s_cand_keys[j] = ki;
                        s_cand_idxs[i] = ij;
                        s_cand_idxs[j] = ii;
                    }
                }
                __syncthreads();
            }
        }

        // Emit exact source bytes and i64 indices for top-k entries.
        for (unsigned int rank = tid; rank < k; rank += 256u) {
            int chosen_a = s_cand_idxs[rank];
            unsigned long long dst_elem =
                (o * (unsigned long long)k + (unsigned long long)rank) * inner + in_idx;
            unsigned long long src_elem =
                src_off + (o * axis + (unsigned long long)chosen_a) * inner + in_idx;
            out_idxs[dst_elem] = (long long)chosen_a;
            const unsigned char* s_ptr = src + src_elem * (unsigned long long)elem_bytes;
            unsigned char* d_ptr = out_vals + dst_elem * (unsigned long long)elem_bytes;
            for (unsigned int b = 0u; b < elem_bytes; ++b) {
                d_ptr[b] = s_ptr[b];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void fire_cuda_topk_init_pairs(
    const unsigned char* __restrict__ src,
    unsigned long long* __restrict__ keys,
    int* __restrict__ idxs,
    unsigned long long src_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned long long pad_n,
    int dt,
    int largest
) {
    unsigned long long total = outer * inner * pad_n;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long lane = idx / pad_n;
        unsigned long long pos = idx % pad_n;
        if (pos < axis) {
            unsigned long long o = lane / inner;
            unsigned long long in_idx = lane % inner;
            unsigned long long src_elem = src_off + (o * axis + pos) * inner + in_idx;
            keys[idx] = fire_elem_to_sortable_u64(src, src_elem, dt, largest);
            idxs[idx] = (int)pos;
        } else {
            keys[idx] = 0xFFFFFFFFFFFFFFFFULL;
            idxs[idx] = 0x7FFFFFFF;
        }
    }
}

extern "C" __global__ void fire_cuda_bitonic_step(
    unsigned long long* __restrict__ keys,
    int* __restrict__ idxs,
    unsigned long long lanes,
    unsigned long long pad_n,
    unsigned long long size,
    unsigned long long stride
) {
    unsigned long long half_n = pad_n >> 1ULL;
    unsigned long long total_pairs = lanes * half_n;
    unsigned long long mask = stride - 1ULL;
    for (unsigned long long pid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         pid < total_pairs;
         pid += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long lane = pid / half_n;
        unsigned long long local_p = pid % half_n;
        unsigned long long i = ((local_p & ~mask) << 1ULL) | (local_p & mask);
        unsigned long long j = i | stride;
        unsigned long long base = lane * pad_n;
        unsigned long long gi = base + i;
        unsigned long long gj = base + j;
        int asc = ((i & size) == 0ULL) ? 1 : 0;
        unsigned long long ki = keys[gi];
        unsigned long long kj = keys[gj];
        int ii = idxs[gi];
        int ij = idxs[gj];
        int swap_pair = (asc != 0)
            ? ((ki > kj || (ki == kj && ii > ij)) ? 1 : 0)
            : ((ki < kj || (ki == kj && ii < ij)) ? 1 : 0);
        if (swap_pair != 0) {
            keys[gi] = kj;
            keys[gj] = ki;
            idxs[gi] = ij;
            idxs[gj] = ii;
        }
    }
}

extern "C" __global__ void fire_cuda_topk_gather_pairs(
    const unsigned char* __restrict__ src,
    const int* __restrict__ sorted_idxs,
    unsigned char* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long src_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned long long k,
    unsigned long long pad_n,
    unsigned int elem_bytes
) {
    unsigned long long total = outer * k * inner;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long in_idx = idx % inner;
        unsigned long long tmp = idx / inner;
        unsigned long long rank = tmp % k;
        unsigned long long o = tmp / k;
        unsigned long long lane = o * inner + in_idx;
        int chosen_a = sorted_idxs[lane * pad_n + rank];
        out_idxs[idx] = (long long)chosen_a;
        unsigned long long src_elem =
            src_off + (o * axis + (unsigned long long)chosen_a) * inner + in_idx;
        const unsigned char* s_ptr = src + src_elem * (unsigned long long)elem_bytes;
        unsigned char* d_ptr = out_vals + idx * (unsigned long long)elem_bytes;
        for (unsigned int b = 0u; b < elem_bytes; ++b) {
            d_ptr[b] = s_ptr[b];
        }
    }
}
"#
);

/// Standalone NVRTC CUDA C++ source for `multinomial` across all 6 floating-point dtypes
/// (`0=F32, 1=F16, 2=BF16, 3=F8E4M3Fn, 4=F8E5M2, 5=F64`):
/// `fire_cuda_multinomial_cdf_small` (inline `u0..u15`, zero HtoD),
/// `fire_cuda_multinomial_cdf_buf` (device uniform buffer), and
/// `fire_cuda_gumbel_scores` (Gumbel-top-k log-race scores for `!replacement && num_samples > 1`).
pub(crate) const CUDA_MULTINOMIAL_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ double fire_mn_load_f64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt
) {
    if (dt == 5) {
        return ((const double*)buf)[idx];
    }
    return (double)fire_load_elem(buf, idx, dt);
}

__device__ __forceinline__ int fire_mn_isfinite_f64(double d) {
    union {
        unsigned long long i;
        double f;
    } x;
    x.f = d;
    return ((x.i & 0x7FFFFFFFFFFFFFFFULL) < 0x7FF0000000000000ULL) ? 1 : 0;
}

__device__ __forceinline__ double fire_mn_shfl_down_f64(
    unsigned int mask,
    double v,
    unsigned int delta
) {
    union {
        double d;
        unsigned int u[2];
    } x;
    x.d = v;
    x.u[0] = __shfl_down_sync(mask, x.u[0], delta);
    x.u[1] = __shfl_down_sync(mask, x.u[1], delta);
    return x.d;
}

__device__ __forceinline__ double fire_mn_shfl_up_f64(
    unsigned int mask,
    double v,
    unsigned int delta
) {
    union {
        double d;
        unsigned int u[2];
    } x;
    x.d = v;
    x.u[0] = __shfl_up_sync(mask, x.u[0], delta);
    x.u[1] = __shfl_up_sync(mask, x.u[1], delta);
    return x.d;
}

// SplitMix64 hash mapping (seed, row, col) strictly into open (0, 1): [2^-24, 1 - 2^-24].
__device__ __forceinline__ float fire_splitmix_open01(
    unsigned long long seed,
    unsigned long long row,
    unsigned long long col
) {
    unsigned long long z = seed
        ^ (row * 0x9E3779B97F4A7C15ULL)
        ^ (col * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL);
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30ULL)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27ULL)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31ULL);
    unsigned int u23 = (unsigned int)(z >> 41ULL);
    return ((float)u23 + 0.5f) * __uint_as_float(0x34000000u);
}

__device__ __forceinline__ void fire_mn_cdf_row_core(
    const unsigned char* __restrict__ probs,
    long long* __restrict__ out,
    unsigned long long probs_off,
    unsigned long long row,
    unsigned long long cols,
    unsigned long long num_samples,
    int dt,
    const float* row_uniforms
) {
    __shared__ double s_warp_sum[8];
    __shared__ long long s_warp_last[8];
    __shared__ double s_row_sum;
    __shared__ int s_last_pos;
    __shared__ double s_running_prefix;
    __shared__ int s_found_pos;

    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid >> 5u;
    unsigned int lane_id = tid & 31u;

    // Pass 1: double-precision row sum and last positive index.
    double local_sum = 0.0;
    long long local_last = -1LL;
    for (unsigned long long c = (unsigned long long)tid; c < cols; c += 256ULL) {
        double w = fire_mn_load_f64(probs, probs_off + row * cols + c, dt);
        if (fire_mn_isfinite_f64(w) != 0 && w > 0.0) {
            local_sum += w;
            local_last = (long long)c;
        }
    }

    for (unsigned int delta = 16u; delta > 0u; delta >>= 1u) {
        local_sum += fire_mn_shfl_down_f64(0xFFFFFFFFu, local_sum, delta);
        unsigned int lo = (unsigned int)((unsigned long long)local_last & 0xFFFFFFFFULL);
        unsigned int hi = (unsigned int)((unsigned long long)local_last >> 32ULL);
        lo = __shfl_down_sync(0xFFFFFFFFu, lo, delta);
        hi = __shfl_down_sync(0xFFFFFFFFu, hi, delta);
        long long other_last =
            (long long)(((unsigned long long)hi << 32ULL) | (unsigned long long)lo);
        if (other_last > local_last) {
            local_last = other_last;
        }
    }
    if (lane_id == 0u) {
        s_warp_sum[warp_id] = local_sum;
        s_warp_last[warp_id] = local_last;
    }
    __syncthreads();

    if (tid == 0u) {
        double total = 0.0;
        long long best_last = -1LL;
        for (unsigned int w = 0u; w < 8u; ++w) {
            total += s_warp_sum[w];
            if (s_warp_last[w] > best_last) {
                best_last = s_warp_last[w];
            }
        }
        s_row_sum = total;
        s_last_pos = (best_last >= 0LL) ? (int)best_last : 0;
    }
    __syncthreads();

    // Pass 2: tile-by-tile inclusive double prefix scan for each sample.
    double row_sum = s_row_sum;
    int last_pos = s_last_pos;
    for (unsigned long long s = 0ULL; s < num_samples; ++s) {
        double thresh = (double)row_uniforms[s] * row_sum;
        if (tid == 0u) {
            s_running_prefix = 0.0;
            s_found_pos = -1;
        }
        __syncthreads();

        for (unsigned long long base = 0ULL; base < cols; base += 256ULL) {
            if (s_found_pos >= 0) {
                break;
            }
            unsigned long long c = base + (unsigned long long)tid;
            double w = 0.0;
            int is_pos = 0;
            if (c < cols) {
                double raw = fire_mn_load_f64(probs, probs_off + row * cols + c, dt);
                if (fire_mn_isfinite_f64(raw) != 0 && raw > 0.0) {
                    w = raw;
                    is_pos = 1;
                }
            }

            double scan = w;
            for (unsigned int offset = 1u; offset < 32u; offset <<= 1u) {
                double up = fire_mn_shfl_up_f64(0xFFFFFFFFu, scan, offset);
                if (lane_id >= offset) {
                    scan += up;
                }
            }
            if (lane_id == 31u) {
                s_warp_sum[warp_id] = scan;
            }
            __syncthreads();

            if (tid == 0u) {
                double acc = s_running_prefix;
                for (unsigned int wp = 0u; wp < 8u; ++wp) {
                    double ws = s_warp_sum[wp];
                    s_warp_sum[wp] = acc;
                    acc += ws;
                }
                s_running_prefix = acc;
            }
            __syncthreads();

            double prefix_val = s_warp_sum[warp_id] + scan;
            int hit = (c < cols && is_pos != 0 && prefix_val > thresh) ? 1 : 0;
            unsigned int warp_hits = __ballot_sync(0xFFFFFFFFu, hit != 0);
            if (lane_id == 0u) {
                s_warp_last[warp_id] =
                    (warp_hits != 0u) ? (long long)(__ffs((int)warp_hits) - 1) : -1LL;
            }
            __syncthreads();

            if (tid == 0u) {
                for (unsigned int wp = 0u; wp < 8u; ++wp) {
                    long long first_lane = s_warp_last[wp];
                    if (first_lane >= 0LL) {
                        s_found_pos = (int)(base
                            + (unsigned long long)(wp * 32u)
                            + (unsigned long long)first_lane);
                        break;
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0u) {
            out[row * num_samples + s] = (long long)((s_found_pos >= 0) ? s_found_pos : last_pos);
        }
        __syncthreads();
    }
}

extern "C" __global__ void fire_cuda_multinomial_cdf_small(
    const unsigned char* __restrict__ probs,
    long long* __restrict__ out,
    unsigned long long probs_off,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long num_samples,
    int dt,
    float u0, float u1, float u2, float u3,
    float u4, float u5, float u6, float u7,
    float u8, float u9, float u10, float u11,
    float u12, float u13, float u14, float u15
) {
    float u_arr[16];
    u_arr[0] = u0;
    u_arr[1] = u1;
    u_arr[2] = u2;
    u_arr[3] = u3;
    u_arr[4] = u4;
    u_arr[5] = u5;
    u_arr[6] = u6;
    u_arr[7] = u7;
    u_arr[8] = u8;
    u_arr[9] = u9;
    u_arr[10] = u10;
    u_arr[11] = u11;
    u_arr[12] = u12;
    u_arr[13] = u13;
    u_arr[14] = u14;
    u_arr[15] = u15;
    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < rows;
         row += (unsigned long long)gridDim.x) {
        fire_mn_cdf_row_core(
            probs,
            out,
            probs_off,
            row,
            cols,
            num_samples,
            dt,
            u_arr + (row * num_samples)
        );
    }
}

extern "C" __global__ void fire_cuda_multinomial_cdf_buf(
    const unsigned char* __restrict__ probs,
    const float* __restrict__ uniforms,
    long long* __restrict__ out,
    unsigned long long probs_off,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long num_samples,
    int dt
) {
    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < rows;
         row += (unsigned long long)gridDim.x) {
        fire_mn_cdf_row_core(
            probs,
            out,
            probs_off,
            row,
            cols,
            num_samples,
            dt,
            uniforms + (row * num_samples)
        );
    }
}

extern "C" __global__ void fire_cuda_gumbel_scores(
    const unsigned char* __restrict__ probs,
    const float* __restrict__ uniforms,
    float* __restrict__ scores,
    unsigned long long probs_off,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long seed,
    int has_uniforms,
    int dt
) {
    unsigned long long total = rows * cols;
    const float u_lo = 5.9604644775390625e-8f;
    const float u_hi = 0.9999999403953552f;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long row = idx / cols;
        unsigned long long col = idx % cols;
        double w = fire_mn_load_f64(probs, probs_off + idx, dt);
        float score = __uint_as_float(0xFF800000u);
        if (fire_mn_isfinite_f64(w) != 0 && w > 0.0) {
            float u;
            if (has_uniforms != 0) {
                u = uniforms[idx];
                if (!(u > u_lo)) {
                    u = u_lo;
                }
                if (u > u_hi) {
                    u = u_hi;
                }
            } else {
                u = fire_splitmix_open01(seed, row, col);
            }
            double g = log(w) - log(-log((double)u));
            score = (float)g;
        }
        scores[idx] = score;
    }
}
"#
);
