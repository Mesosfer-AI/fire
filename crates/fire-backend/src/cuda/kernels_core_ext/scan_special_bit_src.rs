//! Standalone NVRTC CUDA C++ kernels for scans, search, indexing, special math, bitwise,
//! and masked reduction ops.

use crate::cuda::kernels::cuda_dtype_header_str;

// 5. Scans, Search & Indexing

/// CUDA C++ prefix sum / prefix product scan kernel (`fire_cuda_cumsum_scan`).
pub const CUDA_CUMSUM_SCAN_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_cumsum_scan(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int exclusive,
    int reverse,
    int op_mode,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float acc = (op_mode != 0) ? 1.0f : 0.0f;
    for (unsigned long long step = 0ULL; step < axis; ++step) {
        unsigned long long a = (reverse != 0) ? (axis - 1ULL - step) : step;
        unsigned long long pos = base + a * inner;
        float v = fire_load_elem(x, x_off + pos, dtype_code);
        if (exclusive != 0) {
            fire_store_elem(out, pos, dtype_code, acc);
            acc = (op_mode != 0) ? (acc * v) : (acc + v);
        } else {
            acc = (op_mode != 0) ? (acc * v) : (acc + v);
            fire_store_elem(out, pos, dtype_code, acc);
        }
    }
}
"#
);

/// CUDA C++ cumulative max / min with running argmax / argmin indices (`fire_cuda_cummax_cummin`).
pub const CUDA_CUMMAX_CUMMIN_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_cummax_cummin(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ values_out,
    int* __restrict__ indices_out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int find_min,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float best = fire_load_elem(x, x_off + base, dtype_code);
    int best_idx = 0;
    fire_store_elem(values_out, base, dtype_code, best);
    indices_out[base] = best_idx;

    for (unsigned long long a = 1ULL; a < axis; ++a) {
        unsigned long long pos = base + a * inner;
        float v = fire_load_elem(x, x_off + pos, dtype_code);
        if (!isnan(best)) {
            bool better = isnan(v) || ((find_min != 0) ? (v <= best) : (v >= best));
            if (better) {
                best = v;
                best_idx = (int)a;
            }
        }
        fire_store_elem(values_out, pos, dtype_code, best);
        indices_out[pos] = best_idx;
    }
}
"#
);

/// CUDA C++ numerically stable log-cumulative-sum-exp scan kernel (`fire_cuda_logcumsumexp`).
pub const CUDA_LOGCUMSUMEXP_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_logcumsumexp(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float acc = fire_load_elem(x, x_off + base, dtype_code);
    fire_store_elem(out, base, dtype_code, acc);
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        unsigned long long pos = base + a * inner;
        float v = fire_load_elem(x, x_off + pos, dtype_code);
        if (isnan(acc) || isnan(v)) {
            acc = __uint_as_float(0x7FC00000u);
        } else {
            float hi = fmaxf(acc, v);
            float lo = fminf(acc, v);
            acc = isinf(hi) ? hi : (hi + log1pf(expf(lo - hi)));
        }
        fire_store_elem(out, pos, dtype_code, acc);
    }
}
"#
);

/// CUDA C++ batched binary search kernel (`fire_cuda_searchsorted`) supporting lower/upper bound and 1D broadcast.
pub const CUDA_SEARCHSORTED_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_searchsorted(
    const unsigned char* __restrict__ sorted,
    const unsigned char* __restrict__ values,
    int* __restrict__ out_indices,
    unsigned long long sorted_off,
    unsigned long long values_off,
    unsigned long long num_rows,
    unsigned long long sorted_rows,
    unsigned long long sorted_len,
    unsigned long long values_per_row,
    int right,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_rows * values_per_row;
    if (gid >= total || values_per_row == 0ULL) return;

    unsigned long long row = gid / values_per_row;
    unsigned long long s_row = (sorted_rows == 1ULL) ? 0ULL : row;
    unsigned long long s_base = sorted_off + s_row * sorted_len;
    float q = fire_load_elem(values, values_off + gid, dtype_code);

    if (isnan(q)) {
        out_indices[gid] = (int)sorted_len;
        return;
    }

    unsigned long long lo = 0ULL;
    unsigned long long hi = sorted_len;
    while (lo < hi) {
        unsigned long long mid = lo + ((hi - lo) >> 1ULL);
        float sv = fire_load_elem(sorted, s_base + mid, dtype_code);
        bool go_right = (right != 0) ? (sv <= q) : (sv < q);
        if (go_right) {
            lo = mid + 1ULL;
        } else {
            hi = mid;
        }
    }
    out_indices[gid] = (int)lo;
}
"#
);

/// CUDA C++ elementwise set membership kernel (`fire_cuda_isin`).
pub const CUDA_ISIN_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_isin(
    const unsigned char* __restrict__ elements,
    const unsigned char* __restrict__ test_elements,
    unsigned char* __restrict__ out_bool,
    unsigned long long elem_off,
    unsigned long long test_off,
    unsigned long long num_elements,
    unsigned long long num_test,
    int invert,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float target = fire_load_elem(elements, elem_off + idx, dtype_code);
    bool found = false;
    for (unsigned long long t = 0ULL; t < num_test; ++t) {
        float tv = fire_load_elem(test_elements, test_off + t, dtype_code);
        if (target == tv) {
            found = true;
            break;
        }
    }
    bool res = (invert != 0) ? !found : found;
    out_bool[idx] = res ? (unsigned char)1u : (unsigned char)0u;
}
"#
);

/// CUDA C++ atomic scatter-add along an arbitrary axis (`fire_cuda_scatter_add`).
pub const CUDA_SCATTER_ADD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_scatter_add(
    const unsigned char* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ dst_f32,
    unsigned long long src_off,
    unsigned long long outer,
    unsigned long long dst_axis,
    unsigned long long src_axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * src_axis * inner;
    if (gid >= total || inner == 0ULL || src_axis == 0ULL) return;

    unsigned long long tmp = gid;
    unsigned long long i = tmp % inner;
    tmp /= inner;
    unsigned long long sa = tmp % src_axis;
    unsigned long long o = tmp / src_axis;

    int dst_idx = index[gid];
    if (dst_idx < 0 || (unsigned long long)dst_idx >= dst_axis) return;

    unsigned long long dst_pos = (o * dst_axis + (unsigned long long)dst_idx) * inner + i;
    float v = fire_load_elem(src, src_off + (o * src_axis + sa) * inner + i, dtype_code);
    atomicAdd(&dst_f32[dst_pos], v);
}
"#
);

// 6. Wave 10 Complementary Math & Masked Ops

/// CUDA C++ batched pairwise Lp distance kernel (`fire_cuda_cdist_fwd`) supporting `p=0, 1, 2, inf`, and arbitrary `p > 0`.
pub const CUDA_CDIST_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_cdist_fwd(
    const unsigned char* __restrict__ x1,
    const unsigned char* __restrict__ x2,
    unsigned char* __restrict__ out,
    unsigned long long x1_off,
    unsigned long long x2_off,
    unsigned int batch,
    unsigned int n1,
    unsigned int n2,
    unsigned int d,
    float p,
    int dtype_code
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int b = blockIdx.z;
    if (b >= batch || i >= n1 || j >= n2) return;

    unsigned long long row1 = x1_off + ((unsigned long long)b * n1 + i) * d;
    unsigned long long row2 = x2_off + ((unsigned long long)b * n2 + j) * d;

    float res = 0.0f;
    if (p == 0.0f) {
        float cnt = 0.0f;
        for (unsigned int k = 0u; k < d; ++k) {
            float diff = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
            if (isnan(diff)) {
                cnt = diff;
                break;
            }
            if (diff != 0.0f) cnt += 1.0f;
        }
        res = cnt;
    } else if (p == 1.0f) {
        float acc = 0.0f;
        for (unsigned int k = 0u; k < d; ++k) {
            acc += fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
        }
        res = acc;
    } else if (p == 2.0f) {
        float max_abs = 0.0f;
        bool has_nan = false;
        for (unsigned int k = 0u; k < d; ++k) {
            float diff = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
            if (isnan(diff)) {
                has_nan = true;
                break;
            }
            if (diff > max_abs) max_abs = diff;
        }
        if (has_nan) {
            res = __uint_as_float(0x7FC00000u);
        } else if (max_abs == 0.0f || isinf(max_abs)) {
            res = max_abs;
        } else {
            float acc = 0.0f;
            for (unsigned int k = 0u; k < d; ++k) {
                float scaled = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code)) / max_abs;
                acc += scaled * scaled;
            }
            res = max_abs * sqrtf(acc);
        }
    } else if (isinf(p) && p > 0.0f) {
        float best = 0.0f;
        for (unsigned int k = 0u; k < d; ++k) {
            float diff = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
            if (isnan(diff) || (!isnan(best) && diff > best)) best = diff;
        }
        res = best;
    } else {
        float max_abs = 0.0f;
        bool has_nan = false;
        for (unsigned int k = 0u; k < d; ++k) {
            float diff = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code));
            if (isnan(diff)) {
                has_nan = true;
                break;
            }
            if (diff > max_abs) max_abs = diff;
        }
        if (has_nan) {
            res = __uint_as_float(0x7FC00000u);
        } else if (max_abs == 0.0f || isinf(max_abs)) {
            res = max_abs;
        } else {
            float acc = 0.0f;
            for (unsigned int k = 0u; k < d; ++k) {
                float scaled = fabsf(fire_load_elem(x1, row1 + k, dtype_code) - fire_load_elem(x2, row2 + k, dtype_code)) / max_abs;
                acc += powf(scaled, p);
            }
            res = max_abs * powf(acc, 1.0f / p);
        }
    }

    fire_store_elem(out, ((unsigned long long)b * n1 + i) * n2 + j, dtype_code, res);
}
"#
);

/// CUDA C++ special unary math kernel (`fire_cuda_special_unary`) covering 20 `fire.special` functions.
pub const CUDA_SPECIAL_UNARY_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_digammaf(float x) {
    if (isnan(x)) return x;
    if (x == 0.0f) return copysignf(__uint_as_float(0x7F800000u), -x);
    float res = 0.0f;
    if (x < 0.0f) {
        const float PI = 3.14159265358979323846f;
        if (x == floorf(x)) return __uint_as_float(0x7FC00000u);
        float frac = x - floorf(x);
        if (frac == 0.0f) return __uint_as_float(0x7FC00000u);
        res = -PI / tanf(PI * ((frac == 1.0f) ? x : frac));
        x = 1.0f - x;
    }
    while (x < 6.0f) {
        res -= 1.0f / x;
        x += 1.0f;
    }
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    res += logf(x) - 0.5f * inv
        - inv2 * (0.08333333333333333f
        - inv2 * (0.008333333333333333f
        - inv2 * (0.003968253968253968f
        - inv2 * 0.004166666666666667f)));
    return res;
}

extern "C" __global__ void fire_cuda_special_unary(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    unsigned int op_code,
    float param,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float v = fire_load_elem(x, x_off + idx, dtype_code);
    float r = v;
    switch (op_code) {
        case 0u:  r = erff(v); break;
        case 1u:  r = erfcf(v); break;
        case 2u:  r = erfinvf(v); break;
        case 3u:  r = exp2f(v); break;
        case 4u:  r = log2f(v); break;
        case 5u:  r = log10f(v); break;
        case 6u:  r = expm1f(v); break;
        case 7u:  r = log1pf(v); break;
        case 8u:  r = lgammaf(v); break;
        case 9u:  r = fire_digammaf(v); break;
        case 10u: {
            float z = v;
            if (param >= 0.0f && !isnan(z)) {
                z = fminf(fmaxf(z, param), 1.0f - param);
            }
            r = logf(z / (1.0f - z));
            break;
        }
        case 11u: r = 1.0f / (1.0f + expf(-v)); break;
        case 12u: {
            if (v == 0.0f) r = 1.0f;
            else {
                float px = 3.14159265358979323846f * v;
                r = sinf(px) / px;
            }
            break;
        }
        case 13u: r = normcdff(v); break;
        case 14u: r = normcdfinvf(v); break;
        case 15u: r = j0f(v); break;
        case 16u: r = j1f(v); break;
        case 17u: r = cyl_bessel_i0f(v); break;
        case 18u: r = cyl_bessel_i1f(v); break;
        case 19u: {
            if (isnan(v)) r = v;
            else if (v > 0.0f) r = -v * logf(v);
            else if (v == 0.0f) r = 0.0f;
            else r = __uint_as_float(0xFF800000u);
            break;
        }
        default:  r = v; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}
"#
);

/// CUDA C++ special binary math kernel (`fire_cuda_special_binary`) covering 10 `fire.special` binary functions.
pub const CUDA_SPECIAL_BINARY_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_lgamma_sign(float v) {
    if (v < 0.0f) {
        float f = floorf(v);
        if (v != f && fmodf(-f, 2.0f) != 0.0f) {
            return -1.0f;
        }
    }
    return 1.0f;
}

extern "C" __global__ void fire_cuda_special_binary(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = fire_load_elem(a, a_off + idx, dtype_code);
    float y = fire_load_elem(b, b_off + idx, dtype_code);
    float r = 0.0f;
    switch (op_code) {
        case 0u:
            r = (x == 0.0f && !isnan(y)) ? 0.0f : (x * logf(y));
            break;
        case 1u:
            r = (x == 0.0f && !isnan(y)) ? 0.0f : (x * log1pf(y));
            break;
        case 2u: {
            if (isnan(x) || isnan(y)) r = __uint_as_float(0x7FC00000u);
            else {
                float hi = fmaxf(x, y);
                float lo = fminf(x, y);
                r = isinf(hi) ? hi : (hi + log1pf(expf(lo - hi)));
            }
            break;
        }
        case 3u: {
            if (isnan(x) || isnan(y)) r = __uint_as_float(0x7FC00000u);
            else {
                float hi = fmaxf(x, y);
                float lo = fminf(x, y);
                r = isinf(hi) ? hi : (hi + log2f(1.0f + exp2f(lo - hi)));
            }
            break;
        }
        case 4u: r = hypotf(x, y); break;
        case 5u: r = atan2f(x, y); break;
        case 6u: r = powf(x, y); break;
        case 7u: {
            float s = fire_lgamma_sign(x) * fire_lgamma_sign(y) * fire_lgamma_sign(x + y);
            r = s * expf(lgammaf(x) + lgammaf(y) - lgammaf(x + y));
            break;
        }
        case 8u: r = copysignf(x, y); break;
        case 9u: r = fmodf(x, y); break;
        default: r = x + y; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}
"#
);

/// CUDA C++ standalone integer/boolean bitwise kernel (`fire_cuda_bitwise_int`) supporting `I32`/`I64`/`I8`/`U8`/`Bool`.
pub const CUDA_BITWISE_INT_SRC: &str = r#"
extern "C" __global__ void fire_cuda_bitwise_int(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int int_dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (int_dtype_code == 0) {
        int av = ((const int*)a)[a_off + idx];
        int bv = (op_code == 3u) ? 0 : ((const int*)b)[b_off + idx];
        int r = 0;
        if (op_code == 0u) r = av & bv;
        else if (op_code == 1u) r = av | bv;
        else if (op_code == 2u) r = av ^ bv;
        else if (op_code == 3u) r = ~av;
        else if (op_code == 4u) {
            unsigned int s = (unsigned int)bv;
            r = (s < 32u) ? (int)((unsigned int)av << s) : 0;
        } else {
            unsigned int s = (unsigned int)bv;
            r = (s < 32u) ? (av >> s) : ((av < 0) ? -1 : 0);
        }
        ((int*)out)[idx] = r;
    } else if (int_dtype_code == 1) {
        long long av = ((const long long*)a)[a_off + idx];
        long long bv = (op_code == 3u) ? 0LL : ((const long long*)b)[b_off + idx];
        long long r = 0LL;
        if (op_code == 0u) r = av & bv;
        else if (op_code == 1u) r = av | bv;
        else if (op_code == 2u) r = av ^ bv;
        else if (op_code == 3u) r = ~av;
        else if (op_code == 4u) {
            unsigned long long s = (unsigned long long)bv;
            r = (s < 64ULL) ? (long long)((unsigned long long)av << s) : 0LL;
        } else {
            unsigned long long s = (unsigned long long)bv;
            r = (s < 64ULL) ? (av >> s) : ((av < 0LL) ? -1LL : 0LL);
        }
        ((long long*)out)[idx] = r;
    } else if (int_dtype_code == 2) {
        signed char av = ((const signed char*)a)[a_off + idx];
        signed char bv = (op_code == 3u) ? (signed char)0 : ((const signed char*)b)[b_off + idx];
        int r = 0;
        if (op_code == 0u) r = ((int)av) & ((int)bv);
        else if (op_code == 1u) r = ((int)av) | ((int)bv);
        else if (op_code == 2u) r = ((int)av) ^ ((int)bv);
        else if (op_code == 3u) r = ~((int)av);
        else if (op_code == 4u) {
            unsigned int s = (unsigned int)(unsigned char)bv;
            r = (s < 8u) ? (int)((unsigned int)(unsigned char)av << s) : 0;
        } else {
            unsigned int s = (unsigned int)(unsigned char)bv;
            r = (s < 8u) ? (((int)av) >> s) : ((av < 0) ? -1 : 0);
        }
        ((signed char*)out)[idx] = (signed char)r;
    } else if (int_dtype_code == 3) {
        unsigned char av = a[a_off + idx];
        unsigned char bv = (op_code == 3u) ? (unsigned char)0u : b[b_off + idx];
        unsigned int r = 0u;
        if (op_code == 0u) r = (unsigned int)av & (unsigned int)bv;
        else if (op_code == 1u) r = (unsigned int)av | (unsigned int)bv;
        else if (op_code == 2u) r = (unsigned int)av ^ (unsigned int)bv;
        else if (op_code == 3u) r = ~((unsigned int)av);
        else if (op_code == 4u) {
            unsigned int s = (unsigned int)bv;
            r = (s < 8u) ? ((unsigned int)av << s) : 0u;
        } else {
            unsigned int s = (unsigned int)bv;
            r = (s < 8u) ? ((unsigned int)av >> s) : 0u;
        }
        out[idx] = (unsigned char)(r & 0xFFu);
    } else {
        unsigned char av = (a[a_off + idx] != 0u) ? (unsigned char)1u : (unsigned char)0u;
        unsigned char bv = (op_code == 3u) ? (unsigned char)0u : ((b[b_off + idx] != 0u) ? (unsigned char)1u : (unsigned char)0u);
        unsigned char r = 0u;
        if (op_code == 0u) r = av & bv;
        else if (op_code == 1u) r = av | bv;
        else if (op_code == 2u) r = av ^ bv;
        else if (op_code == 3u) r = (av == 0u) ? (unsigned char)1u : (unsigned char)0u;
        else r = 0u;
        out[idx] = r;
    }
}
"#;

/// CUDA C++ masked axis reduction kernel (`fire_cuda_masked_reduce`) supporting `sum`/`mean`/`var`/`max`/`min`/`prod`.
pub const CUDA_MASKED_REDUCE_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_masked_reduce(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ mask,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long m_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    unsigned long long count = 0ULL;
    float sum = 0.0f;
    float prod = 1.0f;
    float mean = 0.0f;
    float m2 = 0.0f;
    float best = (op_code == 4u) ? __uint_as_float(0x7F800000u) : __uint_as_float(0xFF800000u);

    for (unsigned long long a = 0ULL; a < axis; ++a) {
        unsigned long long offset = base + a * inner;
        if (mask[m_off + offset] == 0u) continue;
        float v = fire_load_elem(x, x_off + offset, dtype_code);
        count += 1ULL;
        if (op_code == 0u || op_code == 1u) {
            sum += v;
        } else if (op_code == 2u) {
            float delta = v - mean;
            mean += delta / (float)count;
            m2 += delta * (v - mean);
        } else if (op_code == 3u) {
            if (count == 1ULL || isnan(v) || (!isnan(best) && v > best)) best = v;
        } else if (op_code == 4u) {
            if (count == 1ULL || isnan(v) || (!isnan(best) && v < best)) best = v;
        } else {
            prod *= v;
        }
    }

    float res = 0.0f;
    if (op_code == 0u) {
        res = sum;
    } else if (op_code == 1u) {
        res = (count > 0ULL) ? (sum / (float)count) : __uint_as_float(0x7FC00000u);
    } else if (op_code == 2u) {
        res = (count > 0ULL) ? (m2 / (float)count) : __uint_as_float(0x7FC00000u);
    } else if (op_code == 3u || op_code == 4u) {
        res = best;
    } else {
        res = prod;
    }
    fire_store_elem(out, slice, dtype_code, res);
}
"#
);
