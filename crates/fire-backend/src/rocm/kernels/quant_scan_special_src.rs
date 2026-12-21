//! Quantization, scan/tensor-op, and special/bitwise/masked HIP C++ kernel sources for ROCm HIPRTC.

/// HIP C++ Quantization kernels (`fire_hip_int8_linear`, `fire_hip_int4_linear`,
/// `fire_hip_nf4_linear`, `fire_hip_fake_quantize_per_tensor`, `fire_hip_fake_quantize_per_channel`).
pub const HIP_QUANT_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_int8_linear(
    const unsigned char* __restrict__ x,
    const signed char* __restrict__ w_q,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    int has_bias,
    int dtype_code
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;

    float acc = 0.0f;
    unsigned long long x_base = (unsigned long long)row * k;
    unsigned long long w_base = (unsigned long long)col * k;
    for (unsigned int i = 0u; i < k; ++i) {
        acc += fire_load_elem(x, x_base + i, dtype_code) * (float)w_q[w_base + i];
    }
    float val = acc * scales[col];
    if (has_bias != 0) val += fire_load_elem(bias, col, dtype_code);
    fire_store_elem(out, (unsigned long long)row * n + col, dtype_code, val);
}

extern "C" __global__ void fire_hip_int4_linear(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w_packed,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned int group_size,
    int has_zeros,
    int has_bias,
    int dtype_code
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n || group_size == 0u) return;

    unsigned int groups_per_row = (k + group_size - 1u) / group_size;
    unsigned int packed_k = (k + 1u) / 2u;
    unsigned long long x_base = (unsigned long long)row * k;
    unsigned long long w_base = (unsigned long long)col * packed_k;

    float acc = 0.0f;
    for (unsigned int i = 0u; i < k; ++i) {
        unsigned char byte = w_packed[w_base + (i >> 1u)];
        unsigned int nibble = ((i & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
        unsigned int g = i / group_size;
        unsigned long long g_idx = (unsigned long long)col * groups_per_row + g;
        float sc = scales[g_idx];
        float zp = (has_zeros != 0) ? zeros[g_idx] : 8.0f;
        float w = ((float)nibble - zp) * sc;
        acc += fire_load_elem(x, x_base + i, dtype_code) * w;
    }
    if (has_bias != 0) acc += fire_load_elem(bias, col, dtype_code);
    fire_store_elem(out, (unsigned long long)row * n + col, dtype_code, acc);
}

__device__ __forceinline__ float fire_nf4_dequant_lut(unsigned int idx) {
    switch (idx & 0x0Fu) {
        case 0u:  return -1.0f;
        case 1u:  return -0.6961928009986877f;
        case 2u:  return -0.5250730514526367f;
        case 3u:  return -0.39491748809814453f;
        case 4u:  return -0.28444138169288635f;
        case 5u:  return -0.18477343022823334f;
        case 6u:  return -0.09105003625154495f;
        case 7u:  return  0.0f;
        case 8u:  return  0.07958029955625534f;
        case 9u:  return  0.16093020141124725f;
        case 10u: return  0.24611230194568634f;
        case 11u: return  0.33791524171829224f;
        case 12u: return  0.44070982933044434f;
        case 13u: return  0.5626170039176941f;
        case 14u: return  0.7229568362236023f;
        default:  return  1.0f;
    }
}

extern "C" __global__ void fire_hip_nf4_linear(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w_packed,
    const float* __restrict__ absmax,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned int group_size,
    int has_bias,
    int dtype_code
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n || group_size == 0u) return;

    unsigned int groups_per_row = (k + group_size - 1u) / group_size;
    unsigned int packed_k = (k + 1u) / 2u;
    unsigned long long x_base = (unsigned long long)row * k;
    unsigned long long w_base = (unsigned long long)col * packed_k;

    float acc = 0.0f;
    for (unsigned int i = 0u; i < k; ++i) {
        unsigned char byte = w_packed[w_base + (i >> 1u)];
        unsigned int nibble = ((i & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
        unsigned int g = i / group_size;
        float sc = absmax[(unsigned long long)col * groups_per_row + g];
        float w = fire_nf4_dequant_lut(nibble) * sc;
        acc += fire_load_elem(x, x_base + i, dtype_code) * w;
    }
    if (has_bias != 0) acc += fire_load_elem(bias, col, dtype_code);
    fire_store_elem(out, (unsigned long long)row * n + col, dtype_code, acc);
}

extern "C" __global__ void fire_hip_fake_quantize_per_tensor(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long n,
    float scale,
    int zero_point,
    int quant_min,
    int quant_max,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = fire_load_elem(x, idx, dtype_code);
    float q = rintf(v / scale) + (float)zero_point;
    q = fminf(fmaxf(q, (float)quant_min), (float)quant_max);
    fire_store_elem(out, idx, dtype_code, (q - (float)zero_point) * scale);
}

extern "C" __global__ void fire_hip_fake_quantize_per_channel(
    const unsigned char* __restrict__ x,
    const float* __restrict__ scales,
    const int* __restrict__ zero_points,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long channels,
    unsigned long long inner,
    int quant_min,
    int quant_max,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * channels * inner;
    if (idx >= total || channels == 0ULL || inner == 0ULL) return;
    unsigned long long c = (idx / inner) % channels;
    float sc = scales[c];
    int zp = zero_points[c];
    float v = fire_load_elem(x, idx, dtype_code);
    float q = rintf(v / sc) + (float)zp;
    q = fminf(fmaxf(q, (float)quant_min), (float)quant_max);
    fire_store_elem(out, idx, dtype_code, (q - (float)zp) * sc);
}
"#
);

/// HIP C++ Scan, Search, Membership, Scatter, and Pairwise Distance kernels
/// (`fire_hip_cumsum_scan`, `fire_hip_cummax_cummin`, `fire_hip_logcumsumexp`,
/// `fire_hip_searchsorted`, `fire_hip_isin`, `fire_hip_scatter_add`, `fire_hip_cdist_fwd`).
pub const HIP_TENSOR_OPS_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_cumsum_scan(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= outer * inner || axis == 0ULL) return;
    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float acc = 0.0f;
    for (unsigned long long a = 0ULL; a < axis; ++a) {
        acc += fire_load_elem(x, base + a * inner, dtype_code);
        fire_store_elem(out, base + a * inner, dtype_code, acc);
    }
}

extern "C" __global__ void fire_hip_cummax_cummin(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ values_out,
    int* __restrict__ indices_out,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int is_min,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= outer * inner || axis == 0ULL) return;
    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float best = fire_load_elem(x, base, dtype_code);
    int best_idx = 0;
    fire_store_elem(values_out, base, dtype_code, best);
    if (indices_out != 0) indices_out[base] = 0;

    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, base + a * inner, dtype_code);
        int better = (is_min != 0)
            ? (v <= best || (fire_isnan_f32(v) && !fire_isnan_f32(best)))
            : (v >= best || (fire_isnan_f32(v) && !fire_isnan_f32(best)));
        if (better) {
            best = v;
            best_idx = (int)a;
        }
        fire_store_elem(values_out, base + a * inner, dtype_code, best);
        if (indices_out != 0) indices_out[base + a * inner] = best_idx;
    }
}

extern "C" __global__ void fire_hip_logcumsumexp(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= outer * inner || axis == 0ULL) return;
    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float acc = fire_load_elem(x, base, dtype_code);
    fire_store_elem(out, base, dtype_code, acc);
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, base + a * inner, dtype_code);
        if (fire_isnan_f32(acc) || fire_isnan_f32(v)) {
            acc = fire_qnan_f32();
        } else {
            float hi = fmaxf(acc, v);
            float lo = fminf(acc, v);
            acc = fire_isinf_f32(hi) ? hi : (hi + log1pf(expf(lo - hi)));
        }
        fire_store_elem(out, base + a * inner, dtype_code, acc);
    }
}

extern "C" __global__ void fire_hip_searchsorted(
    const unsigned char* __restrict__ sorted_seq,
    const unsigned char* __restrict__ values,
    int* __restrict__ out,
    unsigned long long batch,
    unsigned long long seq_len,
    unsigned long long num_values,
    int seq_is_1d,
    int right_mode,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batch * num_values;
    if (flat >= total) return;

    unsigned long long b = flat / num_values;
    unsigned long long seq_base = (seq_is_1d != 0) ? 0ULL : (b * seq_len);
    float target = fire_load_elem(values, flat, dtype_code);
    if (fire_isnan_f32(target)) {
        out[flat] = (int)seq_len;
        return;
    }

    unsigned long long lo = 0ULL;
    unsigned long long hi = seq_len;
    while (lo < hi) {
        unsigned long long mid = lo + ((hi - lo) >> 1ULL);
        float mv = fire_load_elem(sorted_seq, seq_base + mid, dtype_code);
        int go_right = (right_mode != 0) ? (mv <= target) : (mv < target);
        if (go_right) lo = mid + 1ULL;
        else hi = mid;
    }
    out[flat] = (int)lo;
}

extern "C" __global__ void fire_hip_isin(
    const unsigned char* __restrict__ elements,
    const unsigned char* __restrict__ test_elements,
    unsigned char* __restrict__ out_mask,
    unsigned long long n_elems,
    unsigned long long n_test,
    int invert,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float e = fire_load_elem(elements, idx, dtype_code);
    unsigned char found = 0u;
    for (unsigned long long j = 0ULL; j < n_test; ++j) {
        float t = fire_load_elem(test_elements, j, dtype_code);
        if (e == t) {
            found = 1u;
            break;
        }
    }
    out_mask[idx] = (invert != 0) ? (unsigned char)(1u - found) : found;
}

extern "C" __global__ void fire_hip_scatter_add(
    const unsigned char* __restrict__ src,
    const int* __restrict__ indices,
    float* __restrict__ dst,
    unsigned long long outer,
    unsigned long long src_axis,
    unsigned long long dst_axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * src_axis * inner;
    if (flat >= total || inner == 0ULL) return;

    unsigned long long i = flat % inner;
    unsigned long long t = flat / inner;
    unsigned long long o = t / src_axis;

    int dst_pos = indices[flat];
    if (dst_pos < 0 || (unsigned long long)dst_pos >= dst_axis) return;
    float v = fire_load_elem(src, flat, dtype_code);
    atomicAdd(&dst[(o * dst_axis + (unsigned long long)dst_pos) * inner + i], v);
}

extern "C" __global__ void fire_hip_cdist_fwd(
    const unsigned char* __restrict__ x1,
    const unsigned char* __restrict__ x2,
    unsigned char* __restrict__ out,
    unsigned int batch,
    unsigned int p_len,
    unsigned int r_len,
    unsigned int feat_dim,
    float p_norm,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * p_len * r_len;
    if (idx >= total) return;

    unsigned int ri = (unsigned int)(idx % r_len);
    unsigned long long t = idx / r_len;
    unsigned int pi = (unsigned int)(t % p_len);
    unsigned int b = (unsigned int)(t / p_len);

    unsigned long long x1_base = ((unsigned long long)b * p_len + pi) * feat_dim;
    unsigned long long x2_base = ((unsigned long long)b * r_len + ri) * feat_dim;

    float dist = 0.0f;
    if (p_norm == 2.0f) {
        float max_abs = 0.0f;
        int has_nan = 0;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            float diff = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code));
            if (fire_isnan_f32(diff)) {
                has_nan = 1;
                break;
            }
            if (diff > max_abs) max_abs = diff;
        }
        if (has_nan != 0) {
            dist = fire_qnan_f32();
        } else if (max_abs == 0.0f || fire_isinf_f32(max_abs)) {
            dist = max_abs;
        } else {
            float acc = 0.0f;
            for (unsigned int d = 0u; d < feat_dim; ++d) {
                float scaled = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code)) / max_abs;
                acc += scaled * scaled;
            }
            dist = max_abs * sqrtf(acc);
        }
    } else if (p_norm == 1.0f) {
        float acc = 0.0f;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            acc += fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code));
        }
        dist = acc;
    } else if (p_norm == 0.0f) {
        float cnt = 0.0f;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            float diff = fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code);
            if (fire_isnan_f32(diff)) {
                cnt = diff;
                break;
            }
            if (diff != 0.0f) cnt += 1.0f;
        }
        dist = cnt;
    } else if (fire_isinf_f32(p_norm) && p_norm > 0.0f) {
        float mx = 0.0f;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            float diff = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code));
            if (fire_isnan_f32(diff) || (!fire_isnan_f32(mx) && diff > mx)) mx = diff;
        }
        dist = mx;
    } else {
        float max_abs = 0.0f;
        int has_nan = 0;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            float diff = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code));
            if (fire_isnan_f32(diff)) {
                has_nan = 1;
                break;
            }
            if (diff > max_abs) max_abs = diff;
        }
        if (has_nan != 0) {
            dist = fire_qnan_f32();
        } else if (max_abs == 0.0f || fire_isinf_f32(max_abs)) {
            dist = max_abs;
        } else {
            float acc = 0.0f;
            for (unsigned int d = 0u; d < feat_dim; ++d) {
                float scaled = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code)) / max_abs;
                acc += powf(scaled, p_norm);
            }
            dist = max_abs * powf(acc, 1.0f / p_norm);
        }
    }
    fire_store_elem(out, idx, dtype_code, dist);
}
"#
);

/// HIP C++ Special math, integer bitwise, and masked reduction kernels
/// (`fire_hip_special_unary`, `fire_hip_special_binary`, `fire_hip_bitwise_int`, `fire_hip_masked_reduce`).
pub const HIP_SPECIAL_BITWISE_MASKED_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_digamma_f32(float x) {
    if (fire_isnan_f32(x)) return x;
    if (x == 0.0f) return copysignf(fire_u32_to_f32(0x7F800000u), -x);
    float res = 0.0f;
    if (x < 0.0f) {
        const float PI = 3.14159265358979323846f;
        if (floorf(x) == x) return fire_qnan_f32();
        float frac = x - floorf(x);
        if (frac == 0.0f) return fire_qnan_f32();
        res -= PI / tanf(PI * ((frac == 1.0f) ? x : frac));
        x = 1.0f - x;
    }
    while (x < 6.0f) {
        res -= 1.0f / x;
        x += 1.0f;
    }
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    res += logf(x) - 0.5f * inv - inv2 * (1.0f / 12.0f - inv2 * (1.0f / 120.0f - inv2 / 252.0f));
    return res;
}

__device__ __forceinline__ float fire_i0_f32(float x) {
    float ax = fabsf(x);
    if (fire_isinf_f32(ax)) return fire_u32_to_f32(0x7F800000u);
    if (ax < 3.75f) {
        float y = (x / 3.75f);
        y *= y;
        return 1.0f + y * (3.5156229f + y * (3.0899424f + y * (1.2067492f
            + y * (0.2659732f + y * (0.0360768f + y * 0.0045813f)))));
    }
    float y = 3.75f / ax;
    float poly = 0.39894228f + y * (0.01328592f + y * (0.00225319f
        + y * (-0.00157565f + y * (0.00916281f + y * (-0.02057706f
        + y * (0.02635537f + y * (-0.01647633f + y * 0.00392377f)))))));
    float h = expf(0.5f * ax);
    return (h / sqrtf(ax)) * poly * h;
}

extern "C" __global__ void fire_hip_special_unary(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = fire_load_elem(x, idx, dtype_code);
    float r = v;
    switch (op_code) {
        case 0u:  r = lgammaf(v); break;
        case 1u:  r = fire_digamma_f32(v); break;
        case 2u:  r = erff(v); break;
        case 3u:  r = erfcf(v); break;
        case 4u:  r = 0.5f * erfcf(-v * 0.7071067811865475244f); break;
        case 5u:  r = fire_i0_f32(v); break;
        case 6u:  {
            float px = 3.14159265358979323846f * v;
            r = (fabsf(px) < 1.0e-6f) ? 1.0f : (sinf(px) / px);
            break;
        }
        case 7u: {
            if (fire_isnan_f32(v)) r = v;
            else if (v > 0.0f) r = -v * logf(v);
            else if (v == 0.0f) r = 0.0f;
            else r = fire_u32_to_f32(0xFF800000u);
            break;
        }
        case 8u:  r = logf(v / (1.0f - v)); break;
        case 9u:  r = exp2f(v); break;
        case 10u: r = log2f(v); break;
        case 11u: r = log10f(v); break;
        case 12u: r = tanf(v); break;
        case 13u: r = asinhf(v); break;
        case 14u: r = acoshf(v); break;
        case 15u: r = atanhf(v); break;
        case 16u: r = cbrtf(v); break;
        default:  r = v; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}

extern "C" __global__ void fire_hip_special_binary(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float av = fire_load_elem(a, idx, dtype_code);
    float bv = fire_load_elem(b, idx, dtype_code);
    float r = 0.0f;
    switch (op_code) {
        case 0u: r = atan2f(av, bv); break;
        case 1u: r = hypotf(av, bv); break;
        case 2u: r = powf(av, bv); break;
        case 3u: r = copysignf(av, bv); break;
        case 4u: r = fmodf(av, bv); break;
        case 5u: r = remainderf(av, bv); break;
        case 6u: r = (av == 0.0f && !fire_isnan_f32(bv)) ? 0.0f : (av * logf(bv)); break;
        case 7u: r = (av == 0.0f && !fire_isnan_f32(bv)) ? 0.0f : (av * log1pf(bv)); break;
        case 8u: {
            if (fire_isnan_f32(av) || fire_isnan_f32(bv)) {
                r = fire_qnan_f32();
            } else {
                float hi = fmaxf(av, bv);
                float lo = fminf(av, bv);
                r = fire_isinf_f32(hi) ? hi : (hi + log1pf(expf(lo - hi)));
            }
            break;
        }
        case 9u: {
            if (fire_isnan_f32(av) || fire_isnan_f32(bv)) {
                r = fire_qnan_f32();
            } else {
                float hi = fmaxf(av, bv);
                float lo = fminf(av, bv);
                r = fire_isinf_f32(hi) ? hi : (hi + log2f(1.0f + exp2f(lo - hi)));
            }
            break;
        }
        default: r = av + bv; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}

extern "C" __global__ void fire_hip_bitwise_int(
    const long long* __restrict__ a,
    const long long* __restrict__ b,
    long long* __restrict__ out,
    unsigned long long n,
    unsigned int op_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    long long av = a[idx];
    long long bv = (b != 0) ? b[idx] : 0LL;
    long long r = 0LL;
    switch (op_code) {
        case 0u: r = av & bv; break;
        case 1u: r = av | bv; break;
        case 2u: r = av ^ bv; break;
        case 3u: r = ~av; break;
        case 4u:
            r = (bv >= 0LL && bv < 64LL)
                ? (long long)(((unsigned long long)av) << (unsigned long long)bv)
                : 0LL;
            break;
        case 5u:
            r = (bv >= 0LL && bv < 64LL)
                ? (av >> (unsigned long long)bv)
                : ((av < 0LL) ? -1LL : 0LL);
            break;
        case 6u:
            r = (bv >= 0LL && bv < 64LL)
                ? (long long)(((unsigned long long)av) >> (unsigned long long)bv)
                : 0LL;
            break;
        default: r = av; break;
    }
    out[idx] = r;
}

extern "C" __global__ void fire_hip_masked_reduce(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ mask,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= outer * inner) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    unsigned long long count = 0ULL;
    float sum = 0.0f;
    float best_max = fire_u32_to_f32(0xFF800000u);
    float best_min = fire_u32_to_f32(0x7F800000u);

    for (unsigned long long a = 0ULL; a < axis; ++a) {
        unsigned long long pos = base + a * inner;
        if (mask[pos] == 0u) continue;
        float v = fire_load_elem(x, pos, dtype_code);
        if (count == 0ULL) {
            best_max = v;
            best_min = v;
        } else {
            if (fire_isnan_f32(v) || (!fire_isnan_f32(best_max) && v > best_max)) best_max = v;
            if (fire_isnan_f32(v) || (!fire_isnan_f32(best_min) && v < best_min)) best_min = v;
        }
        sum += v;
        count += 1ULL;
    }

    float res = 0.0f;
    if (op_code == 0u) {
        res = sum;
    } else if (op_code == 1u) {
        res = (count > 0ULL) ? (sum / (float)count) : fire_qnan_f32();
    } else if (op_code == 2u) {
        res = (count > 0ULL) ? best_max : fire_u32_to_f32(0xFF800000u);
    } else {
        res = (count > 0ULL) ? best_min : fire_u32_to_f32(0x7F800000u);
    }
    fire_store_elem(out, slice, dtype_code, res);
}
"#
);
