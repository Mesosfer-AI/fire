//! Core, attention, and spatial HIP C++ kernel sources for ROCm HIPRTC.

/// HIP C++ elementwise unary kernel (`fire_hip_unary`) covering all 32 [`crate::UnaryOp`] variants.
pub const HIP_UNARY_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_unary(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = fire_load_elem(x, x_offset + idx, dtype_code);
    float r = v;
    switch (op_code) {
        case 0u:  r = -v; break;
        case 1u:  r = fabsf(v); break;
        case 2u:  r = expf(v); break;
        case 3u:  r = logf(v); break;
        case 4u:  r = sqrtf(v); break;
        case 5u:  r = rsqrtf(v); break;
        case 6u:  r = v / (1.0f + expf(-v)); break;
        case 7u:  r = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f)); break;
        case 8u:  r = (fire_isnan_f32(v) || v > 0.0f) ? v : 0.0f; break;
        case 9u:  r = tanhf(v); break;
        case 10u: r = 1.0f / (1.0f + expf(-v)); break;
        case 11u: r = sinf(v); break;
        case 12u: r = cosf(v); break;
        case 13u: r = v * v; break;
        case 14u: r = 1.0f / v; break;
        case 15u: r = asinf(v); break;
        case 16u: r = acosf(v); break;
        case 17u: r = atanf(v); break;
        case 18u: r = sinhf(v); break;
        case 19u: r = coshf(v); break;
        case 20u: r = erff(v); break;
        case 21u: r = erfcf(v); break;
        case 22u: r = expm1f(v); break;
        case 23u: r = log1pf(v); break;
        case 24u: r = floorf(v); break;
        case 25u: r = ceilf(v); break;
        case 26u: r = rintf(v); break;
        case 27u: r = truncf(v); break;
        case 28u: r = fire_isnan_f32(v) ? v : ((v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f)); break;
        case 29u: r = acoshf(v); break;
        case 30u: r = asinhf(v); break;
        case 31u: r = atanhf(v); break;
        default:  r = v; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}
"#
);

/// HIP C++ dense and N-D strided broadcast binary kernels (`fire_hip_binary_dense`,
/// `fire_hip_binary_broadcast`) covering all [`crate::BinaryOp`] variants with NaN propagation.
pub const HIP_BINARY_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_apply_binary(unsigned int op_code, float a, float b) {
    switch (op_code) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 3u: return a / b;
        case 4u: return (fire_isnan_f32(a) || fire_isnan_f32(b)) ? fire_qnan_f32() : fmaxf(a, b);
        case 5u: return (fire_isnan_f32(a) || fire_isnan_f32(b)) ? fire_qnan_f32() : fminf(a, b);
        default: return a + b;
    }
}

extern "C" __global__ void fire_hip_binary_dense(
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
    float av = fire_load_elem(a, a_off + idx, dtype_code);
    float bv = fire_load_elem(b, b_off + idx, dtype_code);
    fire_store_elem(out, idx, dtype_code, fire_apply_binary(op_code, av, bv));
}

extern "C" __global__ void fire_hip_binary_broadcast(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    const unsigned long long* __restrict__ out_dims,
    const unsigned long long* __restrict__ a_strides,
    const unsigned long long* __restrict__ b_strides,
    unsigned int rank,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (flat >= n) return;
    unsigned long long rem = flat;
    unsigned long long ai = a_off;
    unsigned long long bi = b_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = out_dims[d];
        unsigned long long coord = rem % dim;
        rem /= dim;
        ai += coord * a_strides[d];
        bi += coord * b_strides[d];
    }
    float av = fire_load_elem(a, ai, dtype_code);
    float bv = fire_load_elem(b, bi, dtype_code);
    fire_store_elem(out, flat, dtype_code, fire_apply_binary(op_code, av, bv));
}
"#
);

/// HIP C++ 16x16 LDS (`__shared__`) tiled batched GEMM (`fire_hip_matmul_tiled`).
pub const HIP_MATMUL_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_matmul_tiled(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ c,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned int batch,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    int dtype_code
) {
    const unsigned int TILE = 16u;
    __shared__ float tile_a[16][16];
    __shared__ float tile_b[16][16];

    unsigned int b_idx = blockIdx.z;
    if (b_idx >= batch) return;
    unsigned int row = blockIdx.y * TILE + threadIdx.y;
    unsigned int col = blockIdx.x * TILE + threadIdx.x;

    unsigned long long a_base = a_off + (unsigned long long)b_idx * m * k;
    unsigned long long b_base = b_off + (unsigned long long)b_idx * k * n;
    unsigned long long c_base = (unsigned long long)b_idx * m * n;

    float acc = 0.0f;
    unsigned int num_tiles = (k + TILE - 1u) / TILE;
    for (unsigned int t = 0u; t < num_tiles; ++t) {
        unsigned int a_col = t * TILE + threadIdx.x;
        unsigned int b_row = t * TILE + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k)
            ? fire_load_elem(a, a_base + (unsigned long long)row * k + a_col, dtype_code)
            : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n)
            ? fire_load_elem(b, b_base + (unsigned long long)b_row * n + col, dtype_code)
            : 0.0f;
        __syncthreads();
        for (unsigned int i = 0u; i < TILE; ++i) {
            acc += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        fire_store_elem(c, c_base + (unsigned long long)row * n + col, dtype_code, acc);
    }
}
"#
);

/// HIP C++ numerically stable softmax / log_softmax (`fire_hip_softmax`).
pub const HIP_SOFTMAX_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_softmax(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int log_mode,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float max_val = fire_load_elem(x, x_off + base, dtype_code);
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
        if (v > max_val || fire_isnan_f32(v)) max_val = v;
    }

    float sum_exp = 0.0f;
    for (unsigned long long a = 0ULL; a < axis; ++a) {
        float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
        sum_exp += expf(v - max_val);
    }

    if (log_mode != 0) {
        float log_sum = logf(sum_exp);
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            fire_store_elem(out, base + a * inner, dtype_code, (v - max_val) - log_sum);
        }
    } else {
        float inv_sum = 1.0f / sum_exp;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            fire_store_elem(out, base + a * inner, dtype_code, expf(v - max_val) * inv_sum);
        }
    }
}
"#
);

/// HIP C++ fused RMSNorm forward (`fire_hip_rms_norm`).
pub const HIP_RMS_NORM_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_rms_norm(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float sum_sq = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, x_off + base + d, dtype_code);
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(sum_sq / (float)dim + eps);
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, x_off + base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, w_off + d, dtype_code) : 1.0f;
        fire_store_elem(out, base + d, dtype_code, v * inv_rms * w);
    }
}
"#
);

/// HIP C++ 16x16 tiled FP8 scaled GEMM (`fire_hip_scaled_mm`).
pub const HIP_SCALED_MM_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_scaled_mm(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long a_s0,
    unsigned long long a_s1,
    unsigned long long b_off,
    unsigned long long b_s0,
    unsigned long long b_s1,
    unsigned long long bias_off,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    float scale_a,
    float scale_b,
    int a_dtype_code,
    int b_dtype_code,
    int bias_dtype_code,
    int out_dtype_code,
    int has_bias
) {
    const unsigned int TILE = 16u;
    __shared__ float tile_a[16][16];
    __shared__ float tile_b[16][16];

    unsigned int row = blockIdx.y * TILE + threadIdx.y;
    unsigned int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    unsigned int num_tiles = (k + TILE - 1u) / TILE;
    for (unsigned int t = 0u; t < num_tiles; ++t) {
        unsigned int a_col = t * TILE + threadIdx.x;
        unsigned int b_row = t * TILE + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k)
            ? fire_load_elem(a, a_off + (unsigned long long)row * a_s0 + (unsigned long long)a_col * a_s1, a_dtype_code)
            : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n)
            ? fire_load_elem(b, b_off + (unsigned long long)b_row * b_s0 + (unsigned long long)col * b_s1, b_dtype_code)
            : 0.0f;
        __syncthreads();
        for (unsigned int i = 0u; i < TILE; ++i) {
            acc += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        float val = acc * (scale_a * scale_b);
        if (has_bias != 0) {
            val += fire_load_elem(bias, bias_off + (unsigned long long)col, bias_dtype_code);
        }
        fire_store_elem(out, (unsigned long long)row * n + col, out_dtype_code, val);
    }
}
"#
);

/// HIP C++ axis reduction (`fire_hip_reduce_axis`: Sum/Mean/Welford Var/Max) and `fire_hip_argmax`.
pub const HIP_REDUCE_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_reduce_axis(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float res = 0.0f;
    if (op_code == 0u || op_code == 1u) {
        float acc = 0.0f;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            acc += fire_load_elem(x, x_off + base + a * inner, dtype_code);
        }
        res = (op_code == 1u) ? (acc / (float)axis) : acc;
    } else if (op_code == 2u) {
        float mean = 0.0f;
        float m2 = 0.0f;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            float delta = v - mean;
            mean += delta / (float)(a + 1ULL);
            m2 += delta * (v - mean);
        }
        res = m2 / (float)axis;
    } else {
        float best = fire_load_elem(x, x_off + base, dtype_code);
        for (unsigned long long a = 1ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            if (v > best || fire_isnan_f32(v)) best = v;
        }
        res = best;
    }
    fire_store_elem(out, slice, dtype_code, res);
}

extern "C" __global__ void fire_hip_argmax(
    const unsigned char* __restrict__ x,
    long long* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float best_val = fire_load_elem(x, x_off + base, dtype_code);
    unsigned long long best_idx = 0ULL;
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
        if (v > best_val || (fire_isnan_f32(v) && !fire_isnan_f32(best_val))) {
            best_val = v;
            best_idx = a;
        }
    }
    out[slice] = (long long)best_idx;
}
"#
);

/// HIP C++ LayerNorm forward/backward and RMSNorm backward kernels
/// (`fire_hip_layer_norm_fwd`, `fire_hip_layer_norm_bwd`, `fire_hip_rms_norm_bwd`).
pub const HIP_NORM_EXT_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_layer_norm_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int has_bias,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float mean = 0.0f;
    float m2 = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, base + d, dtype_code);
        float delta = v - mean;
        mean += delta / (float)(d + 1ULL);
        m2 += delta * (v - mean);
    }
    float rstd = rsqrtf(m2 / (float)dim + eps);
    if (mean_out != 0) mean_out[row] = mean;
    if (rstd_out != 0) rstd_out[row] = rstd;

    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, base + d, dtype_code);
        float y = (v - mean) * rstd;
        if (has_weight != 0) y *= fire_load_elem(weight, d, dtype_code);
        if (has_bias != 0) y += fire_load_elem(bias, d, dtype_code);
        fire_store_elem(out, base + d, dtype_code, y);
    }
}

extern "C" __global__ void fire_hip_layer_norm_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    float* __restrict__ grad_weight,
    float* __restrict__ grad_bias,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float mean = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        mean += fire_load_elem(x, base + d, dtype_code);
    }
    mean /= (float)dim;

    float var = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float diff = fire_load_elem(x, base + d, dtype_code) - mean;
        var += diff * diff;
    }
    float rstd = rsqrtf(var / (float)dim + eps);

    float sum_dy = 0.0f;
    float sum_dy_xhat = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float go = fire_load_elem(grad_out, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        float xhat = (fire_load_elem(x, base + d, dtype_code) - mean) * rstd;
        float dy = go * w;
        sum_dy += dy;
        sum_dy_xhat += dy * xhat;
        if (grad_weight != 0) atomicAdd(&grad_weight[d], go * xhat);
        if (grad_bias != 0) atomicAdd(&grad_bias[d], go);
    }

    float inv_dim = 1.0f / (float)dim;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float go = fire_load_elem(grad_out, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        float xhat = (fire_load_elem(x, base + d, dtype_code) - mean) * rstd;
        float dy = go * w;
        float dx = (dy - (sum_dy + xhat * sum_dy_xhat) * inv_dim) * rstd;
        fire_store_elem(grad_x, base + d, dtype_code, dx);
    }
}

extern "C" __global__ void fire_hip_rms_norm_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    float* __restrict__ grad_weight,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float sum_sq = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, base + d, dtype_code);
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(sum_sq / (float)dim + eps);
    float inv_rms_3 = inv_rms * inv_rms * inv_rms;

    float dot_dy_x = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float go = fire_load_elem(grad_out, base + d, dtype_code);
        float v = fire_load_elem(x, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        dot_dy_x += (go * w) * v;
        if (grad_weight != 0) atomicAdd(&grad_weight[d], go * v * inv_rms);
    }

    float coeff = dot_dy_x * inv_rms_3 / (float)dim;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float go = fire_load_elem(grad_out, base + d, dtype_code);
        float v = fire_load_elem(x, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        float dx = (go * w) * inv_rms - v * coeff;
        fire_store_elem(grad_x, base + d, dtype_code, dx);
    }
}
"#
);

/// HIP C++ cross-entropy loss forward & backward kernels
/// (`fire_hip_cross_entropy_fwd`, `fire_hip_cross_entropy_bwd`).
pub const HIP_CROSS_ENTROPY_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_cross_entropy_fwd(
    const unsigned char* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ losses,
    unsigned long long n_rows,
    unsigned long long vocab,
    int ignore_index,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || vocab == 0ULL) return;
    int tgt = targets[row];
    if (tgt == ignore_index || tgt < 0 || (unsigned long long)tgt >= vocab) {
        losses[row] = 0.0f;
        return;
    }
    unsigned long long base = row * vocab;
    float max_val = fire_load_elem(logits, base, dtype_code);
    for (unsigned long long v = 1ULL; v < vocab; ++v) {
        float x = fire_load_elem(logits, base + v, dtype_code);
        if (x > max_val || fire_isnan_f32(x)) max_val = x;
    }
    float sum_exp = 0.0f;
    for (unsigned long long v = 0ULL; v < vocab; ++v) {
        sum_exp += expf(fire_load_elem(logits, base + v, dtype_code) - max_val);
    }
    float tgt_logit = fire_load_elem(logits, base + (unsigned long long)tgt, dtype_code);
    losses[row] = (max_val - tgt_logit) + logf(sum_exp);
}

extern "C" __global__ void fire_hip_cross_entropy_bwd(
    const unsigned char* __restrict__ logits,
    const int* __restrict__ targets,
    unsigned char* __restrict__ grad_logits,
    unsigned long long n_rows,
    unsigned long long vocab,
    int ignore_index,
    float grad_scale,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || vocab == 0ULL) return;
    unsigned long long base = row * vocab;
    int tgt = targets[row];
    if (tgt == ignore_index || tgt < 0 || (unsigned long long)tgt >= vocab) {
        for (unsigned long long v = 0ULL; v < vocab; ++v) {
            fire_store_elem(grad_logits, base + v, dtype_code, 0.0f);
        }
        return;
    }
    float max_val = fire_load_elem(logits, base, dtype_code);
    for (unsigned long long v = 1ULL; v < vocab; ++v) {
        float x = fire_load_elem(logits, base + v, dtype_code);
        if (x > max_val || fire_isnan_f32(x)) max_val = x;
    }
    float sum_exp = 0.0f;
    for (unsigned long long v = 0ULL; v < vocab; ++v) {
        sum_exp += expf(fire_load_elem(logits, base + v, dtype_code) - max_val);
    }
    float inv_sum = 1.0f / sum_exp;
    for (unsigned long long v = 0ULL; v < vocab; ++v) {
        float p = expf(fire_load_elem(logits, base + v, dtype_code) - max_val) * inv_sum;
        float g = (p - (((int)v == tgt) ? 1.0f : 0.0f)) * grad_scale;
        fire_store_elem(grad_logits, base + v, dtype_code, g);
    }
}
"#
);

/// HIP C++ embedding gather forward & atomic scatter-add backward kernels
/// (`fire_hip_embedding_fwd`, `fire_hip_embedding_bwd_atomic`).
pub const HIP_EMBEDDING_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_embedding_fwd(
    const unsigned char* __restrict__ weight,
    const int* __restrict__ indices,
    unsigned char* __restrict__ out,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_indices * embed_dim;
    if (flat >= total || embed_dim == 0ULL) return;
    unsigned long long row = flat / embed_dim;
    unsigned long long col = flat % embed_dim;
    int idx = indices[row];
    float val = 0.0f;
    if (idx >= 0 && (unsigned long long)idx < vocab_size) {
        val = fire_load_elem(weight, (unsigned long long)idx * embed_dim + col, dtype_code);
    }
    fire_store_elem(out, flat, dtype_code, val);
}

extern "C" __global__ void fire_hip_embedding_bwd_atomic(
    const unsigned char* __restrict__ grad_out,
    const int* __restrict__ indices,
    float* __restrict__ grad_weight,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int padding_idx,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_indices * embed_dim;
    if (flat >= total || embed_dim == 0ULL) return;
    unsigned long long row = flat / embed_dim;
    unsigned long long col = flat % embed_dim;
    int idx = indices[row];
    if (idx == padding_idx || idx < 0 || (unsigned long long)idx >= vocab_size) return;
    float g = fire_load_elem(grad_out, flat, dtype_code);
    atomicAdd(&grad_weight[(unsigned long long)idx * embed_dim + col], g);
}
"#
);

/// HIP C++ Flash-style online-softmax tiled SDPA & Rotary Position Embedding (RoPE) kernels
/// (`fire_hip_sdpa_tiled_fwd`, `fire_hip_rope_fwd`).
pub const HIP_ATTENTION_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_sdpa_tiled_fwd(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    unsigned char* __restrict__ out,
    unsigned int batch_heads,
    unsigned int t_q,
    unsigned int t_k,
    unsigned int head_dim,
    float scale,
    int is_causal,
    int dtype_code
) {
    const unsigned int TILE_K = 32u;
    __shared__ float s_red[256];
    __shared__ float s_scores[32];
    __shared__ float s_probs[32];
    __shared__ float s_alpha;
    __shared__ float s_m_shared;
    __shared__ float s_l_shared;

    unsigned int qi = blockIdx.x;
    unsigned int bh = blockIdx.y;
    if (bh >= batch_heads || qi >= t_q || head_dim == 0u) return;

    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;
    if (bdim == 0u || bdim > 256u) return;

    unsigned long long q_base = ((unsigned long long)bh * t_q + qi) * head_dim;
    unsigned long long kv_head_base = (unsigned long long)bh * t_k * head_dim;
    unsigned int k_limit = (is_causal != 0 && (qi + 1u) < t_k) ? (qi + 1u) : t_k;
    float neg_inf = fire_u32_to_f32(0xFF800000u);

    for (unsigned int d_base = 0u; d_base < head_dim; d_base += bdim) {
        unsigned int d = d_base + tid;
        float acc = 0.0f;
        if (tid == 0u) {
            s_m_shared = neg_inf;
            s_l_shared = 0.0f;
        }
        __syncthreads();

        for (unsigned int k_start = 0u; k_start < k_limit; k_start += TILE_K) {
            unsigned int tile_len = k_limit - k_start;
            if (tile_len > TILE_K) tile_len = TILE_K;

            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                unsigned int kj = k_start + tk;
                unsigned long long k_base = kv_head_base + (unsigned long long)kj * head_dim;
                float partial = 0.0f;
                for (unsigned int kd = tid; kd < head_dim; kd += bdim) {
                    partial += fire_load_elem(q, q_base + kd, dtype_code) * fire_load_elem(k, k_base + kd, dtype_code);
                }
                s_red[tid] = partial;
                __syncthreads();
                for (unsigned int stride = 128u; stride > 0u; stride >>= 1u) {
                    if (tid < stride && (tid + stride) < bdim) {
                        s_red[tid] += s_red[tid + stride];
                    }
                    __syncthreads();
                }
                if (tid == 0u) {
                    s_scores[tk] = s_red[0] * scale;
                }
                __syncthreads();
            }

            if (tid == 0u) {
                float m_old = s_m_shared;
                float m_new = m_old;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    if (fire_isnan_f32(s_scores[tk]) || (!fire_isnan_f32(m_new) && s_scores[tk] > m_new)) {
                        m_new = s_scores[tk];
                    }
                }
                float alpha = (m_old == neg_inf || m_new == neg_inf) ? 0.0f : expf(m_old - m_new);
                float l_new = s_l_shared * alpha;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    float p = (s_scores[tk] == neg_inf && m_new == neg_inf) ? 0.0f : expf(s_scores[tk] - m_new);
                    s_probs[tk] = p;
                    l_new += p;
                }
                s_alpha = alpha;
                s_m_shared = m_new;
                s_l_shared = l_new;
            }
            __syncthreads();

            if (d < head_dim) {
                float pv = 0.0f;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    unsigned long long v_base = kv_head_base + (unsigned long long)(k_start + tk) * head_dim;
                    pv += s_probs[tk] * fire_load_elem(v, v_base + d, dtype_code);
                }
                acc = acc * s_alpha + pv;
            }
            __syncthreads();
        }

        if (d < head_dim) {
            float inv_l = (s_l_shared > 0.0f) ? (1.0f / s_l_shared) : 0.0f;
            fire_store_elem(out, q_base + d, dtype_code, acc * inv_l);
        }
        __syncthreads();
    }
}

extern "C" __global__ void fire_hip_rope_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ cos_tab,
    const unsigned char* __restrict__ sin_tab,
    unsigned char* __restrict__ out,
    unsigned long long batch_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    int interleaved,
    int dtype_code
) {
    unsigned long long half_dim = head_dim / 2ULL;
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batch_heads * seq_len * half_dim;
    if (flat >= total || half_dim == 0ULL) return;

    unsigned long long pair_idx = flat % half_dim;
    unsigned long long tmp = flat / half_dim;
    unsigned long long pos = tmp % seq_len;
    unsigned long long bh = tmp / seq_len;

    unsigned long long base = (bh * seq_len + pos) * head_dim;
    unsigned long long idx0 = (interleaved != 0) ? (base + 2ULL * pair_idx) : (base + pair_idx);
    unsigned long long idx1 = (interleaved != 0) ? (base + 2ULL * pair_idx + 1ULL) : (base + pair_idx + half_dim);
    unsigned long long trig_idx = pos * half_dim + pair_idx;

    float x0 = fire_load_elem(x, idx0, dtype_code);
    float x1 = fire_load_elem(x, idx1, dtype_code);
    float c = fire_load_elem(cos_tab, trig_idx, dtype_code);
    float s = fire_load_elem(sin_tab, trig_idx, dtype_code);

    fire_store_elem(out, idx0, dtype_code, x0 * c - x1 * s);
    fire_store_elem(out, idx1, dtype_code, x0 * s + x1 * c);
}
"#
);

/// HIP C++ Vision & Spatial kernels (`fire_hip_conv2d_fwd`, `fire_hip_pool2d_fwd`,
/// `fire_hip_affine_grid_2d`, `fire_hip_grid_sample_2d_fwd`).
pub const HIP_VISION_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_conv2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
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
    int has_bias,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * c_out * h_out * w_out;
    if (idx >= total || groups == 0u || c_in < groups || c_out < groups) return;

    unsigned int ow = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oh = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int oc = (unsigned int)(t % c_out);
    unsigned int n = (unsigned int)(t / c_out);

    unsigned int c_in_per_g = c_in / groups;
    unsigned int c_out_per_g = c_out / groups;
    unsigned int g = oc / c_out_per_g;

    float acc = (has_bias != 0) ? fire_load_elem(bias, oc, dtype_code) : 0.0f;
    for (unsigned int ic = 0u; ic < c_in_per_g; ++ic) {
        unsigned int in_c = g * c_in_per_g + ic;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            int ih = (int)(oh * stride_h + kh * dil_h) - (int)pad_h;
            if (ih < 0 || ih >= (int)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                int iw = (int)(ow * stride_w + kw * dil_w) - (int)pad_w;
                if (iw < 0 || iw >= (int)w_in) continue;
                unsigned long long in_idx = (((unsigned long long)n * c_in + in_c) * h_in + (unsigned int)ih) * w_in + (unsigned int)iw;
                unsigned long long w_idx = (((unsigned long long)oc * c_in_per_g + ic) * k_h + kh) * k_w + kw;
                acc += fire_load_elem(input, in_idx, dtype_code) * fire_load_elem(weight, w_idx, dtype_code);
            }
        }
    }
    fire_store_elem(out, idx, dtype_code, acc);
}

extern "C" __global__ void fire_hip_pool2d_fwd(
    const unsigned char* __restrict__ input,
    unsigned char* __restrict__ out,
    int* __restrict__ indices,
    unsigned int batch,
    unsigned int channels,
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
    int mode,
    int count_include_pad,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * channels * h_out * w_out;
    if (idx >= total) return;

    unsigned int ow = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oh = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int c = (unsigned int)(t % channels);
    unsigned int n = (unsigned int)(t / channels);

    unsigned long long plane = ((unsigned long long)n * channels + c) * h_in * w_in;
    if (mode == 0) {
        float best = -3.402823466e38f;
        int best_pos = 0;
        int found = 0;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            int ih = (int)(oh * stride_h + kh) - (int)pad_h;
            if (ih < 0 || ih >= (int)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                int iw = (int)(ow * stride_w + kw) - (int)pad_w;
                if (iw < 0 || iw >= (int)w_in) continue;
                int pos = ih * (int)w_in + iw;
                float v = fire_load_elem(input, plane + (unsigned long long)pos, dtype_code);
                if ((!found) || (fire_isnan_f32(v) && !fire_isnan_f32(best)) || (!fire_isnan_f32(best) && v > best)) {
                    best = v;
                    best_pos = pos;
                    found = 1;
                }
            }
        }
        fire_store_elem(out, idx, dtype_code, found ? best : 0.0f);
        if (indices != 0) indices[idx] = best_pos;
    } else {
        float sum = 0.0f;
        unsigned int count = 0u;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            int ih = (int)(oh * stride_h + kh) - (int)pad_h;
            if (ih < 0 || ih >= (int)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                int iw = (int)(ow * stride_w + kw) - (int)pad_w;
                if (iw < 0 || iw >= (int)w_in) continue;
                sum += fire_load_elem(input, plane + (unsigned long long)ih * w_in + (unsigned int)iw, dtype_code);
                count += 1u;
            }
        }
        float denom = (count_include_pad != 0) ? (float)(k_h * k_w) : (float)(count > 0u ? count : 1u);
        fire_store_elem(out, idx, dtype_code, sum / denom);
    }
}

extern "C" __global__ void fire_hip_affine_grid_2d(
    const unsigned char* __restrict__ theta,
    unsigned char* __restrict__ grid,
    unsigned int batch,
    unsigned int height,
    unsigned int width,
    int align_corners,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * height * width;
    if (idx >= total) return;

    unsigned int x = (unsigned int)(idx % width);
    unsigned long long t = idx / width;
    unsigned int y = (unsigned int)(t % height);
    unsigned int n = (unsigned int)(t / height);

    float nx = (align_corners != 0)
        ? ((width > 1u) ? (-1.0f + 2.0f * (float)x / (float)(width - 1u)) : 0.0f)
        : (-1.0f + (2.0f * (float)x + 1.0f) / (float)width);
    float ny = (align_corners != 0)
        ? ((height > 1u) ? (-1.0f + 2.0f * (float)y / (float)(height - 1u)) : 0.0f)
        : (-1.0f + (2.0f * (float)y + 1.0f) / (float)height);

    unsigned long long tb = (unsigned long long)n * 6ULL;
    float t00 = fire_load_elem(theta, tb + 0ULL, dtype_code);
    float t01 = fire_load_elem(theta, tb + 1ULL, dtype_code);
    float t02 = fire_load_elem(theta, tb + 2ULL, dtype_code);
    float t10 = fire_load_elem(theta, tb + 3ULL, dtype_code);
    float t11 = fire_load_elem(theta, tb + 4ULL, dtype_code);
    float t12 = fire_load_elem(theta, tb + 5ULL, dtype_code);

    fire_store_elem(grid, idx * 2ULL + 0ULL, dtype_code, t00 * nx + t01 * ny + t02);
    fire_store_elem(grid, idx * 2ULL + 1ULL, dtype_code, t10 * nx + t11 * ny + t12);
}

__device__ __forceinline__ float fire_grid_reflect(float coord, float low, float high) {
    float span = high - low;
    if (span <= 0.0f) return low;
    float rel = fabsf(coord - low);
    float period = 2.0f * span;
    float rem = rel - floorf(rel / period) * period;
    return (rem <= span) ? (low + rem) : (high - (rem - span));
}

__device__ __forceinline__ float fire_sample_pixel(
    const unsigned char* input,
    unsigned long long plane,
    int y,
    int x,
    int h_in,
    int w_in,
    int padding_mode,
    int dtype_code
) {
    if (padding_mode == 1) {
        if (y < 0) y = 0; else if (y >= h_in) y = h_in - 1;
        if (x < 0) x = 0; else if (x >= w_in) x = w_in - 1;
    }
    if (y < 0 || y >= h_in || x < 0 || x >= w_in) return 0.0f;
    return fire_load_elem(input, plane + (unsigned long long)y * (unsigned int)w_in + (unsigned int)x, dtype_code);
}

extern "C" __global__ void fire_hip_grid_sample_2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ grid,
    unsigned char* __restrict__ out,
    unsigned int batch,
    unsigned int channels,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    int interp_mode,
    int padding_mode,
    int align_corners,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * channels * h_out * w_out;
    if (idx >= total) return;

    unsigned int ox = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oy = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int c = (unsigned int)(t % channels);
    unsigned int n = (unsigned int)(t / channels);

    unsigned long long g_idx = (((unsigned long long)n * h_out + oy) * w_out + ox) * 2ULL;
    float gx = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
    float gy = fire_load_elem(grid, g_idx + 1ULL, dtype_code);

    float ix = (align_corners != 0)
        ? ((gx + 1.0f) * 0.5f * (float)(w_in > 0u ? w_in - 1u : 0u))
        : (((gx + 1.0f) * (float)w_in - 1.0f) * 0.5f);
    float iy = (align_corners != 0)
        ? ((gy + 1.0f) * 0.5f * (float)(h_in > 0u ? h_in - 1u : 0u))
        : (((gy + 1.0f) * (float)h_in - 1.0f) * 0.5f);

    if (padding_mode == 2) {
        float x_low = (align_corners != 0) ? 0.0f : -0.5f;
        float x_high = (align_corners != 0) ? (float)(w_in > 0u ? w_in - 1u : 0u) : ((float)w_in - 0.5f);
        float y_low = (align_corners != 0) ? 0.0f : -0.5f;
        float y_high = (align_corners != 0) ? (float)(h_in > 0u ? h_in - 1u : 0u) : ((float)h_in - 0.5f);
        ix = fire_grid_reflect(ix, x_low, x_high);
        iy = fire_grid_reflect(iy, y_low, y_high);
    }

    unsigned long long plane = ((unsigned long long)n * channels + c) * h_in * w_in;
    float val = 0.0f;
    if (interp_mode == 1) {
        int rx = (int)rintf(ix);
        int ry = (int)rintf(iy);
        val = fire_sample_pixel(input, plane, ry, rx, (int)h_in, (int)w_in, padding_mode, dtype_code);
    } else {
        int x0 = (int)floorf(ix);
        int y0 = (int)floorf(iy);
        int x1 = x0 + 1;
        int y1 = y0 + 1;
        float wx1 = ix - (float)x0;
        float wy1 = iy - (float)y0;
        float wx0 = 1.0f - wx1;
        float wy0 = 1.0f - wy1;
        float v00 = fire_sample_pixel(input, plane, y0, x0, (int)h_in, (int)w_in, padding_mode, dtype_code);
        float v01 = fire_sample_pixel(input, plane, y0, x1, (int)h_in, (int)w_in, padding_mode, dtype_code);
        float v10 = fire_sample_pixel(input, plane, y1, x0, (int)h_in, (int)w_in, padding_mode, dtype_code);
        float v11 = fire_sample_pixel(input, plane, y1, x1, (int)h_in, (int)w_in, padding_mode, dtype_code);
        val = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
    }
    fire_store_elem(out, idx, dtype_code, val);
}
"#
);
