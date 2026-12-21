//! Standalone NVRTC CUDA C++ kernels for `conv_tbc`, fractional max pooling (2D/3D),
//! BSR SpMM, CSR sampled addmm, threshold, and RReLU.

// 6. Temporal-Batch-Channel Convolution Forward (`fire_cuda_conv_tbc_fwd_f32`)

/// Standalone NVRTC CUDA kernel for `conv_tbc` forward (`[T_in, B, C_in] * [K, C_in, C_out] + [C_out]`).
pub const CUDA_WAVE14_CONV_TBC_FWD_F32_SRC: &str = r#"
extern "C" __global__ void fire_cuda_conv_tbc_fwd_f32(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long in_off,
    unsigned long long w_off,
    unsigned long long b_off,
    unsigned int t_in,
    unsigned int batch,
    unsigned int c_in,
    unsigned int k_size,
    unsigned int c_out,
    unsigned int t_out,
    unsigned int pad
) {
    if (t_out == 0u || batch == 0u || c_out == 0u) return;
    unsigned long long total = (unsigned long long)t_out * (unsigned long long)batch * (unsigned long long)c_out;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long bc_in = (unsigned long long)batch * (unsigned long long)c_in;
    unsigned long long ci_co = (unsigned long long)c_in * (unsigned long long)c_out;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int oc = (unsigned int)(tmp % (unsigned long long)c_out);
        tmp /= (unsigned long long)c_out;
        unsigned int b = (unsigned int)(tmp % (unsigned long long)batch);
        tmp /= (unsigned long long)batch;
        unsigned int to = (unsigned int)tmp;

        float acc = (bias != 0) ? bias[b_off + (unsigned long long)oc] : 0.0f;
        for (unsigned int k = 0u; k < k_size; ++k) {
            long long ti = (long long)to + (long long)k - (long long)pad;
            if (ti < 0LL || ti >= (long long)t_in) continue;
            unsigned long long x_base = in_off + (unsigned long long)ti * bc_in
                + (unsigned long long)b * (unsigned long long)c_in;
            unsigned long long w_base = w_off + (unsigned long long)k * ci_co + (unsigned long long)oc;
            for (unsigned int ic = 0u; ic < c_in; ++ic) {
                acc += input[x_base + (unsigned long long)ic]
                    * weight[w_base + (unsigned long long)ic * (unsigned long long)c_out];
            }
        }
        out[gid] = acc;
    }
}
"#;

// 7. Temporal-Batch-Channel Convolution Backward (`fire_cuda_conv_tbc_bwd_f32`)

/// Standalone NVRTC CUDA kernel for atomic-free `conv_tbc` backward:
/// `mode == 0` -> `grad_input [T_in, B, C_in]`,
/// `mode == 1` -> `grad_weight [K, C_in, C_out]`,
/// `mode == 2` -> `grad_bias [C_out]`.
pub const CUDA_WAVE14_CONV_TBC_BWD_F32_SRC: &str = r#"
extern "C" __global__ void fire_cuda_conv_tbc_bwd_f32(
    const float* __restrict__ grad_out,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ grad_dst,
    unsigned long long go_off,
    unsigned long long in_off,
    unsigned long long w_off,
    unsigned int t_in,
    unsigned int batch,
    unsigned int c_in,
    unsigned int k_size,
    unsigned int c_out,
    unsigned int t_out,
    unsigned int pad,
    unsigned int mode
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long bc_in = (unsigned long long)batch * (unsigned long long)c_in;
    unsigned long long bc_out = (unsigned long long)batch * (unsigned long long)c_out;
    unsigned long long ci_co = (unsigned long long)c_in * (unsigned long long)c_out;

    if (mode == 0u) {
        if (t_in == 0u || batch == 0u || c_in == 0u) return;
        unsigned long long total = (unsigned long long)t_in * bc_in;
        for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
             gid < total;
             gid += step) {
            unsigned long long tmp = gid;
            unsigned int ic = (unsigned int)(tmp % (unsigned long long)c_in);
            tmp /= (unsigned long long)c_in;
            unsigned int b = (unsigned int)(tmp % (unsigned long long)batch);
            tmp /= (unsigned long long)batch;
            unsigned int ti = (unsigned int)tmp;

            float acc = 0.0f;
            for (unsigned int k = 0u; k < k_size; ++k) {
                long long to = (long long)ti + (long long)pad - (long long)k;
                if (to < 0LL || to >= (long long)t_out) continue;
                unsigned long long go_base = go_off + (unsigned long long)to * bc_out
                    + (unsigned long long)b * (unsigned long long)c_out;
                unsigned long long w_base = w_off + (unsigned long long)k * ci_co
                    + (unsigned long long)ic * (unsigned long long)c_out;
                for (unsigned int oc = 0u; oc < c_out; ++oc) {
                    acc += grad_out[go_base + (unsigned long long)oc]
                        * weight[w_base + (unsigned long long)oc];
                }
            }
            grad_dst[gid] = acc;
        }
    } else if (mode == 1u) {
        if (k_size == 0u || c_in == 0u || c_out == 0u) return;
        unsigned long long total = (unsigned long long)k_size * ci_co;
        for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
             gid < total;
             gid += step) {
            unsigned long long tmp = gid;
            unsigned int oc = (unsigned int)(tmp % (unsigned long long)c_out);
            tmp /= (unsigned long long)c_out;
            unsigned int ic = (unsigned int)(tmp % (unsigned long long)c_in);
            tmp /= (unsigned long long)c_in;
            unsigned int k = (unsigned int)tmp;

            float acc = 0.0f;
            for (unsigned int to = 0u; to < t_out; ++to) {
                long long ti = (long long)to + (long long)k - (long long)pad;
                if (ti < 0LL || ti >= (long long)t_in) continue;
                unsigned long long x_t = in_off + (unsigned long long)ti * bc_in + (unsigned long long)ic;
                unsigned long long go_t = go_off + (unsigned long long)to * bc_out + (unsigned long long)oc;
                for (unsigned int b = 0u; b < batch; ++b) {
                    acc += input[x_t + (unsigned long long)b * (unsigned long long)c_in]
                        * grad_out[go_t + (unsigned long long)b * (unsigned long long)c_out];
                }
            }
            grad_dst[gid] = acc;
        }
    } else if (mode == 2u) {
        if (c_out == 0u) return;
        for (unsigned long long oc = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
             oc < (unsigned long long)c_out;
             oc += step) {
            float acc = 0.0f;
            for (unsigned int to = 0u; to < t_out; ++to) {
                unsigned long long go_t = go_off + (unsigned long long)to * bc_out + oc;
                for (unsigned int b = 0u; b < batch; ++b) {
                    acc += grad_out[go_t + (unsigned long long)b * (unsigned long long)c_out];
                }
            }
            grad_dst[oc] = acc;
        }
    }
}
"#;

// 8. Fractional Max Pool 2D (& Companion 3D) Forward (`fire_cuda_fractional_max_pool2d_fwd_f32`)

/// Standalone NVRTC CUDA kernel for 2D (and companion 3D) fractional max pooling forward using
/// the exact PyTorch `generate_intervals` formula and 64-bit signed (`long long` / `i64`) indices.
pub const CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC: &str = r#"
__device__ __forceinline__ unsigned int fire_w14_frac_pool_start(
    float sample,
    unsigned int out_idx,
    unsigned int input_size,
    unsigned int output_size,
    unsigned int pool_size
) {
    if (input_size < pool_size) return 0u;
    unsigned int max_start = input_size - pool_size;
    if (output_size <= 1u || (out_idx + 1u) >= output_size) {
        return max_start;
    }
    float alpha = (float)max_start / (float)(output_size - 1u);
    long long offset = (long long)(sample * alpha);
    long long v = (long long)(((float)out_idx + sample) * alpha) - offset;
    if (v < 0LL) v = 0LL;
    if (v > (long long)max_start) v = (long long)max_start;
    return (unsigned int)v;
}

extern "C" __global__ void fire_cuda_fractional_max_pool2d_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ random_samples,
    float* __restrict__ out,
    long long* __restrict__ indices,
    unsigned long long x_off,
    unsigned long long rs_off,
    unsigned int planes,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int kh,
    unsigned int kw
) {
    if (planes == 0u || h_out == 0u || w_out == 0u || kh == 0u || kw == 0u) return;
    if (h_in < kh || w_in < kw) return;

    unsigned long long out_hw = (unsigned long long)h_out * (unsigned long long)w_out;
    unsigned long long in_hw = (unsigned long long)h_in * (unsigned long long)w_in;
    unsigned long long total = (unsigned long long)planes * out_hw;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int ow = (unsigned int)(tmp % (unsigned long long)w_out);
        tmp /= (unsigned long long)w_out;
        unsigned int oh = (unsigned int)(tmp % (unsigned long long)h_out);
        unsigned long long p = tmp / (unsigned long long)h_out;

        // PyTorch FractionalMaxPool2d sample ordering: [..., 0] = width, [..., 1] = height.
        float u_w = random_samples[rs_off + p * 2ULL];
        float u_h = random_samples[rs_off + p * 2ULL + 1ULL];
        unsigned int h0 = fire_w14_frac_pool_start(u_h, oh, h_in, h_out, kh);
        unsigned int w0 = fire_w14_frac_pool_start(u_w, ow, w_in, w_out, kw);

        unsigned long long in_base = x_off + p * in_hw;
        float best_val = __uint_as_float(0xFF800000u);
        long long best_idx = (long long)((unsigned long long)h0 * (unsigned long long)w_in + (unsigned long long)w0);
        int first = 1;

        for (unsigned int ih = h0; ih < h0 + kh; ++ih) {
            unsigned long long row_off = (unsigned long long)ih * (unsigned long long)w_in;
            for (unsigned int iw = w0; iw < w0 + kw; ++iw) {
                unsigned long long flat = row_off + (unsigned long long)iw;
                float v = x[in_base + flat];
                if (first != 0 || v > best_val || isnan(v)) {
                    best_val = v;
                    best_idx = (long long)flat;
                    first = 0;
                }
            }
        }
        out[gid] = best_val;
        indices[gid] = best_idx;
    }
}

extern "C" __global__ void fire_cuda_fractional_max_pool3d_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ random_samples,
    float* __restrict__ out,
    long long* __restrict__ indices,
    unsigned long long x_off,
    unsigned long long rs_off,
    unsigned int planes,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int kd,
    unsigned int kh,
    unsigned int kw
) {
    if (planes == 0u || d_out == 0u || h_out == 0u || w_out == 0u || kd == 0u || kh == 0u || kw == 0u) return;
    if (d_in < kd || h_in < kh || w_in < kw) return;

    unsigned long long in_hw = (unsigned long long)h_in * (unsigned long long)w_in;
    unsigned long long in_dhw = (unsigned long long)d_in * in_hw;
    unsigned long long out_dhw = (unsigned long long)d_out * (unsigned long long)h_out * (unsigned long long)w_out;
    unsigned long long total = (unsigned long long)planes * out_dhw;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int ow = (unsigned int)(tmp % (unsigned long long)w_out);
        tmp /= (unsigned long long)w_out;
        unsigned int oh = (unsigned int)(tmp % (unsigned long long)h_out);
        tmp /= (unsigned long long)h_out;
        unsigned int od = (unsigned int)(tmp % (unsigned long long)d_out);
        unsigned long long p = tmp / (unsigned long long)d_out;

        // PyTorch FractionalMaxPool3d sample ordering: [..., 0] = depth, [..., 1] = height, [..., 2] = width.
        float u_d = random_samples[rs_off + p * 3ULL];
        float u_h = random_samples[rs_off + p * 3ULL + 1ULL];
        float u_w = random_samples[rs_off + p * 3ULL + 2ULL];
        unsigned int d0 = fire_w14_frac_pool_start(u_d, od, d_in, d_out, kd);
        unsigned int h0 = fire_w14_frac_pool_start(u_h, oh, h_in, h_out, kh);
        unsigned int w0 = fire_w14_frac_pool_start(u_w, ow, w_in, w_out, kw);

        unsigned long long in_base = x_off + p * in_dhw;
        float best_val = __uint_as_float(0xFF800000u);
        long long best_idx = (long long)((unsigned long long)d0 * in_hw
            + (unsigned long long)h0 * (unsigned long long)w_in
            + (unsigned long long)w0);
        int first = 1;

        for (unsigned int id = d0; id < d0 + kd; ++id) {
            unsigned long long d_off = (unsigned long long)id * in_hw;
            for (unsigned int ih = h0; ih < h0 + kh; ++ih) {
                unsigned long long h_off = d_off + (unsigned long long)ih * (unsigned long long)w_in;
                for (unsigned int iw = w0; iw < w0 + kw; ++iw) {
                    unsigned long long flat = h_off + (unsigned long long)iw;
                    float v = x[in_base + flat];
                    if (first != 0 || v > best_val || isnan(v)) {
                        best_val = v;
                        best_idx = (long long)flat;
                        first = 0;
                    }
                }
            }
        }
        out[gid] = best_val;
        indices[gid] = best_idx;
    }
}
"#;

// 9. Fractional Max Pool 2D/3D Backward (`fire_cuda_fractional_max_pool2d_bwd_f32`)

/// Standalone NVRTC CUDA kernel for fractional max pool scatter-add backward via `atomicAdd`
/// (operates on flattened `(planes, in_spatial)` and `(planes, out_spatial)` planes for 2D & 3D).
pub const CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC: &str = r#"
extern "C" __global__ void fire_cuda_fractional_max_pool2d_bwd_f32(
    const float* __restrict__ grad_out,
    const long long* __restrict__ indices,
    float* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long idx_off,
    unsigned int planes,
    unsigned long long in_spatial,
    unsigned long long out_spatial
) {
    if (planes == 0u || in_spatial == 0ULL || out_spatial == 0ULL) return;
    unsigned long long total = (unsigned long long)planes * out_spatial;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long p = gid / out_spatial;
        long long idx = indices[idx_off + gid];
        if (idx >= 0LL && (unsigned long long)idx < in_spatial) {
            unsigned long long dst_pos = p * in_spatial + (unsigned long long)idx;
            atomicAdd(&grad_in[dst_pos], grad_out[go_off + gid]);
        }
    }
}
"#;

// 10. Block Sparse Row (BSR) SpMM (`fire_cuda_bsr_spmm_f32`)

/// Standalone NVRTC CUDA kernel for Block CSR SpMM `C [M, N] = A_bsr [M, K] @ B [K, N]`
/// supporting both `I32` and `I64` compressed row/column index arrays.
pub const CUDA_WAVE14_BSR_SPMM_F32_SRC: &str = r#"
__device__ __forceinline__ long long fire_w14_bsr_load_idx(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) return ((const long long*)buf)[idx];
    return (long long)(((const int*)buf)[idx]);
}

extern "C" __global__ void fire_cuda_bsr_spmm_f32(
    const unsigned char* __restrict__ crow_indices,
    const unsigned char* __restrict__ col_indices,
    const float* __restrict__ values,
    const float* __restrict__ dense_b,
    float* __restrict__ out,
    unsigned long long crow_off,
    unsigned long long col_off,
    unsigned long long val_off,
    unsigned long long b_off,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned int br,
    unsigned int bc,
    unsigned long long nnzb,
    int idx_is_i64
) {
    if (m == 0u || n == 0u || br == 0u || bc == 0u) return;
    unsigned int kb = (bc > 0u) ? (k / bc) : 0u;
    unsigned long long total = (unsigned long long)m * (unsigned long long)n;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long blk_elems = (unsigned long long)br * (unsigned long long)bc;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned int row = (unsigned int)(gid / (unsigned long long)n);
        unsigned int col = (unsigned int)(gid % (unsigned long long)n);
        unsigned int br_idx = row / br;
        unsigned int r_in_blk = row % br;

        long long row_start = fire_w14_bsr_load_idx(crow_indices, crow_off + (unsigned long long)br_idx, idx_is_i64);
        long long row_end = fire_w14_bsr_load_idx(crow_indices, crow_off + (unsigned long long)br_idx + 1ULL, idx_is_i64);
        if (row_start < 0LL) row_start = 0LL;
        if (row_end < row_start) row_end = row_start;
        if ((unsigned long long)row_end > nnzb) row_end = (long long)nnzb;

        float acc = 0.0f;
        for (long long b_idx = row_start; b_idx < row_end; ++b_idx) {
            long long cb_idx = fire_w14_bsr_load_idx(col_indices, col_off + (unsigned long long)b_idx, idx_is_i64);
            if (cb_idx < 0LL || (unsigned long long)cb_idx >= (unsigned long long)kb) continue;
            unsigned long long k_base = (unsigned long long)cb_idx * (unsigned long long)bc;
            unsigned long long v_base = val_off
                + (unsigned long long)b_idx * blk_elems
                + (unsigned long long)r_in_blk * (unsigned long long)bc;
            for (unsigned int c_in_blk = 0u; c_in_blk < bc; ++c_in_blk) {
                unsigned long long k_pos = k_base + (unsigned long long)c_in_blk;
                if (k_pos < (unsigned long long)k) {
                    acc += values[v_base + (unsigned long long)c_in_blk]
                        * dense_b[b_off + k_pos * (unsigned long long)n + (unsigned long long)col];
                }
            }
        }
        out[gid] = acc;
    }
}
"#;

// 11. Sampled AddMM CSR / SDDMM (`fire_cuda_sampled_addmm_csr_f32`)

/// Standalone NVRTC CUDA kernel for CSR Sampled Dense-Dense Matrix Multiplication (`sampled_addmm`):
/// `out_vals[nz] = alpha * dot(mat1[row, :], mat2[:, col]) + beta * input_vals[nz]`
/// at every non-zero CSR coordinate `(row, col)` using O(log M) binary search over `crow_indices`.
pub const CUDA_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC: &str = r#"
__device__ __forceinline__ long long fire_w14_csr_load_idx(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) return ((const long long*)buf)[idx];
    return (long long)(((const int*)buf)[idx]);
}

extern "C" __global__ void fire_cuda_sampled_addmm_csr_f32(
    const unsigned char* __restrict__ crow_indices,
    const unsigned char* __restrict__ col_indices,
    const float* __restrict__ values,
    const float* __restrict__ mat1,
    const float* __restrict__ mat2,
    float* __restrict__ out_values,
    unsigned long long crow_off,
    unsigned long long col_off,
    unsigned long long val_off,
    unsigned long long m1_off,
    unsigned long long m2_off,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned long long nnz,
    float alpha,
    float beta,
    int idx_is_i64
) {
    if (m == 0u || n == 0u || nnz == 0ULL) return;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long nz = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         nz < nnz;
         nz += step) {
        // Binary search largest row in [0, m) with crow_indices[row] <= nz.
        unsigned long long lo = 0ULL;
        unsigned long long hi = (unsigned long long)m;
        while (lo + 1ULL < hi) {
            unsigned long long mid = lo + ((hi - lo) >> 1ULL);
            long long c_mid = fire_w14_csr_load_idx(crow_indices, crow_off + mid, idx_is_i64);
            if (c_mid <= (long long)nz) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        unsigned long long row = lo;
        long long col_raw = fire_w14_csr_load_idx(col_indices, col_off + nz, idx_is_i64);

        float dot = 0.0f;
        if (alpha != 0.0f && col_raw >= 0LL && (unsigned long long)col_raw < (unsigned long long)n) {
            unsigned long long col = (unsigned long long)col_raw;
            unsigned long long m1_row = m1_off + row * (unsigned long long)k;
            for (unsigned int kk = 0u; kk < k; ++kk) {
                dot += mat1[m1_row + (unsigned long long)kk]
                    * mat2[m2_off + (unsigned long long)kk * (unsigned long long)n + col];
            }
        }

        float a_term = (alpha == 0.0f) ? 0.0f : (alpha * dot);
        float b_term = (beta == 0.0f) ? 0.0f : (beta * values[val_off + nz]);
        out_values[nz] = a_term + b_term;
    }
}
"#;

// 12. Unified RReLU & Threshold Fwd/Bwd (`fire_cuda_rrelu_threshold_f32`)

/// Standalone NVRTC CUDA kernel unifying `threshold` forward/backward and `rrelu` forward/backward
/// (plus stream-safe `ZeroF32` mode for graph-capture zeroing without host synchronization).
pub const CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC: &str = r#"
__device__ __forceinline__ float fire_w14_splitmix_uniform(
    unsigned long long seed,
    unsigned long long idx,
    float lower,
    float upper
) {
    unsigned long long z = seed + (idx + 1ULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31u);
    double u = (double)(z >> 11u) * (1.0 / 9007199254740992.0);
    float val = (float)((double)lower + u * ((double)upper - (double)lower));
    if (lower < upper && val >= upper) {
        val = lower + 0.9999999f * (upper - lower);
    }
    return val;
}

extern "C" __global__ void fire_cuda_rrelu_threshold_f32(
    const float* __restrict__ x,
    const float* __restrict__ grad_out,
    float* __restrict__ noise_io,
    float* __restrict__ out,
    unsigned long long x_off,
    unsigned long long go_off,
    unsigned long long noise_off,
    unsigned long long n,
    unsigned int mode,
    float param0,
    float param1,
    int training,
    int use_provided_noise,
    unsigned long long seed
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        if (mode == 0u) {
            // ThresholdFwd: param0 = threshold, param1 = value
            float xv = x[x_off + gid];
            out[gid] = (xv > param0) ? xv : param1;
        } else if (mode == 1u) {
            // ThresholdBwd: param0 = threshold
            float xv = x[x_off + gid];
            out[gid] = (xv > param0) ? grad_out[go_off + gid] : 0.0f;
        } else if (mode == 2u) {
            // RreluFwd: param0 = lower, param1 = upper.
            // When `use_provided_noise != 0 && training != 0 && param0 < param1`,
            // `grad_out` carries the read-only provided noise slice at `go_off` (falling
            // back to `noise_io[noise_off + gid]` if `grad_out == 0`), and `noise_io[gid]`
            // is always populated on-stream so `noise_buf` is never left uninitialized.
            float xv = x[x_off + gid];
            if (training == 0 || param0 == param1) {
                if (xv > 0.0f) {
                    out[gid] = xv;
                    if (noise_io != 0) {
                        noise_io[gid] = 1.0f;
                    }
                } else {
                    float slope = 0.5f * (param0 + param1);
                    out[gid] = xv * slope;
                    if (noise_io != 0) {
                        noise_io[gid] = slope;
                    }
                }
            } else if (use_provided_noise != 0 && (grad_out != 0 || noise_io != 0)) {
                float slope = (grad_out != 0) ? grad_out[go_off + gid] : noise_io[noise_off + gid];
                out[gid] = (xv > 0.0f) ? xv : (xv * slope);
                if (noise_io != 0 && grad_out != 0) {
                    noise_io[gid] = slope;
                }
            } else {
                if (xv > 0.0f) {
                    out[gid] = xv;
                    if (noise_io != 0) {
                        noise_io[gid] = 1.0f;
                    }
                } else {
                    float slope = fire_w14_splitmix_uniform(seed, gid, param0, param1);
                    out[gid] = xv * slope;
                    if (noise_io != 0) {
                        noise_io[gid] = slope;
                    }
                }
            }
        } else if (mode == 3u) {
            // RreluBwd: param0 = midpoint slope fallback when noise_io == NULL
            float xv = x[x_off + gid];
            float go = grad_out[go_off + gid];
            if (xv > 0.0f) {
                out[gid] = go;
            } else {
                float slope = (noise_io != 0) ? noise_io[noise_off + gid] : param0;
                out[gid] = go * slope;
            }
        } else if (mode == 4u) {
            // ZeroF32: stream-safe zero initialization during graph capture
            out[gid] = 0.0f;
        }
    }
}
"#;
