//! Extended Waves 2-6 native OpenCL C 1.2/3.0 kernels and `IgpuContext` methods
//! (`clamp`, multi-axis reductions, `var_ext`, `min_dim`, `argmin`, `lp_norm`, N-D `matmul`,
//! `addmm`, `outer`, `conv1d`/`conv2d` fwd+bwd, `max_pool2d`/`avg_pool2d` fwd+bwd, `pad`,
//! `rms_norm_backward`, `layer_norm` fwd+bwd, `embedding` fwd+bwd, `cross_entropy(_ext)` fwd+bwd,
//! and tiled `O(T)` GQA/window `sdpa(_ext)` fwd+bwd) across `F32`, `F16`, and `BF16`.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::conv_pool::{
    validate_avg_pool2d_backward, validate_conv1d, validate_conv1d_backward, validate_conv2d,
    validate_conv2d_backward, validate_max_pool2d_backward, validate_pad, validate_pool2d,
};
use crate::cpu::elementwise::quantize_bound_f64;
use crate::cpu::fused::{
    validate_cross_entropy, validate_cross_entropy_ext, validate_cross_entropy_ext_backward,
    validate_embedding, validate_embedding_backward, validate_layer_norm_backward,
    validate_rms_norm_backward, validate_sdpa_ext, validate_sdpa_ext_backward,
};
use crate::igpu::kernels::{
    dtype_conv_header_str, int_dtype_code, DTYPE_CONV_HEADER, REDUCE_INT_SRC,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, pack_u32_6, pack_u32_8, reduce_output_shape_local,
    require_igpu_buf, require_raw_mem, to_i32, to_u32, validate_view_bounds, IgpuContext,
};
use crate::{
    Conv1dParams, Conv2dParams, CrossEntropyOpts, Pool2dParams, ReduceOp, ReductionMode, SdpaOpts,
    TensorView, UnaryOp,
};

// ============================================================================
// OpenCL C 1.2 / 3.0 Kernel Sources (portable, no cl_khr_fp16 required)
// ============================================================================

const CLAMP_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void clamp_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint has_min,
    const float min_val,
    const uint has_max,
    const float max_val,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float v = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    if (!isnan(v)) {
        if (has_min != 0u) {
            if (isnan(min_val)) {
                v = NAN;
            } else if (v < min_val) {
                v = min_val;
            }
        }
        if (has_max != 0u && !isnan(v)) {
            if (isnan(max_val)) {
                v = NAN;
            } else if (v > max_val) {
                v = max_val;
            }
        }
    }
    store_elem(out, (ulong)gid, dtype_code, v);
}
"#
);

/// Unified work-group-parallel multi-axis reduction kernel (rank <= 8 inline metadata) supporting:
/// `0=Sum, 1=Mean, 2=Var(correction), 3=Max, 4=L0, 5=L1, 6=L2, 7=L+inf, 8=L-inf, 9=Lp(ord)`.
const REDUCE_EXT_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define REDUCE_EXT_WG 64
__kernel void reduce_ext_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint out_numel,
    const uint red_numel,
    const uint kept_rank,
    const uint red_rank,
    const uint op_mode,
    const uint correction,
    const float ord,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    uint out_idx = get_group_id(0);
    if (out_idx >= out_numel) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint strides[8] = {s0, s1, s2, s3, s4, s5, s6, s7};

    uint rem = out_idx;
    ulong base_pos = (ulong)x_off;
    for (int i = (int)kept_rank - 1; i >= 0; --i) {
        uint dim = dims[i];
        uint coord = rem % dim;
        rem /= dim;
        base_pos += (ulong)coord * (ulong)strides[i];
    }

    __local float l_val[REDUCE_EXT_WG];
    __local float l_cnt[REDUCE_EXT_WG];
    __local float l_m2[REDUCE_EXT_WG];

    float acc = 0.0f;
    float cnt = 0.0f;
    float mean = 0.0f;
    float m2 = 0.0f;

    for (uint k = lid; k < red_numel; k += lsize) {
        uint krem = k;
        ulong pos = base_pos;
        for (int j = (int)red_rank - 1; j >= 0; --j) {
            uint slot = kept_rank + (uint)j;
            uint dim = dims[slot];
            uint coord = krem % dim;
            krem /= dim;
            pos += (ulong)coord * (ulong)strides[slot];
        }
        float v = load_elem(x, pos, dtype_code);
        if (op_mode == 0u || op_mode == 1u) {
            acc += v;
        } else if (op_mode == 2u) {
            cnt += 1.0f;
            float delta = v - mean;
            mean += delta / cnt;
            m2 += delta * (v - mean);
        } else if (op_mode == 3u) {
            if (cnt == 0.0f) {
                acc = v;
                cnt = 1.0f;
            } else if (isnan(v) || (!isnan(acc) && v > acc)) {
                acc = v;
            }
        } else if (op_mode == 4u) {
            acc += (v != 0.0f) ? 1.0f : 0.0f;
        } else if (op_mode == 5u) {
            acc += fabs(v);
        } else if (op_mode == 6u) {
            acc += v * v;
        } else if (op_mode == 7u) {
            float av = fabs(v);
            if (cnt == 0.0f) {
                acc = av;
                cnt = 1.0f;
            } else if (isnan(av) || (!isnan(acc) && av > acc)) {
                acc = av;
            }
        } else if (op_mode == 8u) {
            float av = fabs(v);
            if (cnt == 0.0f) {
                acc = av;
                cnt = 1.0f;
            } else if (isnan(av) || (!isnan(acc) && av < acc)) {
                acc = av;
            }
        } else {
            float av = fabs(v);
            float term = isnan(av)
                ? NAN
                : ((av == 0.0f) ? ((ord < 0.0f) ? INFINITY : 0.0f) : pow(av, ord));
            acc += term;
        }
    }

    l_val[lid] = (op_mode == 2u) ? mean : acc;
    l_cnt[lid] = cnt;
    l_m2[lid] = m2;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            if (op_mode == 2u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    if (ca == 0.0f) {
                        l_cnt[lid] = cb;
                        l_val[lid] = l_val[lid + stride];
                        l_m2[lid] = l_m2[lid + stride];
                    } else {
                        float ma = l_val[lid];
                        float mb = l_val[lid + stride];
                        float m2a = l_m2[lid];
                        float m2b = l_m2[lid + stride];
                        float tot = ca + cb;
                        float delta = mb - ma;
                        l_val[lid] = ma + delta * (cb / tot);
                        l_m2[lid] = m2a + m2b + delta * delta * (ca * cb / tot);
                        l_cnt[lid] = tot;
                    }
                }
            } else if (op_mode == 3u || op_mode == 7u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    float va = l_val[lid];
                    float vb = l_val[lid + stride];
                    if (ca == 0.0f || isnan(vb) || (!isnan(va) && vb > va)) {
                        l_val[lid] = vb;
                        l_cnt[lid] = 1.0f;
                    }
                }
            } else if (op_mode == 8u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    float va = l_val[lid];
                    float vb = l_val[lid + stride];
                    if (ca == 0.0f || isnan(vb) || (!isnan(va) && vb < va)) {
                        l_val[lid] = vb;
                        l_cnt[lid] = 1.0f;
                    }
                }
            } else {
                l_val[lid] += l_val[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        float res = l_val[0];
        if (op_mode == 1u) {
            res = l_val[0] / (float)red_numel;
        } else if (op_mode == 2u) {
            res = (red_numel <= correction) ? NAN : (l_m2[0] / (float)(red_numel - correction));
        } else if (op_mode == 6u) {
            res = sqrt(l_val[0]);
        } else if (op_mode == 9u) {
            float a = l_val[0];
            if (isnan(a)) {
                res = NAN;
            } else if (a == 0.0f) {
                res = (ord < 0.0f) ? INFINITY : 0.0f;
            } else if (isinf(a)) {
                res = (ord < 0.0f) ? 0.0f : INFINITY;
            } else {
                res = pow(a, 1.0f / ord);
            }
        }
        store_elem(out, (ulong)out_idx, dtype_code, res);
    }
}
"#
);

/// Arbitrary-rank (> 8) multi-axis reduction reading packed `[dims[rank], strides[rank]]` from device metadata.
const REDUCE_EXT_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define REDUCE_EXT_WG 64
__kernel void reduce_ext_nd_float(
    const __global uchar* x,
    __global uchar* out,
    const __global uint* meta,
    const uint x_off,
    const uint out_numel,
    const uint red_numel,
    const uint kept_rank,
    const uint red_rank,
    const uint op_mode,
    const uint correction,
    const float ord,
    const int dtype_code
) {
    uint out_idx = get_group_id(0);
    if (out_idx >= out_numel) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    uint total_rank = kept_rank + red_rank;

    uint rem = out_idx;
    ulong base_pos = (ulong)x_off;
    for (int i = (int)kept_rank - 1; i >= 0; --i) {
        uint dim = meta[i];
        uint coord = rem % dim;
        rem /= dim;
        base_pos += (ulong)coord * (ulong)meta[total_rank + (uint)i];
    }

    __local float l_val[REDUCE_EXT_WG];
    __local float l_cnt[REDUCE_EXT_WG];
    __local float l_m2[REDUCE_EXT_WG];

    float acc = 0.0f;
    float cnt = 0.0f;
    float mean = 0.0f;
    float m2 = 0.0f;

    for (uint k = lid; k < red_numel; k += lsize) {
        uint krem = k;
        ulong pos = base_pos;
        for (int j = (int)red_rank - 1; j >= 0; --j) {
            uint slot = kept_rank + (uint)j;
            uint dim = meta[slot];
            uint coord = krem % dim;
            krem /= dim;
            pos += (ulong)coord * (ulong)meta[total_rank + slot];
        }
        float v = load_elem(x, pos, dtype_code);
        if (op_mode == 0u || op_mode == 1u) {
            acc += v;
        } else if (op_mode == 2u) {
            cnt += 1.0f;
            float delta = v - mean;
            mean += delta / cnt;
            m2 += delta * (v - mean);
        } else if (op_mode == 3u) {
            if (cnt == 0.0f) {
                acc = v;
                cnt = 1.0f;
            } else if (isnan(v) || (!isnan(acc) && v > acc)) {
                acc = v;
            }
        } else if (op_mode == 4u) {
            acc += (v != 0.0f) ? 1.0f : 0.0f;
        } else if (op_mode == 5u) {
            acc += fabs(v);
        } else if (op_mode == 6u) {
            acc += v * v;
        } else if (op_mode == 7u) {
            float av = fabs(v);
            if (cnt == 0.0f) {
                acc = av;
                cnt = 1.0f;
            } else if (isnan(av) || (!isnan(acc) && av > acc)) {
                acc = av;
            }
        } else if (op_mode == 8u) {
            float av = fabs(v);
            if (cnt == 0.0f) {
                acc = av;
                cnt = 1.0f;
            } else if (isnan(av) || (!isnan(acc) && av < acc)) {
                acc = av;
            }
        } else {
            float av = fabs(v);
            float term = isnan(av)
                ? NAN
                : ((av == 0.0f) ? ((ord < 0.0f) ? INFINITY : 0.0f) : pow(av, ord));
            acc += term;
        }
    }

    l_val[lid] = (op_mode == 2u) ? mean : acc;
    l_cnt[lid] = cnt;
    l_m2[lid] = m2;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            if (op_mode == 2u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    if (ca == 0.0f) {
                        l_cnt[lid] = cb;
                        l_val[lid] = l_val[lid + stride];
                        l_m2[lid] = l_m2[lid + stride];
                    } else {
                        float ma = l_val[lid];
                        float mb = l_val[lid + stride];
                        float m2a = l_m2[lid];
                        float m2b = l_m2[lid + stride];
                        float tot = ca + cb;
                        float delta = mb - ma;
                        l_val[lid] = ma + delta * (cb / tot);
                        l_m2[lid] = m2a + m2b + delta * delta * (ca * cb / tot);
                        l_cnt[lid] = tot;
                    }
                }
            } else if (op_mode == 3u || op_mode == 7u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    float va = l_val[lid];
                    float vb = l_val[lid + stride];
                    if (ca == 0.0f || isnan(vb) || (!isnan(va) && vb > va)) {
                        l_val[lid] = vb;
                        l_cnt[lid] = 1.0f;
                    }
                }
            } else if (op_mode == 8u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    float va = l_val[lid];
                    float vb = l_val[lid + stride];
                    if (ca == 0.0f || isnan(vb) || (!isnan(va) && vb < va)) {
                        l_val[lid] = vb;
                        l_cnt[lid] = 1.0f;
                    }
                }
            } else {
                l_val[lid] += l_val[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        float res = l_val[0];
        if (op_mode == 1u) {
            res = l_val[0] / (float)red_numel;
        } else if (op_mode == 2u) {
            res = (red_numel <= correction) ? NAN : (l_m2[0] / (float)(red_numel - correction));
        } else if (op_mode == 6u) {
            res = sqrt(l_val[0]);
        } else if (op_mode == 9u) {
            float a = l_val[0];
            if (isnan(a)) {
                res = NAN;
            } else if (a == 0.0f) {
                res = (ord < 0.0f) ? INFINITY : 0.0f;
            } else if (isinf(a)) {
                res = (ord < 0.0f) ? 0.0f : INFINITY;
            } else {
                res = pow(a, 1.0f / ord);
            }
        }
        store_elem(out, (ulong)out_idx, dtype_code, res);
    }
}
"#
);

const MIN_DIM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void min_dim_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint write_vals,
    const int dtype_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    float best = load_elem(x, base, dtype_code);
    int best_idx = 0;
    for (uint k = 1u; k < reduce_len; ++k) {
        float v = load_elem(x, base + (ulong)k * (ulong)inner, dtype_code);
        if ((!isnan(best) && isnan(v)) || (v < best)) {
            best = v;
            best_idx = (int)k;
        }
    }
    if (write_vals != 0u) {
        store_elem(vals_out, idx, dtype_code, best);
    }
    idxs_out[idx] = best_idx;
}
"#
);

const MAX_DIM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_dim_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const int dtype_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    float best = load_elem(x, base, dtype_code);
    int best_idx = 0;
    for (uint k = 1u; k < reduce_len; ++k) {
        float v = load_elem(x, base + (ulong)k * (ulong)inner, dtype_code);
        if ((!isnan(best) && isnan(v)) || (v > best)) {
            best = v;
            best_idx = (int)k;
        }
    }
    store_elem(vals_out, idx, dtype_code, best);
    idxs_out[idx] = best_idx;
}
"#
);

fn matmul_nd_tiled_source(tile: usize) -> String {
    format!(
        r#"{DTYPE_CONV_HEADER}
#define TILE {tile}
__kernel void matmul_nd_tiled_float(
    const __global uchar* A,
    const __global uchar* B,
    __global uchar* C,
    const uint batch,
    const uint batch_rank,
    const uint M,
    const uint N,
    const uint K,
    const uint a_off, const uint sa_r, const uint sa_c,
    const uint b_off, const uint sb_r, const uint sb_c,
    const int dtype_code,
    const uint bd0, const uint bd1, const uint bd2, const uint bd3, const uint bd4, const uint bd5,
    const uint as0, const uint as1, const uint as2, const uint as3, const uint as4, const uint as5,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3, const uint bs4, const uint bs5
) {{
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint col = get_group_id(0) * (uint)TILE + lx;
    uint row = get_group_id(1) * (uint)TILE + ly;
    uint b_idx = get_group_id(2);
    if (b_idx >= batch) return;

    uint bdims[6] = {{bd0, bd1, bd2, bd3, bd4, bd5}};
    uint a_bs[6] = {{as0, as1, as2, as3, as4, as5}};
    uint b_bs[6] = {{bs0, bs1, bs2, bs3, bs4, bs5}};

    ulong a_batch_base = (ulong)a_off;
    ulong b_batch_base = (ulong)b_off;
    uint rem = b_idx;
    for (int i = (int)batch_rank - 1; i >= 0; --i) {{
        uint dim = bdims[i];
        uint coord = rem % dim;
        rem /= dim;
        a_batch_base += (ulong)coord * (ulong)a_bs[i];
        b_batch_base += (ulong)coord * (ulong)b_bs[i];
    }}

    float acc = 0.0f;
    uint num_tiles = (K + (uint)TILE - 1u) / (uint)TILE;
    for (uint t = 0u; t < num_tiles; ++t) {{
        uint a_col = t * (uint)TILE + lx;
        uint b_row = t * (uint)TILE + ly;
        As[ly][lx] = (row < M && a_col < K)
            ? load_elem(A, a_batch_base + (ulong)row * (ulong)sa_r + (ulong)a_col * (ulong)sa_c, dtype_code)
            : 0.0f;
        Bs[ly][lx] = (b_row < K && col < N)
            ? load_elem(B, b_batch_base + (ulong)b_row * (ulong)sb_r + (ulong)col * (ulong)sb_c, dtype_code)
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < (uint)TILE; ++k) {{
            acc += As[ly][k] * Bs[k][lx];
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    if (row < M && col < N) {{
        store_elem(C, (ulong)b_idx * (ulong)M * (ulong)N + (ulong)row * (ulong)N + (ulong)col, dtype_code, acc);
    }}
}}
"#
    )
}

fn addmm_tiled_source(tile: usize) -> String {
    format!(
        r#"{DTYPE_CONV_HEADER}
#define TILE {tile}
__kernel void addmm_tiled_float(
    const __global uchar* bias,
    const __global uchar* A,
    const __global uchar* B,
    __global uchar* C,
    const uint M,
    const uint N,
    const uint K,
    const uint bias_off, const uint sb_r, const uint sb_c,
    const uint a_off, const uint sa_r, const uint sa_c,
    const uint b_off, const uint sm_r, const uint sm_c,
    const float beta,
    const float alpha,
    const int dtype_code
) {{
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint col = get_group_id(0) * (uint)TILE + lx;
    uint row = get_group_id(1) * (uint)TILE + ly;

    float acc = 0.0f;
    uint num_tiles = (K + (uint)TILE - 1u) / (uint)TILE;
    for (uint t = 0u; t < num_tiles; ++t) {{
        uint a_col = t * (uint)TILE + lx;
        uint b_row = t * (uint)TILE + ly;
        As[ly][lx] = (row < M && a_col < K)
            ? load_elem(A, (ulong)a_off + (ulong)row * (ulong)sa_r + (ulong)a_col * (ulong)sa_c, dtype_code)
            : 0.0f;
        Bs[ly][lx] = (b_row < K && col < N)
            ? load_elem(B, (ulong)b_off + (ulong)b_row * (ulong)sm_r + (ulong)col * (ulong)sm_c, dtype_code)
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < (uint)TILE; ++k) {{
            acc += As[ly][k] * Bs[k][lx];
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    if (row < M && col < N) {{
        float res = (K > 0u && alpha != 0.0f) ? (alpha * acc) : 0.0f;
        if (beta != 0.0f) {{
            ulong b_pos = (ulong)bias_off + (ulong)row * (ulong)sb_r + (ulong)col * (ulong)sb_c;
            res += beta * load_elem(bias, b_pos, dtype_code);
        }}
        store_elem(C, (ulong)row * (ulong)N + (ulong)col, dtype_code, res);
    }}
}}
"#
    )
}

const OUTER_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void outer_float(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint sa,
    const uint b_off,
    const uint sb,
    const uint M,
    const uint N,
    const int dtype_code
) {
    uint col = get_global_id(0);
    uint row = get_global_id(1);
    if (row >= M || col >= N) return;
    float av = load_elem(a, (ulong)a_off + (ulong)row * (ulong)sa, dtype_code);
    float bv = load_elem(b, (ulong)b_off + (ulong)col * (ulong)sb, dtype_code);
    store_elem(out, (ulong)row * (ulong)N + (ulong)col, dtype_code, av * bv);
}
"#
);

const CONV1D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv1d_fwd_float(
    const __global uchar* x,
    const __global uchar* w,
    const __global uchar* bias,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint b_off,
    const uint has_bias,
    const uint N,
    const uint C_in,
    const uint L_in,
    const uint C_out,
    const uint K,
    const uint L_out,
    const uint stride,
    const uint padding,
    const uint dilation,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_out * (ulong)L_out;
    if (gid >= total) return;
    ulong ol = gid % (ulong)L_out;
    ulong tmp = gid / (ulong)L_out;
    ulong oc = tmp % (ulong)C_out;
    ulong n = tmp / (ulong)C_out;

    uint c_out_g = C_out / groups;
    uint c_in_g = C_in / groups;
    uint g = (uint)oc / c_out_g;
    uint ic_start = g * c_in_g;

    float acc = (has_bias != 0u) ? load_elem(bias, (ulong)b_off + oc, dtype_code) : 0.0f;
    ulong x_n_base = (ulong)x_off + n * (ulong)C_in * (ulong)L_in;
    ulong w_oc_base = (ulong)w_off + oc * (ulong)c_in_g * (ulong)K;

    for (uint icl = 0u; icl < c_in_g; ++icl) {
        ulong x_c_base = x_n_base + (ulong)(ic_start + icl) * (ulong)L_in;
        ulong w_c_base = w_oc_base + (ulong)icl * (ulong)K;
        for (uint k = 0u; k < K; ++k) {
            long il = (long)ol * (long)stride + (long)k * (long)dilation - (long)padding;
            if (il >= 0L && il < (long)L_in) {
                float xv = load_elem(x, x_c_base + (ulong)il, dtype_code);
                float wv = load_elem(w, w_c_base + (ulong)k, dtype_code);
                acc += xv * wv;
            }
        }
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

const CONV1D_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv1d_bwd_x_float(
    const __global uchar* grad_out,
    const __global uchar* w,
    __global uchar* grad_x,
    const uint go_off,
    const uint w_off,
    const uint N,
    const uint C_in,
    const uint L_in,
    const uint C_out,
    const uint K,
    const uint L_out,
    const uint stride,
    const uint padding,
    const uint dilation,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_in * (ulong)L_in;
    if (gid >= total) return;
    ulong il = gid % (ulong)L_in;
    ulong tmp = gid / (ulong)L_in;
    ulong ic = tmp % (ulong)C_in;
    ulong n = tmp / (ulong)C_in;

    uint c_in_g = C_in / groups;
    uint c_out_g = C_out / groups;
    uint g = (uint)ic / c_in_g;
    uint icl = (uint)ic % c_in_g;
    uint oc_start = g * c_out_g;

    float acc = 0.0f;
    ulong go_n_base = (ulong)go_off + n * (ulong)C_out * (ulong)L_out;
    for (uint ocl = 0u; ocl < c_out_g; ++ocl) {
        uint oc = oc_start + ocl;
        ulong go_c_base = go_n_base + (ulong)oc * (ulong)L_out;
        ulong w_c_base = (ulong)w_off + ((ulong)oc * (ulong)c_in_g + (ulong)icl) * (ulong)K;
        for (uint k = 0u; k < K; ++k) {
            long num = (long)il + (long)padding - (long)k * (long)dilation;
            if (num >= 0L && (num % (long)stride) == 0L) {
                long ol = num / (long)stride;
                if (ol < (long)L_out) {
                    float gv = load_elem(grad_out, go_c_base + (ulong)ol, dtype_code);
                    float wv = load_elem(w, w_c_base + (ulong)k, dtype_code);
                    acc += gv * wv;
                }
            }
        }
    }
    store_elem(grad_x, gid, dtype_code, acc);
}
"#
);

const CONV1D_BWD_W_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv1d_bwd_w_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* grad_w,
    const uint go_off,
    const uint x_off,
    const uint N,
    const uint C_in,
    const uint L_in,
    const uint C_out,
    const uint K,
    const uint L_out,
    const uint stride,
    const uint padding,
    const uint dilation,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    uint c_in_g = C_in / groups;
    ulong total = (ulong)C_out * (ulong)c_in_g * (ulong)K;
    if (gid >= total) return;
    ulong k = gid % (ulong)K;
    ulong tmp = gid / (ulong)K;
    ulong icl = tmp % (ulong)c_in_g;
    ulong oc = tmp / (ulong)c_in_g;

    uint c_out_g = C_out / groups;
    uint g = (uint)oc / c_out_g;
    uint ic = g * c_in_g + (uint)icl;

    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong go_base = (ulong)go_off + ((ulong)n * (ulong)C_out + oc) * (ulong)L_out;
        ulong x_base = (ulong)x_off + ((ulong)n * (ulong)C_in + (ulong)ic) * (ulong)L_in;
        for (uint ol = 0u; ol < L_out; ++ol) {
            long il = (long)ol * (long)stride + (long)k * (long)dilation - (long)padding;
            if (il >= 0L && il < (long)L_in) {
                float gv = load_elem(grad_out, go_base + (ulong)ol, dtype_code);
                float xv = load_elem(x, x_base + (ulong)il, dtype_code);
                acc += gv * xv;
            }
        }
    }
    store_elem(grad_w, gid, dtype_code, acc);
}
"#
);

/// Shared bias-gradient reduction for both Conv1d (`spatial = L_out`) and Conv2d (`spatial = H_out * W_out`).
const CONV_BWD_BIAS_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv_bwd_bias_float(
    const __global uchar* grad_out,
    __global uchar* grad_bias,
    const uint go_off,
    const uint N,
    const uint C_out,
    const uint spatial,
    const int dtype_code
) {
    uint oc = get_global_id(0);
    if (oc >= C_out) return;
    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong base = (ulong)go_off + ((ulong)n * (ulong)C_out + (ulong)oc) * (ulong)spatial;
        for (uint s = 0u; s < spatial; ++s) {
            acc += load_elem(grad_out, base + (ulong)s, dtype_code);
        }
    }
    store_elem(grad_bias, (ulong)oc, dtype_code, acc);
}
"#
);

const CONV2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv2d_fwd_float(
    const __global uchar* x,
    const __global uchar* w,
    const __global uchar* bias,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint b_off,
    const uint has_bias,
    const uint N,
    const uint C_in,
    const uint H_in,
    const uint W_in,
    const uint C_out,
    const uint K_h,
    const uint K_w,
    const uint H_out,
    const uint W_out,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint dh,
    const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_out * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong oc = tmp % (ulong)C_out;
    ulong n = tmp / (ulong)C_out;

    uint c_out_g = C_out / groups;
    uint c_in_g = C_in / groups;
    uint g = (uint)oc / c_out_g;
    uint ic_start = g * c_in_g;

    float acc = (has_bias != 0u) ? load_elem(bias, (ulong)b_off + oc, dtype_code) : 0.0f;
    ulong hw_in = (ulong)H_in * (ulong)W_in;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong x_n_base = (ulong)x_off + n * (ulong)C_in * hw_in;
    ulong w_oc_base = (ulong)w_off + oc * (ulong)c_in_g * k_hw;

    for (uint icl = 0u; icl < c_in_g; ++icl) {
        ulong x_c_base = x_n_base + (ulong)(ic_start + icl) * hw_in;
        ulong w_c_base = w_oc_base + (ulong)icl * k_hw;
        for (uint kh = 0u; kh < K_h; ++kh) {
            long ih = (long)oh * (long)sh + (long)kh * (long)dh - (long)ph;
            if (ih < 0L || ih >= (long)H_in) continue;
            ulong x_row = x_c_base + (ulong)ih * (ulong)W_in;
            ulong w_row = w_c_base + (ulong)kh * (ulong)K_w;
            for (uint kw = 0u; kw < K_w; ++kw) {
                long iw = (long)ow * (long)sw + (long)kw * (long)dw - (long)pw;
                if (iw >= 0L && iw < (long)W_in) {
                    float xv = load_elem(x, x_row + (ulong)iw, dtype_code);
                    float wv = load_elem(w, w_row + (ulong)kw, dtype_code);
                    acc += xv * wv;
                }
            }
        }
    }
    store_elem(out, gid, dtype_code, acc);
}
"#
);

const CONV2D_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv2d_bwd_x_float(
    const __global uchar* grad_out,
    const __global uchar* w,
    __global uchar* grad_x,
    const uint go_off,
    const uint w_off,
    const uint N,
    const uint C_in,
    const uint H_in,
    const uint W_in,
    const uint C_out,
    const uint K_h,
    const uint K_w,
    const uint H_out,
    const uint W_out,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint dh,
    const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)C_in * (ulong)H_in * (ulong)W_in;
    if (gid >= total) return;
    ulong iw = gid % (ulong)W_in;
    ulong tmp = gid / (ulong)W_in;
    ulong ih = tmp % (ulong)H_in;
    tmp /= (ulong)H_in;
    ulong ic = tmp % (ulong)C_in;
    ulong n = tmp / (ulong)C_in;

    uint c_in_g = C_in / groups;
    uint c_out_g = C_out / groups;
    uint g = (uint)ic / c_in_g;
    uint icl = (uint)ic % c_in_g;
    uint oc_start = g * c_out_g;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong k_hw = (ulong)K_h * (ulong)K_w;
    ulong go_n_base = (ulong)go_off + n * (ulong)C_out * hw_out;

    float acc = 0.0f;
    for (uint ocl = 0u; ocl < c_out_g; ++ocl) {
        uint oc = oc_start + ocl;
        ulong go_c_base = go_n_base + (ulong)oc * hw_out;
        ulong w_c_base = (ulong)w_off + ((ulong)oc * (ulong)c_in_g + (ulong)icl) * k_hw;
        for (uint kh = 0u; kh < K_h; ++kh) {
            long nh = (long)ih + (long)ph - (long)kh * (long)dh;
            if (nh < 0L || (nh % (long)sh) != 0L) continue;
            long oh = nh / (long)sh;
            if (oh >= (long)H_out) continue;
            ulong go_row = go_c_base + (ulong)oh * (ulong)W_out;
            ulong w_row = w_c_base + (ulong)kh * (ulong)K_w;
            for (uint kw = 0u; kw < K_w; ++kw) {
                long nw = (long)iw + (long)pw - (long)kw * (long)dw;
                if (nw >= 0L && (nw % (long)sw) == 0L) {
                    long ow = nw / (long)sw;
                    if (ow < (long)W_out) {
                        float gv = load_elem(grad_out, go_row + (ulong)ow, dtype_code);
                        float wv = load_elem(w, w_row + (ulong)kw, dtype_code);
                        acc += gv * wv;
                    }
                }
            }
        }
    }
    store_elem(grad_x, gid, dtype_code, acc);
}
"#
);

const CONV2D_BWD_W_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void conv2d_bwd_w_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* grad_w,
    const uint go_off,
    const uint x_off,
    const uint N,
    const uint C_in,
    const uint H_in,
    const uint W_in,
    const uint C_out,
    const uint K_h,
    const uint K_w,
    const uint H_out,
    const uint W_out,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint dh,
    const uint dw,
    const uint groups,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    uint c_in_g = C_in / groups;
    ulong total = (ulong)C_out * (ulong)c_in_g * (ulong)K_h * (ulong)K_w;
    if (gid >= total) return;
    ulong kw = gid % (ulong)K_w;
    ulong tmp = gid / (ulong)K_w;
    ulong kh = tmp % (ulong)K_h;
    tmp /= (ulong)K_h;
    ulong icl = tmp % (ulong)c_in_g;
    ulong oc = tmp / (ulong)c_in_g;

    uint c_out_g = C_out / groups;
    uint g = (uint)oc / c_out_g;
    uint ic = g * c_in_g + (uint)icl;

    ulong hw_out = (ulong)H_out * (ulong)W_out;
    ulong hw_in = (ulong)H_in * (ulong)W_in;

    float acc = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        ulong go_c_base = (ulong)go_off + ((ulong)n * (ulong)C_out + oc) * hw_out;
        ulong x_c_base = (ulong)x_off + ((ulong)n * (ulong)C_in + (ulong)ic) * hw_in;
        for (uint oh = 0u; oh < H_out; ++oh) {
            long ih = (long)oh * (long)sh + (long)kh * (long)dh - (long)ph;
            if (ih < 0L || ih >= (long)H_in) continue;
            ulong go_row = go_c_base + (ulong)oh * (ulong)W_out;
            ulong x_row = x_c_base + (ulong)ih * (ulong)W_in;
            for (uint ow = 0u; ow < W_out; ++ow) {
                long iw = (long)ow * (long)sw + (long)kw * (long)dw - (long)pw;
                if (iw >= 0L && iw < (long)W_in) {
                    float gv = load_elem(grad_out, go_row + (ulong)ow, dtype_code);
                    float xv = load_elem(x, x_row + (ulong)iw, dtype_code);
                    acc += gv * xv;
                }
            }
        }
    }
    store_elem(grad_w, gid, dtype_code, acc);
}
"#
);

const MAX_POOL2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_pool2d_fwd_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint planes,
    const uint H,
    const uint W,
    const uint H_out,
    const uint W_out,
    const uint kh,
    const uint kw,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    ulong x_plane = (ulong)x_off + plane * (ulong)H * (ulong)W;
    float best = -INFINITY;
    int best_idx = -1;
    for (uint ky = 0u; ky < kh; ++ky) {
        long ih = (long)oh * (long)sh + (long)ky - (long)ph;
        if (ih < 0L || ih >= (long)H) continue;
        for (uint kx = 0u; kx < kw; ++kx) {
            long iw = (long)ow * (long)sw + (long)kx - (long)pw;
            if (iw < 0L || iw >= (long)W) continue;
            long spatial = ih * (long)W + iw;
            float v = load_elem(x, x_plane + (ulong)spatial, dtype_code);
            if (best_idx < 0 || (!isnan(best) && isnan(v)) || (v > best)) {
                best = v;
                best_idx = (int)spatial;
            }
        }
    }
    store_elem(vals_out, gid, dtype_code, best);
    idxs_out[gid] = (best_idx < 0) ? 0 : best_idx;
}
"#
);

const MAX_POOL2D_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_pool2d_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* indices,
    __global float* grad_in_f32,
    volatile __global uint* oob_flag,
    const uint go_off,
    const uint idx_off,
    const uint total_out,
    const uint out_plane_size,
    const uint in_plane_size,
    const int is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_out) return;
    ulong plane = gid / (ulong)out_plane_size;
    long spatial = load_index(indices, (ulong)idx_off + gid, is_i64);
    if (spatial < 0L || spatial >= (long)in_plane_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    ulong dst_pos = plane * (ulong)in_plane_size + (ulong)spatial;
    atomic_add_f32(&grad_in_f32[dst_pos], g);
}
"#
);

const AVG_POOL2D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void avg_pool2d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint H,
    const uint W,
    const uint H_out,
    const uint W_out,
    const uint kh,
    const uint kw,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint count_include_pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H_out * (ulong)W_out;
    if (gid >= total) return;
    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    ulong plane = tmp / (ulong)H_out;

    long h_start = (long)oh * (long)sh - (long)ph;
    long w_start = (long)ow * (long)sw - (long)pw;
    long h_end = h_start + (long)kh;
    long w_end = w_start + (long)kw;
    long ih_s = (h_start > 0L) ? h_start : 0L;
    long iw_s = (w_start > 0L) ? w_start : 0L;
    long ih_e = (h_end < (long)H) ? h_end : (long)H;
    long iw_e = (w_end < (long)W) ? w_end : (long)W;

    ulong x_plane = (ulong)x_off + plane * (ulong)H * (ulong)W;
    float sum = 0.0f;
    for (long ih = ih_s; ih < ih_e; ++ih) {
        ulong row = x_plane + (ulong)ih * (ulong)W;
        for (long iw = iw_s; iw < iw_e; ++iw) {
            sum += load_elem(x, row + (ulong)iw, dtype_code);
        }
    }
    long valid_h = (ih_e > ih_s) ? (ih_e - ih_s) : 0L;
    long valid_w = (iw_e > iw_s) ? (iw_e - iw_s) : 0L;
    float denom = (count_include_pad != 0u) ? (float)((ulong)kh * (ulong)kw) : (float)(valid_h * valid_w);
    float res = (denom > 0.0f) ? (sum / denom) : 0.0f;
    store_elem(out, gid, dtype_code, res);
}
"#
);

const AVG_POOL2D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void avg_pool2d_bwd_float(
    const __global uchar* grad_out,
    __global uchar* grad_in,
    const uint go_off,
    const uint planes,
    const uint H,
    const uint W,
    const uint H_out,
    const uint W_out,
    const uint kh,
    const uint kw,
    const uint sh,
    const uint sw,
    const uint ph,
    const uint pw,
    const uint count_include_pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)H * (ulong)W;
    if (gid >= total) return;
    ulong iw = gid % (ulong)W;
    ulong tmp = gid / (ulong)W;
    ulong ih = tmp % (ulong)H;
    ulong plane = tmp / (ulong)H;

    long oh_num = (long)ih + (long)ph - (long)kh + 1L;
    long oh_s = (oh_num <= 0L) ? 0L : ((oh_num + (long)sh - 1L) / (long)sh);
    long oh_e = ((long)ih + (long)ph) / (long)sh;
    if (oh_e >= (long)H_out) oh_e = (long)H_out - 1L;

    long ow_num = (long)iw + (long)pw - (long)kw + 1L;
    long ow_s = (ow_num <= 0L) ? 0L : ((ow_num + (long)sw - 1L) / (long)sw);
    long ow_e = ((long)iw + (long)pw) / (long)sw;
    if (ow_e >= (long)W_out) ow_e = (long)W_out - 1L;

    ulong go_plane = (ulong)go_off + plane * (ulong)H_out * (ulong)W_out;
    float acc = 0.0f;
    for (long oh = oh_s; oh <= oh_e; ++oh) {
        long h_start = oh * (long)sh - (long)ph;
        long h_end = h_start + (long)kh;
        long ih_s = (h_start > 0L) ? h_start : 0L;
        long ih_e = (h_end < (long)H) ? h_end : (long)H;
        long valid_h = (ih_e > ih_s) ? (ih_e - ih_s) : 0L;
        ulong go_row = go_plane + (ulong)oh * (ulong)W_out;
        for (long ow = ow_s; ow <= ow_e; ++ow) {
            long w_start = ow * (long)sw - (long)pw;
            long w_end = w_start + (long)kw;
            long iw_s = (w_start > 0L) ? w_start : 0L;
            long iw_e = (w_end < (long)W) ? w_end : (long)W;
            long valid_w = (iw_e > iw_s) ? (iw_e - iw_s) : 0L;
            float denom = (count_include_pad != 0u) ? (float)((ulong)kh * (ulong)kw) : (float)(valid_h * valid_w);
            if (denom > 0.0f) {
                acc += load_elem(grad_out, go_row + (ulong)ow, dtype_code) / denom;
            }
        }
    }
    store_elem(grad_in, gid, dtype_code, acc);
}
"#
);

const PAD_CONST_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void pad_const_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint out_numel,
    const uint rank,
    const float pad_value,
    const int dtype_code,
    const uint od0, const uint od1, const uint od2, const uint od3,
    const uint od4, const uint od5, const uint od6, const uint od7,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint is0, const uint is1, const uint is2, const uint is3,
    const uint is4, const uint is5, const uint is6, const uint is7,
    const int pl0, const int pl1, const int pl2, const int pl3,
    const int pl4, const int pl5, const int pl6, const int pl7
) {
    uint gid = get_global_id(0);
    if (gid >= out_numel) return;
    uint od[8] = {od0, od1, od2, od3, od4, od5, od6, od7};
    uint id[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint is_arr[8] = {is0, is1, is2, is3, is4, is5, is6, is7};
    int pl[8] = {pl0, pl1, pl2, pl3, pl4, pl5, pl6, pl7};

    uint rem = gid;
    ulong src_pos = (ulong)x_off;
    int in_bounds = 1;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint dim = od[i];
        uint coord = rem % dim;
        rem /= dim;
        int in_coord = (int)coord - pl[i];
        if (in_coord < 0 || in_coord >= (int)id[i]) {
            in_bounds = 0;
        } else {
            src_pos += (ulong)in_coord * (ulong)is_arr[i];
        }
    }
    float res = (in_bounds != 0) ? load_elem(x, src_pos, dtype_code) : pad_value;
    store_elem(out, (ulong)gid, dtype_code, res);
}
"#
);

const PAD_CONST_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void pad_const_nd_float(
    const __global uchar* x,
    __global uchar* out,
    const __global int* meta,
    const uint x_off,
    const uint out_numel,
    const uint rank,
    const float pad_value,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= out_numel) return;
    uint rem = gid;
    ulong src_pos = (ulong)x_off;
    int in_bounds = 1;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint odim = (uint)meta[i];
        uint idim = (uint)meta[rank + (uint)i];
        uint istride = (uint)meta[2u * rank + (uint)i];
        int pl = meta[3u * rank + (uint)i];
        uint coord = rem % odim;
        rem /= odim;
        int in_coord = (int)coord - pl;
        if (in_coord < 0 || in_coord >= (int)idim) {
            in_bounds = 0;
        } else {
            src_pos += (ulong)in_coord * (ulong)istride;
        }
    }
    float res = (in_bounds != 0) ? load_elem(x, src_pos, dtype_code) : pad_value;
    store_elem(out, (ulong)gid, dtype_code, res);
}
"#
);

const RMS_NORM_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void rms_norm_bwd_x_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* weight,
    __global uchar* grad_x,
    __global float* inv_rms_out,
    const uint go_off,
    const uint x_off,
    const uint w_off,
    const uint has_weight,
    const uint rows,
    const uint d,
    const float eps,
    const int dtype_code
) {
    uint r = get_global_id(0);
    if (r >= rows) return;
    ulong row_base = (ulong)r * (ulong)d;
    ulong go_base = (ulong)go_off + row_base;
    ulong x_base = (ulong)x_off + row_base;

    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (uint j = 0u; j < d; ++j) {
        float xv = load_elem(x, x_base + (ulong)j, dtype_code);
        float gv = load_elem(grad_out, go_base + (ulong)j, dtype_code);
        float wv = (has_weight != 0u) ? load_elem(weight, (ulong)w_off + (ulong)j, dtype_code) : 1.0f;
        sum_sq += xv * xv;
        dot += (gv * wv) * xv;
    }
    float inv_rms = 1.0f / sqrt(sum_sq / (float)d + eps);
    inv_rms_out[r] = inv_rms;
    float coeff = (inv_rms * inv_rms) * (dot / (float)d);
    for (uint j = 0u; j < d; ++j) {
        float xv = load_elem(x, x_base + (ulong)j, dtype_code);
        float gv = load_elem(grad_out, go_base + (ulong)j, dtype_code);
        float wv = (has_weight != 0u) ? load_elem(weight, (ulong)w_off + (ulong)j, dtype_code) : 1.0f;
        float gx = inv_rms * (gv * wv - xv * coeff);
        store_elem(grad_x, row_base + (ulong)j, dtype_code, gx);
    }
}
"#
);

const RMS_NORM_BWD_W_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void rms_norm_bwd_w_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global float* inv_rms_buf,
    __global uchar* grad_w,
    const uint go_off,
    const uint x_off,
    const uint rows,
    const uint d,
    const int dtype_code
) {
    uint j = get_global_id(0);
    if (j >= d) return;
    float acc = 0.0f;
    for (uint r = 0u; r < rows; ++r) {
        ulong off = (ulong)r * (ulong)d + (ulong)j;
        float gv = load_elem(grad_out, (ulong)go_off + off, dtype_code);
        float xv = load_elem(x, (ulong)x_off + off, dtype_code);
        acc += gv * xv * inv_rms_buf[r];
    }
    store_elem(grad_w, (ulong)j, dtype_code, acc);
}
"#
);

const LAYER_NORM_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void layer_norm_fwd_float(
    const __global uchar* x,
    const __global uchar* weight,
    const __global uchar* bias,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint b_off,
    const uint rows,
    const uint d,
    const float eps,
    const int dtype_code
) {
    uint r = get_global_id(0);
    if (r >= rows) return;
    ulong row_base = (ulong)r * (ulong)d;
    ulong x_base = (ulong)x_off + row_base;

    float sum = 0.0f;
    for (uint j = 0u; j < d; ++j) {
        sum += load_elem(x, x_base + (ulong)j, dtype_code);
    }
    float mean = sum / (float)d;

    float var_sum = 0.0f;
    for (uint j = 0u; j < d; ++j) {
        float diff = load_elem(x, x_base + (ulong)j, dtype_code) - mean;
        var_sum += diff * diff;
    }
    float inv_std = 1.0f / sqrt(var_sum / (float)d + eps);

    for (uint j = 0u; j < d; ++j) {
        float xv = load_elem(x, x_base + (ulong)j, dtype_code);
        float wv = load_elem(weight, (ulong)w_off + (ulong)j, dtype_code);
        float bv = load_elem(bias, (ulong)b_off + (ulong)j, dtype_code);
        float y = ((xv - mean) * inv_std) * wv + bv;
        store_elem(out, row_base + (ulong)j, dtype_code, y);
    }
}
"#
);

const LAYER_NORM_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void layer_norm_bwd_x_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* weight,
    __global uchar* grad_x,
    __global float* mean_out,
    __global float* inv_std_out,
    const uint go_off,
    const uint x_off,
    const uint w_off,
    const uint rows,
    const uint d,
    const float eps,
    const int dtype_code
) {
    uint r = get_global_id(0);
    if (r >= rows) return;
    ulong row_base = (ulong)r * (ulong)d;
    ulong go_base = (ulong)go_off + row_base;
    ulong x_base = (ulong)x_off + row_base;

    float sum = 0.0f;
    for (uint j = 0u; j < d; ++j) {
        sum += load_elem(x, x_base + (ulong)j, dtype_code);
    }
    float mean = sum / (float)d;

    float var_sum = 0.0f;
    for (uint j = 0u; j < d; ++j) {
        float diff = load_elem(x, x_base + (ulong)j, dtype_code) - mean;
        var_sum += diff * diff;
    }
    float inv_std = 1.0f / sqrt(var_sum / (float)d + eps);
    mean_out[r] = mean;
    inv_std_out[r] = inv_std;

    float sum_u = 0.0f;
    float sum_u_xhat = 0.0f;
    for (uint j = 0u; j < d; ++j) {
        float xv = load_elem(x, x_base + (ulong)j, dtype_code);
        float gv = load_elem(grad_out, go_base + (ulong)j, dtype_code);
        float wv = load_elem(weight, (ulong)w_off + (ulong)j, dtype_code);
        float u = gv * wv;
        float xhat = (xv - mean) * inv_std;
        sum_u += u;
        sum_u_xhat += u * xhat;
    }
    float c1 = sum_u / (float)d;
    float c2 = sum_u_xhat / (float)d;
    for (uint j = 0u; j < d; ++j) {
        float xv = load_elem(x, x_base + (ulong)j, dtype_code);
        float gv = load_elem(grad_out, go_base + (ulong)j, dtype_code);
        float wv = load_elem(weight, (ulong)w_off + (ulong)j, dtype_code);
        float u = gv * wv;
        float xhat = (xv - mean) * inv_std;
        float gx = inv_std * (u - c1 - xhat * c2);
        store_elem(grad_x, row_base + (ulong)j, dtype_code, gx);
    }
}
"#
);

const LAYER_NORM_BWD_WB_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void layer_norm_bwd_wb_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global float* mean_buf,
    const __global float* inv_std_buf,
    __global uchar* grad_w,
    __global uchar* grad_b,
    const uint go_off,
    const uint x_off,
    const uint rows,
    const uint d,
    const int dtype_code
) {
    uint j = get_global_id(0);
    if (j >= d) return;
    float dw = 0.0f;
    float db = 0.0f;
    for (uint r = 0u; r < rows; ++r) {
        ulong off = (ulong)r * (ulong)d + (ulong)j;
        float gv = load_elem(grad_out, (ulong)go_off + off, dtype_code);
        float xv = load_elem(x, (ulong)x_off + off, dtype_code);
        float xhat = (xv - mean_buf[r]) * inv_std_buf[r];
        dw += gv * xhat;
        db += gv;
    }
    store_elem(grad_w, (ulong)j, dtype_code, dw);
    store_elem(grad_b, (ulong)j, dtype_code, db);
}
"#
);

const EMBEDDING_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void embedding_fwd_float(
    const __global uchar* weight,
    const __global uchar* indices,
    __global uchar* out,
    volatile __global uint* oob_flag,
    const uint w_off,
    const uint idx_off,
    const uint n_indices,
    const uint vocab,
    const uint dim,
    const int is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong stride = (dim > 0u) ? (ulong)dim : 1UL;
    ulong total = (ulong)n_indices * stride;
    if (gid >= total) return;
    ulong i = gid / stride;
    ulong col = gid % stride;
    long raw = load_index(indices, (ulong)idx_off + i, is_i64);
    if (raw < 0L || raw >= (long)vocab) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    if (dim > 0u) {
        float v = load_elem(weight, (ulong)w_off + (ulong)raw * (ulong)dim + col, dtype_code);
        store_elem(out, i * (ulong)dim + col, dtype_code, v);
    }
}
"#
);

const EMBEDDING_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void embedding_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* indices,
    __global float* grad_w_f32,
    volatile __global uint* oob_flag,
    const uint go_off,
    const uint idx_off,
    const uint n_indices,
    const uint vocab,
    const uint dim,
    const int is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong stride = (dim > 0u) ? (ulong)dim : 1UL;
    ulong total = (ulong)n_indices * stride;
    if (gid >= total) return;
    ulong i = gid / stride;
    ulong col = gid % stride;
    long raw = load_index(indices, (ulong)idx_off + i, is_i64);
    if (raw < 0L || raw >= (long)vocab) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    if (dim > 0u) {
        float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
        atomic_add_f32(&grad_w_f32[(ulong)raw * (ulong)dim + col], g);
    }
}
"#
);

const CE_FWD_ROWS_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define CE_WG 64
__kernel void ce_fwd_rows_float(
    const __global uchar* logits,
    const __global uchar* targets,
    __global float* row_loss,
    __global uint* row_valid,
    volatile __global uint* oob_flag,
    const uint l_off,
    const uint t_off,
    const uint N,
    const uint V,
    const uint has_ignore,
    const long ignore_index,
    const float label_smoothing,
    const int is_i64,
    const int dtype_code
) {
    uint row = get_group_id(0);
    if (row >= N) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    long target = load_index(targets, (ulong)t_off + (ulong)row, is_i64);
    if (has_ignore != 0u && target == ignore_index) {
        if (lid == 0u) {
            row_loss[row] = 0.0f;
            row_valid[row] = 0u;
        }
        return;
    }
    if (target < 0L || target >= (long)V) {
        if (lid == 0u) {
            atomic_xchg(oob_flag, 1u);
            row_loss[row] = 0.0f;
            row_valid[row] = 0u;
        }
        return;
    }

    __local float l_max[CE_WG];
    __local float l_sum[CE_WG];

    ulong row_base = (ulong)l_off + (ulong)row * (ulong)V;
    float local_max = -INFINITY;
    float local_zsum = 0.0f;
    for (uint c = lid; c < V; c += lsize) {
        float z = load_elem(logits, row_base + (ulong)c, dtype_code);
        if (z > local_max) local_max = z;
        if (label_smoothing > 0.0f) {
            local_zsum += z;
        }
    }
    l_max[lid] = local_max;
    l_sum[lid] = local_zsum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            if (l_max[lid + s] > l_max[lid]) l_max[lid] = l_max[lid + s];
            if (label_smoothing > 0.0f) {
                l_sum[lid] += l_sum[lid + s];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_v = l_max[0];
    float mean_z = (label_smoothing > 0.0f) ? (l_sum[0] / (float)V) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_exp = 0.0f;
    for (uint c = lid; c < V; c += lsize) {
        float z = load_elem(logits, row_base + (ulong)c, dtype_code);
        local_exp += exp(z - max_v);
    }
    l_sum[lid] = local_exp;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            l_sum[lid] += l_sum[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        float lse = max_v + log(l_sum[0]);
        float loss = lse;
        if (label_smoothing < 1.0f) {
            float tz = load_elem(logits, row_base + (ulong)target, dtype_code);
            loss -= (1.0f - label_smoothing) * tz;
        }
        if (label_smoothing > 0.0f) {
            loss -= label_smoothing * mean_z;
        }
        row_loss[row] = loss;
        row_valid[row] = 1u;
    }
}
"#
);

const CE_REDUCE_LOSS_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define CE_WG 64
__kernel void ce_reduce_loss_float(
    const __global float* row_loss,
    const __global uint* row_valid,
    __global uchar* out,
    const uint N,
    const uint is_mean,
    const int out_dtype_code
) {
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    __local float l_sum[CE_WG];
    __local uint l_cnt[CE_WG];

    float sum = 0.0f;
    uint cnt = 0u;
    for (uint r = lid; r < N; r += lsize) {
        if (row_valid[r] != 0u) {
            sum += row_loss[r];
            cnt += 1u;
        }
    }
    l_sum[lid] = sum;
    l_cnt[lid] = cnt;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            l_sum[lid] += l_sum[lid + s];
            l_cnt[lid] += l_cnt[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        float res;
        if (is_mean != 0u) {
            res = (l_cnt[0] == 0u) ? NAN : (l_sum[0] / (float)l_cnt[0]);
        } else {
            res = l_sum[0];
        }
        store_elem(out, 0UL, out_dtype_code, res);
    }
}
"#
);

const CE_COUNT_VALID_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define CE_WG 64
__kernel void ce_count_valid(
    const __global uchar* targets,
    __global uint* valid_count_out,
    volatile __global uint* oob_flag,
    const uint t_off,
    const uint N,
    const uint V,
    const uint has_ignore,
    const long ignore_index,
    const int is_i64
) {
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    __local uint l_cnt[CE_WG];

    uint cnt = 0u;
    for (uint r = lid; r < N; r += lsize) {
        long t = load_index(targets, (ulong)t_off + (ulong)r, is_i64);
        if (has_ignore != 0u && t == ignore_index) {
            continue;
        }
        if (t < 0L || t >= (long)V) {
            atomic_xchg(oob_flag, 1u);
            continue;
        }
        cnt += 1u;
    }
    l_cnt[lid] = cnt;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            l_cnt[lid] += l_cnt[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        valid_count_out[0] = l_cnt[0];
    }
}
"#
);

const CE_BWD_ROWS_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define CE_WG 64
__kernel void ce_bwd_rows_float(
    const __global uchar* grad_out,
    const __global uchar* logits,
    const __global uchar* targets,
    const __global uint* valid_count_buf,
    __global uchar* grad_logits,
    volatile __global uint* oob_flag,
    const uint go_off,
    const uint l_off,
    const uint t_off,
    const uint N,
    const uint V,
    const uint red_mode,
    const uint use_scalar_grad,
    const float scalar_grad,
    const uint has_ignore,
    const long ignore_index,
    const float label_smoothing,
    const int is_i64,
    const int dtype_code,
    const float ext_scale
) {
    uint row = get_group_id(0);
    if (row >= N) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    ulong out_row_base = (ulong)row * (ulong)V;
    long target = load_index(targets, (ulong)t_off + (ulong)row, is_i64);
    if (has_ignore != 0u && target == ignore_index) {
        for (uint c = lid; c < V; c += lsize) {
            store_elem(grad_logits, out_row_base + (ulong)c, dtype_code, 0.0f);
        }
        return;
    }
    if (target < 0L || target >= (long)V) {
        if (lid == 0u) {
            atomic_xchg(oob_flag, 1u);
        }
        for (uint c = lid; c < V; c += lsize) {
            store_elem(grad_logits, out_row_base + (ulong)c, dtype_code, 0.0f);
        }
        return;
    }

    __local float l_buf[CE_WG];
    ulong row_base = (ulong)l_off + out_row_base;

    float local_max = -INFINITY;
    for (uint c = lid; c < V; c += lsize) {
        float z = load_elem(logits, row_base + (ulong)c, dtype_code);
        if (z > local_max) local_max = z;
    }
    l_buf[lid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
        if (lid < s && l_buf[lid + s] > l_buf[lid]) {
            l_buf[lid] = l_buf[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_v = l_buf[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_exp = 0.0f;
    for (uint c = lid; c < V; c += lsize) {
        float z = load_elem(logits, row_base + (ulong)c, dtype_code);
        local_exp += exp(z - max_v);
    }
    l_buf[lid] = local_exp;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            l_buf[lid] += l_buf[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_sum = 1.0f / l_buf[0];

    float upstream;
    if (use_scalar_grad != 0u) {
        upstream = scalar_grad / (float)N;
    } else if (red_mode == 0u) {
        upstream = load_elem(grad_out, (ulong)go_off + (ulong)row, dtype_code);
    } else if (red_mode == 1u) {
        uint vc = valid_count_buf[0];
        upstream = (vc > 0u) ? (load_elem(grad_out, (ulong)go_off, dtype_code) / (float)vc) : 0.0f;
    } else {
        upstream = load_elem(grad_out, (ulong)go_off, dtype_code);
    }
    upstream *= ext_scale;

    float smooth_bias = label_smoothing / (float)V;
    float target_weight = 1.0f - label_smoothing;
    uint target_u = (uint)target;
    for (uint c = lid; c < V; c += lsize) {
        float z = load_elem(logits, row_base + (ulong)c, dtype_code);
        float p = exp(z - max_v) * inv_sum;
        float g = (p - smooth_bias - ((c == target_u) ? target_weight : 0.0f)) * upstream;
        store_elem(grad_logits, out_row_base + (ulong)c, dtype_code, g);
    }
}
"#
);

/// O(T)-memory Flash-style online-softmax SDPA forward kernel supporting GQA, causal, sliding window,
/// custom scale, arbitrary `D`/`D_v`, and `F32`/`F16`/`BF16` inputs with `F32` LSE output.
const SDPA_EXT_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define SDPA_WG 64
__kernel void sdpa_ext_fwd_float(
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    __global uchar* O,
    __global float* LSE,
    const uint q_off,
    const uint k_off,
    const uint v_off,
    const uint B,
    const uint H_q,
    const uint H_kv,
    const uint T_q,
    const uint T_k,
    const uint D,
    const uint D_v,
    const uint is_causal,
    const uint window_size,
    const float scale,
    const int dtype_code
) {
    ulong bhq_qi = (ulong)get_group_id(0);
    ulong total_rows = (ulong)B * (ulong)H_q * (ulong)T_q;
    if (bhq_qi >= total_rows) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint qi = (uint)(bhq_qi % (ulong)T_q);
    ulong bhq = bhq_qi / (ulong)T_q;
    uint h_q = (uint)(bhq % (ulong)H_q);
    ulong b = bhq / (ulong)H_q;
    uint gqa_group = H_q / H_kv;
    uint h_kv = h_q / gqa_group;

    uint k_begin = (window_size > 0u && qi >= window_size) ? (qi - window_size + 1u) : 0u;
    uint k_end = T_k;
    if (is_causal != 0u && (ulong)qi + 1UL < (ulong)k_end) k_end = qi + 1u;
    if (window_size > 0u && (ulong)qi + (ulong)window_size < (ulong)k_end) k_end = qi + window_size;

    ulong q_base = (ulong)q_off + bhq_qi * (ulong)D;
    ulong k_bh = (ulong)k_off + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D;
    ulong v_bh = (ulong)v_off + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D_v;
    ulong o_base = bhq_qi * (ulong)D_v;

    if (k_begin >= k_end) {
        for (uint dv = lid; dv < D_v; dv += lsize) {
            store_elem(O, o_base + (ulong)dv, dtype_code, 0.0f);
        }
        if (lid == 0u) {
            LSE[bhq_qi] = -INFINITY;
        }
        return;
    }

    __local float red_buf[SDPA_WG];
    for (uint dv_base = 0u; dv_base < D_v; dv_base += lsize) {
        uint dv = dv_base + lid;
        float m_i = -INFINITY;
        float l_i = 0.0f;
        float acc = 0.0f;

        for (uint kj = k_begin; kj < k_end; ++kj) {
            ulong k_base = k_bh + (ulong)kj * (ulong)D;
            float partial = 0.0f;
            for (uint d = lid; d < D; d += lsize) {
                float qv = load_elem(Q, q_base + (ulong)d, dtype_code);
                float kv = load_elem(K, k_base + (ulong)d, dtype_code);
                partial += qv * kv;
            }
            red_buf[lid] = partial;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
                if (lid < s) {
                    red_buf[lid] += red_buf[lid + s];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float score = red_buf[0] * scale;
            barrier(CLK_LOCAL_MEM_FENCE);

            float new_m = (isnan(m_i) || isnan(score)) ? NAN : fmax(m_i, score);
            float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - new_m);
            float w = (new_m == -INFINITY) ? 0.0f : exp(score - new_m);
            l_i = l_i * alpha + w;
            m_i = new_m;

            if (dv < D_v) {
                float vv = load_elem(V, v_bh + (ulong)kj * (ulong)D_v + (ulong)dv, dtype_code);
                acc = acc * alpha + w * vv;
            }
        }

        if (dv < D_v) {
            float val = (l_i > 0.0f || isnan(l_i)) ? (acc / l_i) : 0.0f;
            store_elem(O, o_base + (ulong)dv, dtype_code, val);
        }
        if (dv_base == 0u && lid == 0u) {
            LSE[bhq_qi] = (l_i > 0.0f || isnan(l_i)) ? (m_i + log(l_i)) : -INFINITY;
        }
    }
}
"#
);

const SDPA_BWD_DELTA_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void sdpa_bwd_delta_float(
    const __global uchar* grad_out,
    const __global uchar* out,
    __global float* delta_out,
    const uint go_off,
    const uint o_off,
    const uint total_rows,
    const uint D_v,
    const int dtype_code
) {
    uint row = get_global_id(0);
    if (row >= total_rows) return;
    ulong base = (ulong)row * (ulong)D_v;
    float sum = 0.0f;
    for (uint dv = 0u; dv < D_v; ++dv) {
        float g = load_elem(grad_out, (ulong)go_off + base + (ulong)dv, dtype_code);
        float o = load_elem(out, (ulong)o_off + base + (ulong)dv, dtype_code);
        sum += g * o;
    }
    delta_out[row] = sum;
}
"#
);

const SDPA_BWD_DQ_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define SDPA_WG 64
__kernel void sdpa_bwd_dq_float(
    const __global uchar* grad_out,
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global float* LSE,
    const __global float* delta_buf,
    __global uchar* grad_q,
    const uint go_off,
    const uint q_off,
    const uint k_off,
    const uint v_off,
    const uint lse_off,
    const uint B,
    const uint H_q,
    const uint H_kv,
    const uint T_q,
    const uint T_k,
    const uint D,
    const uint D_v,
    const uint is_causal,
    const uint window_size,
    const float scale,
    const int dtype_code
) {
    ulong bhq_qi = (ulong)get_group_id(0);
    ulong total_rows = (ulong)B * (ulong)H_q * (ulong)T_q;
    if (bhq_qi >= total_rows) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint qi = (uint)(bhq_qi % (ulong)T_q);
    ulong bhq = bhq_qi / (ulong)T_q;
    uint h_q = (uint)(bhq % (ulong)H_q);
    ulong b = bhq / (ulong)H_q;
    uint gqa_group = H_q / H_kv;
    uint h_kv = h_q / gqa_group;

    uint k_begin = (window_size > 0u && qi >= window_size) ? (qi - window_size + 1u) : 0u;
    uint k_end = T_k;
    if (is_causal != 0u && (ulong)qi + 1UL < (ulong)k_end) k_end = qi + 1u;
    if (window_size > 0u && (ulong)qi + (ulong)window_size < (ulong)k_end) k_end = qi + window_size;

    ulong q_base = (ulong)q_off + bhq_qi * (ulong)D;
    ulong go_base = (ulong)go_off + bhq_qi * (ulong)D_v;
    ulong k_bh = (ulong)k_off + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D;
    ulong v_bh = (ulong)v_off + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D_v;
    ulong dq_base = bhq_qi * (ulong)D;

    float lse_i = LSE[(ulong)lse_off + bhq_qi];
    float delta_i = delta_buf[bhq_qi];

    if (k_begin >= k_end || (isinf(lse_i) && lse_i < 0.0f)) {
        for (uint d = lid; d < D; d += lsize) {
            store_elem(grad_q, dq_base + (ulong)d, dtype_code, 0.0f);
        }
        return;
    }

    __local float red_s[SDPA_WG];
    __local float red_dp[SDPA_WG];

    for (uint d_base = 0u; d_base < D; d_base += lsize) {
        uint d_out = d_base + lid;
        float dq_acc = 0.0f;

        for (uint kj = k_begin; kj < k_end; ++kj) {
            ulong k_base = k_bh + (ulong)kj * (ulong)D;
            ulong v_base = v_bh + (ulong)kj * (ulong)D_v;
            float ps = 0.0f;
            for (uint d = lid; d < D; d += lsize) {
                ps += load_elem(Q, q_base + (ulong)d, dtype_code)
                    * load_elem(K, k_base + (ulong)d, dtype_code);
            }
            float pdp = 0.0f;
            for (uint dv = lid; dv < D_v; dv += lsize) {
                pdp += load_elem(grad_out, go_base + (ulong)dv, dtype_code)
                    * load_elem(V, v_base + (ulong)dv, dtype_code);
            }
            red_s[lid] = ps;
            red_dp[lid] = pdp;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
                if (lid < s) {
                    red_s[lid] += red_s[lid + s];
                    red_dp[lid] += red_dp[lid + s];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float score = red_s[0] * scale;
            float dp = red_dp[0];
            barrier(CLK_LOCAL_MEM_FENCE);

            float p = exp(score - lse_i);
            float ds = p * (dp - delta_i);
            if (d_out < D) {
                float kv = load_elem(K, k_base + (ulong)d_out, dtype_code);
                dq_acc += (scale * ds) * kv;
            }
        }
        if (d_out < D) {
            store_elem(grad_q, dq_base + (ulong)d_out, dtype_code, dq_acc);
        }
    }
}
"#
);

/// Zero-atomic FlashAttention-2 dK/dV backward kernel summing across all GQA query heads sharing `h_kv`.
const SDPA_BWD_DKV_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define SDPA_WG 64
__kernel void sdpa_bwd_dkv_float(
    const __global uchar* grad_out,
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global float* LSE,
    const __global float* delta_buf,
    __global uchar* grad_k,
    __global uchar* grad_v,
    const uint go_off,
    const uint q_off,
    const uint k_off,
    const uint v_off,
    const uint lse_off,
    const uint B,
    const uint H_q,
    const uint H_kv,
    const uint T_q,
    const uint T_k,
    const uint D,
    const uint D_v,
    const uint is_causal,
    const uint window_size,
    const float scale,
    const int dtype_code
) {
    ulong bhkv_kj = (ulong)get_group_id(0);
    ulong total_kv = (ulong)B * (ulong)H_kv * (ulong)T_k;
    if (bhkv_kj >= total_kv) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint kj = (uint)(bhkv_kj % (ulong)T_k);
    ulong bhkv = bhkv_kj / (ulong)T_k;
    uint h_kv = (uint)(bhkv % (ulong)H_kv);
    ulong b = bhkv / (ulong)H_kv;
    uint gqa_group = H_q / H_kv;
    uint hq_start = h_kv * gqa_group;

    uint q_begin = 0u;
    if (is_causal != 0u && kj > q_begin) q_begin = kj;
    if (window_size > 0u && kj >= window_size) {
        uint w_lo = kj - window_size + 1u;
        if (w_lo > q_begin) q_begin = w_lo;
    }
    uint q_end = T_q;
    if (window_size > 0u && (ulong)kj + (ulong)window_size < (ulong)q_end) q_end = kj + window_size;

    ulong k_base = (ulong)k_off + bhkv_kj * (ulong)D;
    ulong v_base = (ulong)v_off + bhkv_kj * (ulong)D_v;
    ulong dk_base = bhkv_kj * (ulong)D;
    ulong dv_base = bhkv_kj * (ulong)D_v;

    if (q_begin >= q_end) {
        for (uint d = lid; d < D; d += lsize) {
            store_elem(grad_k, dk_base + (ulong)d, dtype_code, 0.0f);
        }
        for (uint dv = lid; dv < D_v; dv += lsize) {
            store_elem(grad_v, dv_base + (ulong)dv, dtype_code, 0.0f);
        }
        return;
    }

    __local float red_s[SDPA_WG];
    __local float red_dp[SDPA_WG];

    uint max_d = (D > D_v) ? D : D_v;
    for (uint d_base = 0u; d_base < max_d; d_base += lsize) {
        uint d_idx = d_base + lid;
        float dk_acc = 0.0f;
        float dv_acc = 0.0f;

        for (uint gh = 0u; gh < gqa_group; ++gh) {
            uint h_q = hq_start + gh;
            ulong bhq = b * (ulong)H_q + (ulong)h_q;
            for (uint qi = q_begin; qi < q_end; ++qi) {
                ulong bhq_qi = bhq * (ulong)T_q + (ulong)qi;
                float lse_i = LSE[(ulong)lse_off + bhq_qi];
                if (isinf(lse_i) && lse_i < 0.0f) continue;
                float delta_i = delta_buf[bhq_qi];

                ulong q_base = (ulong)q_off + bhq_qi * (ulong)D;
                ulong go_base = (ulong)go_off + bhq_qi * (ulong)D_v;

                float ps = 0.0f;
                for (uint d = lid; d < D; d += lsize) {
                    ps += load_elem(Q, q_base + (ulong)d, dtype_code)
                        * load_elem(K, k_base + (ulong)d, dtype_code);
                }
                float pdp = 0.0f;
                for (uint dv = lid; dv < D_v; dv += lsize) {
                    pdp += load_elem(grad_out, go_base + (ulong)dv, dtype_code)
                        * load_elem(V, v_base + (ulong)dv, dtype_code);
                }
                red_s[lid] = ps;
                red_dp[lid] = pdp;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
                    if (lid < s) {
                        red_s[lid] += red_s[lid + s];
                        red_dp[lid] += red_dp[lid + s];
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                float score = red_s[0] * scale;
                float dp = red_dp[0];
                barrier(CLK_LOCAL_MEM_FENCE);

                float p = exp(score - lse_i);
                float ds = p * (dp - delta_i);
                if (d_idx < D) {
                    float qv = load_elem(Q, q_base + (ulong)d_idx, dtype_code);
                    dk_acc += (scale * ds) * qv;
                }
                if (d_idx < D_v) {
                    float gv = load_elem(grad_out, go_base + (ulong)d_idx, dtype_code);
                    dv_acc += p * gv;
                }
            }
        }

        if (d_idx < D) {
            store_elem(grad_k, dk_base + (ulong)d_idx, dtype_code, dk_acc);
        }
        if (d_idx < D_v) {
            store_elem(grad_v, dv_base + (ulong)d_idx, dtype_code, dv_acc);
        }
    }
}
"#
);

/// Universal native on-device dtype cast kernel covering all non-FP64 pairs among
/// `{F32(0), F16(1), BF16(2), I32(3), I64(4), I8(5), U8(6), Bool(7), F8E4M3Fn(8), F8E5M2(9),
///   I16(10), U16(11), U32(12), U64(13), Complex64(15)}`.
const CAST_ANY_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void store_f32_non_f64(__global uchar* dst, ulong d_idx, int dst_code, float fv) {
    if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
        store_elem(dst, d_idx, dst_code, fv);
    } else if (dst_code == 15) {
        ((__global float*)dst)[d_idx * 2UL] = fv;
        ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
    } else if (dst_code == 3) {
        int iv;
        if (isnan(fv)) iv = 0;
        else if (fv >= 2147483648.0f) iv = 2147483647;
        else if (fv <= -2147483648.0f) iv = (-2147483647 - 1);
        else iv = (int)fv;
        ((__global int*)dst)[d_idx] = iv;
    } else if (dst_code == 4) {
        long lv;
        if (isnan(fv)) lv = 0L;
        else if (fv >= 9223372036854775808.0f) lv = 9223372036854775807L;
        else if (fv <= -9223372036854775808.0f) lv = (-9223372036854775807L - 1L);
        else lv = (long)fv;
        ((__global long*)dst)[d_idx] = lv;
    } else if (dst_code == 5) {
        char cv;
        if (isnan(fv)) cv = (char)0;
        else if (fv >= 127.0f) cv = (char)127;
        else if (fv <= -128.0f) cv = (char)-128;
        else cv = (char)(int)fv;
        ((__global char*)dst)[d_idx] = cv;
    } else if (dst_code == 6) {
        uchar uv;
        if (isnan(fv) || fv <= 0.0f) uv = (uchar)0;
        else if (fv >= 255.0f) uv = (uchar)255;
        else uv = (uchar)(uint)fv;
        dst[d_idx] = uv;
    } else if (dst_code == 7) {
        dst[d_idx] = (fv != 0.0f) ? (uchar)1 : (uchar)0;
    } else if (dst_code == 10) {
        short sv;
        if (isnan(fv)) sv = (short)0;
        else if (fv >= 32767.0f) sv = (short)32767;
        else if (fv <= -32768.0f) sv = (short)-32768;
        else sv = (short)(int)fv;
        ((__global short*)dst)[d_idx] = sv;
    } else if (dst_code == 11) {
        ushort usv;
        if (isnan(fv) || fv <= 0.0f) usv = (ushort)0;
        else if (fv >= 65535.0f) usv = (ushort)65535;
        else usv = (ushort)(uint)fv;
        ((__global ushort*)dst)[d_idx] = usv;
    } else if (dst_code == 12) {
        uint uiv;
        if (isnan(fv) || fv <= 0.0f) uiv = 0u;
        else if (fv >= 4294967296.0f) uiv = 0xFFFFFFFFu;
        else uiv = (uint)fv;
        ((__global uint*)dst)[d_idx] = uiv;
    } else if (dst_code == 13) {
        ulong ulv;
        if (isnan(fv) || fv <= 0.0f) ulv = 0UL;
        else if (fv >= 18446744073709551616.0f) ulv = 0xFFFFFFFFFFFFFFFFUL;
        else ulv = (ulong)fv;
        ((__global ulong*)dst)[d_idx] = ulv;
    }
}

static inline void store_u64_bits_non_f64(__global uchar* dst, ulong d_idx, int dst_code, ulong bits) {
    if (dst_code == 3) ((__global int*)dst)[d_idx] = (int)bits;
    else if (dst_code == 4) ((__global long*)dst)[d_idx] = (long)bits;
    else if (dst_code == 5) ((__global char*)dst)[d_idx] = (char)bits;
    else if (dst_code == 6) dst[d_idx] = (uchar)bits;
    else if (dst_code == 7) dst[d_idx] = (bits != 0UL) ? (uchar)1 : (uchar)0;
    else if (dst_code == 10) ((__global short*)dst)[d_idx] = (short)bits;
    else if (dst_code == 11) ((__global ushort*)dst)[d_idx] = (ushort)bits;
    else if (dst_code == 12) ((__global uint*)dst)[d_idx] = (uint)bits;
    else if (dst_code == 13) ((__global ulong*)dst)[d_idx] = bits;
}

__kernel void cast_any(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint numel,
    const int src_code,
    const int dst_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    ulong s_idx = (ulong)src_off + (ulong)gid;
    ulong d_idx = (ulong)gid;

    if (src_code == 15) {
        float re = ((const __global float*)src)[s_idx * 2UL];
        float im = ((const __global float*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 15) {
            ((__global float*)dst)[d_idx * 2UL] = re;
            ((__global float*)dst)[d_idx * 2UL + 1UL] = im;
        } else if (dst_code == 7) {
            dst[d_idx] = (re != 0.0f || im != 0.0f) ? (uchar)1 : (uchar)0;
        } else {
            store_f32_non_f64(dst, d_idx, dst_code, re);
        }
        return;
    }

    if (src_code <= 2 || src_code == 8 || src_code == 9) {
        float fv = load_elem(src, s_idx, src_code);
        store_f32_non_f64(dst, d_idx, dst_code, fv);
        return;
    }

    if (src_code == 13) {
        ulong uv = ((const __global ulong*)src)[s_idx];
        if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
            store_elem(dst, d_idx, dst_code, (float)uv);
        } else if (dst_code == 15) {
            ((__global float*)dst)[d_idx * 2UL] = (float)uv;
            ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
        } else {
            store_u64_bits_non_f64(dst, d_idx, dst_code, uv);
        }
        return;
    }

    long lv = 0L;
    if (src_code == 3) lv = (long)(((const __global int*)src)[s_idx]);
    else if (src_code == 4) lv = ((const __global long*)src)[s_idx];
    else if (src_code == 5) lv = (long)(((const __global char*)src)[s_idx]);
    else if (src_code == 6) lv = (long)(src[s_idx]);
    else if (src_code == 7) lv = (src[s_idx] != (uchar)0) ? 1L : 0L;
    else if (src_code == 10) lv = (long)(((const __global short*)src)[s_idx]);
    else if (src_code == 11) lv = (long)(((const __global ushort*)src)[s_idx]);
    else if (src_code == 12) lv = (long)(ulong)(((const __global uint*)src)[s_idx]);

    if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
        store_elem(dst, d_idx, dst_code, (float)lv);
    } else if (dst_code == 15) {
        ((__global float*)dst)[d_idx * 2UL] = (float)lv;
        ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
    } else {
        store_u64_bits_non_f64(dst, d_idx, dst_code, (ulong)lv);
    }
}
"#
);

/// Full 17x17 dtype cast kernel with native `cl_khr_fp64` (`double`) support for `F64` / `Complex128`.
const CAST_ALL17_FP64_SRC: &str = concat!(
    "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n",
    dtype_conv_header_str!(),
    r#"
static inline void store_f64_all17(__global uchar* dst, ulong d_idx, int dst_code, double dv) {
    if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
        store_elem(dst, d_idx, dst_code, (float)dv);
    } else if (dst_code == 14) {
        ((__global double*)dst)[d_idx] = dv;
    } else if (dst_code == 15) {
        ((__global float*)dst)[d_idx * 2UL] = (float)dv;
        ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
    } else if (dst_code == 16) {
        ((__global double*)dst)[d_idx * 2UL] = dv;
        ((__global double*)dst)[d_idx * 2UL + 1UL] = 0.0;
    } else if (dst_code == 3) {
        int iv;
        if (isnan(dv)) iv = 0;
        else if (dv >= 2147483647.0) iv = 2147483647;
        else if (dv <= -2147483648.0) iv = (-2147483647 - 1);
        else iv = (int)dv;
        ((__global int*)dst)[d_idx] = iv;
    } else if (dst_code == 4) {
        long lv;
        if (isnan(dv)) lv = 0L;
        else if (dv >= 9223372036854775808.0) lv = 9223372036854775807L;
        else if (dv <= -9223372036854775808.0) lv = (-9223372036854775807L - 1L);
        else lv = (long)dv;
        ((__global long*)dst)[d_idx] = lv;
    } else if (dst_code == 5) {
        char cv;
        if (isnan(dv)) cv = (char)0;
        else if (dv >= 127.0) cv = (char)127;
        else if (dv <= -128.0) cv = (char)-128;
        else cv = (char)(int)dv;
        ((__global char*)dst)[d_idx] = cv;
    } else if (dst_code == 6) {
        uchar uv;
        if (isnan(dv) || dv <= 0.0) uv = (uchar)0;
        else if (dv >= 255.0) uv = (uchar)255;
        else uv = (uchar)(uint)dv;
        dst[d_idx] = uv;
    } else if (dst_code == 7) {
        dst[d_idx] = (dv != 0.0) ? (uchar)1 : (uchar)0;
    } else if (dst_code == 10) {
        short sv;
        if (isnan(dv)) sv = (short)0;
        else if (dv >= 32767.0) sv = (short)32767;
        else if (dv <= -32768.0) sv = (short)-32768;
        else sv = (short)(int)dv;
        ((__global short*)dst)[d_idx] = sv;
    } else if (dst_code == 11) {
        ushort usv;
        if (isnan(dv) || dv <= 0.0) usv = (ushort)0;
        else if (dv >= 65535.0) usv = (ushort)65535;
        else usv = (ushort)(uint)dv;
        ((__global ushort*)dst)[d_idx] = usv;
    } else if (dst_code == 12) {
        uint uiv;
        if (isnan(dv) || dv <= 0.0) uiv = 0u;
        else if (dv >= 4294967295.0) uiv = 0xFFFFFFFFu;
        else uiv = (uint)dv;
        ((__global uint*)dst)[d_idx] = uiv;
    } else if (dst_code == 13) {
        ulong ulv;
        if (isnan(dv) || dv <= 0.0) ulv = 0UL;
        else if (dv >= 18446744073709551616.0) ulv = 0xFFFFFFFFFFFFFFFFUL;
        else ulv = (ulong)dv;
        ((__global ulong*)dst)[d_idx] = ulv;
    }
}

__kernel void cast_all17_fp64(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint numel,
    const int src_code,
    const int dst_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    ulong s_idx = (ulong)src_off + (ulong)gid;
    ulong d_idx = (ulong)gid;

    if (src_code == 16) {
        double re = ((const __global double*)src)[s_idx * 2UL];
        double im = ((const __global double*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 16) {
            ((__global double*)dst)[d_idx * 2UL] = re;
            ((__global double*)dst)[d_idx * 2UL + 1UL] = im;
        } else if (dst_code == 15) {
            ((__global float*)dst)[d_idx * 2UL] = (float)re;
            ((__global float*)dst)[d_idx * 2UL + 1UL] = (float)im;
        } else if (dst_code == 7) {
            dst[d_idx] = (re != 0.0 || im != 0.0) ? (uchar)1 : (uchar)0;
        } else {
            store_f64_all17(dst, d_idx, dst_code, re);
        }
        return;
    }

    if (src_code == 15) {
        float re = ((const __global float*)src)[s_idx * 2UL];
        float im = ((const __global float*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 16) {
            ((__global double*)dst)[d_idx * 2UL] = (double)re;
            ((__global double*)dst)[d_idx * 2UL + 1UL] = (double)im;
        } else if (dst_code == 7) {
            dst[d_idx] = (re != 0.0f || im != 0.0f) ? (uchar)1 : (uchar)0;
        } else {
            store_f64_all17(dst, d_idx, dst_code, (double)re);
        }
        return;
    }

    if (src_code == 14) {
        double dv = ((const __global double*)src)[s_idx];
        store_f64_all17(dst, d_idx, dst_code, dv);
        return;
    }

    if (src_code <= 2 || src_code == 8 || src_code == 9) {
        double dv = (double)load_elem(src, s_idx, src_code);
        store_f64_all17(dst, d_idx, dst_code, dv);
        return;
    }

    if (src_code == 13) {
        ulong uv = ((const __global ulong*)src)[s_idx];
        store_f64_all17(dst, d_idx, dst_code, (double)uv);
        return;
    }

    long lv = 0L;
    if (src_code == 3) lv = (long)(((const __global int*)src)[s_idx]);
    else if (src_code == 4) lv = ((const __global long*)src)[s_idx];
    else if (src_code == 5) lv = (long)(((const __global char*)src)[s_idx]);
    else if (src_code == 6) lv = (long)(src[s_idx]);
    else if (src_code == 7) lv = (src[s_idx] != (uchar)0) ? 1L : 0L;
    else if (src_code == 10) lv = (long)(((const __global short*)src)[s_idx]);
    else if (src_code == 11) lv = (long)(((const __global ushort*)src)[s_idx]);
    else if (src_code == 12) lv = (long)(ulong)(((const __global uint*)src)[s_idx]);
    store_f64_all17(dst, d_idx, dst_code, (double)lv);
}
"#
);

/// Pure-`ulong` IEEE-754 software `F64` / `Complex128` cast kernel for OpenCL devices without `cl_khr_fp64`.
const CAST_ALL17_SOFT_F64_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline ulong fire_f32_to_f64_bits(float v) {
    uint u = as_uint(v);
    ulong sign = ((ulong)(u & 0x80000000u)) << 32UL;
    uint exp = (u >> 23u) & 0xFFu;
    uint frac = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (frac == 0u) return sign | 0x7FF0000000000000UL;
        return sign | 0x7FF8000000000000UL | (((ulong)frac) << 29UL);
    }
    if (exp == 0u) {
        if (frac == 0u) return sign;
        uint m = frac;
        int e = -126;
        while ((m & 0x00800000u) == 0u) {
            m <<= 1u;
            e -= 1;
        }
        m &= 0x007FFFFFu;
        return sign | (((ulong)(uint)(e + 1023)) << 52UL) | (((ulong)m) << 29UL);
    }
    return sign | (((ulong)(exp + 896u)) << 52UL) | (((ulong)frac) << 29UL);
}

static inline float fire_f64_bits_to_f32(ulong b) {
    uint sign = (uint)((b >> 32UL) & 0x80000000UL);
    int exp = (int)((b >> 52UL) & 0x7FFUL);
    ulong frac = b & 0x000FFFFFFFFFFFFFUL;
    if (exp == 0x7FF) {
        if (frac == 0UL) return as_float(sign | 0x7F800000u);
        return as_float(sign | 0x7FC00000u | (uint)(frac >> 29UL));
    }
    if (exp == 0) return as_float(sign);
    int new_exp = exp - 1023 + 127;
    if (new_exp >= 255) return as_float(sign | 0x7F800000u);
    if (new_exp <= 0) {
        if (new_exp < -23) return as_float(sign);
        uint drop = 29u + (uint)(1 - new_exp);
        ulong full = frac | 0x0010000000000000UL;
        ulong kept = full >> (ulong)drop;
        ulong half_bit = 1UL << (ulong)(drop - 1u);
        ulong rem = full & ((1UL << (ulong)drop) - 1UL);
        if (rem > half_bit || (rem == half_bit && (kept & 1UL) != 0UL)) kept += 1UL;
        return as_float(sign | (uint)kept);
    }
    uint mant = (uint)(frac >> 29UL);
    ulong rem = frac & 0x1FFFFFFFUL;
    ulong half_bit = 0x10000000UL;
    if (rem > half_bit || (rem == half_bit && (mant & 1u) != 0u)) {
        mant += 1u;
        if ((mant & 0x00800000u) != 0u) {
            mant = 0u;
            new_exp += 1;
            if (new_exp >= 255) return as_float(sign | 0x7F800000u);
        }
    }
    return as_float(sign | (((uint)new_exp) << 23u) | mant);
}

static inline ulong fire_u64_to_f64_bits(ulong v) {
    if (v == 0UL) return 0UL;
    int bit = 63 - (int)clz(v);
    ulong exp = (ulong)(1023 + bit);
    ulong kept;
    if (bit <= 52) {
        kept = v << (ulong)(52 - bit);
    } else {
        uint drop = (uint)(bit - 52);
        kept = v >> (ulong)drop;
        ulong half_bit = 1UL << (ulong)(drop - 1u);
        ulong rem = v & ((1UL << (ulong)drop) - 1UL);
        if (rem > half_bit || (rem == half_bit && (kept & 1UL) != 0UL)) {
            kept += 1UL;
            if ((kept & 0x0020000000000000UL) != 0UL) {
                kept >>= 1UL;
                exp += 1UL;
            }
        }
    }
    return (exp << 52UL) | (kept & 0x000FFFFFFFFFFFFFUL);
}

static inline ulong fire_i64_to_f64_bits(long v) {
    if (v < 0L) {
        return 0x8000000000000000UL | fire_u64_to_f64_bits(0UL - (ulong)v);
    }
    return fire_u64_to_f64_bits((ulong)v);
}

static inline long fire_f64_bits_to_i64(ulong b) {
    int neg = ((b >> 63UL) != 0UL) ? 1 : 0;
    int exp = (int)((b >> 52UL) & 0x7FFUL);
    ulong frac = b & 0x000FFFFFFFFFFFFFUL;
    if (exp == 0x7FF && frac != 0UL) return 0L;
    int e = exp - 1023;
    if (e < 0) return 0L;
    if (e >= 63) return (neg != 0) ? (-9223372036854775807L - 1L) : 9223372036854775807L;
    ulong sig = 0x0010000000000000UL | frac;
    ulong mag = (e >= 52) ? (sig << (ulong)(e - 52)) : (sig >> (ulong)(52 - e));
    return (neg != 0) ? (long)(0UL - mag) : (long)mag;
}

static inline ulong fire_f64_bits_to_u64(ulong b) {
    int neg = ((b >> 63UL) != 0UL) ? 1 : 0;
    int exp = (int)((b >> 52UL) & 0x7FFUL);
    ulong frac = b & 0x000FFFFFFFFFFFFFUL;
    if ((exp == 0x7FF && frac != 0UL) || neg != 0) return 0UL;
    int e = exp - 1023;
    if (e < 0) return 0UL;
    if (e >= 64) return 0xFFFFFFFFFFFFFFFFUL;
    ulong sig = 0x0010000000000000UL | frac;
    return (e >= 52) ? (sig << (ulong)(e - 52)) : (sig >> (ulong)(52 - e));
}

static inline void store_f64_bits_all17(__global uchar* dst, ulong d_idx, int dst_code, ulong fb) {
    if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
        store_elem(dst, d_idx, dst_code, fire_f64_bits_to_f32(fb));
    } else if (dst_code == 14) {
        ((__global ulong*)dst)[d_idx] = fb;
    } else if (dst_code == 15) {
        ((__global float*)dst)[d_idx * 2UL] = fire_f64_bits_to_f32(fb);
        ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
    } else if (dst_code == 16) {
        ((__global ulong*)dst)[d_idx * 2UL] = fb;
        ((__global ulong*)dst)[d_idx * 2UL + 1UL] = 0UL;
    } else if (dst_code == 7) {
        dst[d_idx] = ((fb & 0x7FFFFFFFFFFFFFFFUL) != 0UL) ? (uchar)1 : (uchar)0;
    } else if (dst_code == 13) {
        ((__global ulong*)dst)[d_idx] = fire_f64_bits_to_u64(fb);
    } else if (dst_code == 12) {
        ulong uv = fire_f64_bits_to_u64(fb);
        ((__global uint*)dst)[d_idx] = (uv > 0xFFFFFFFFUL) ? 0xFFFFFFFFu : (uint)uv;
    } else if (dst_code == 11) {
        ulong uv = fire_f64_bits_to_u64(fb);
        ((__global ushort*)dst)[d_idx] = (uv > 65535UL) ? (ushort)65535 : (ushort)uv;
    } else if (dst_code == 6) {
        ulong uv = fire_f64_bits_to_u64(fb);
        dst[d_idx] = (uv > 255UL) ? (uchar)255 : (uchar)uv;
    } else {
        long lv = fire_f64_bits_to_i64(fb);
        if (dst_code == 4) ((__global long*)dst)[d_idx] = lv;
        else if (dst_code == 3) {
            if (lv > 2147483647L) lv = 2147483647L;
            else if (lv < -2147483648L) lv = -2147483648L;
            ((__global int*)dst)[d_idx] = (int)lv;
        } else if (dst_code == 10) {
            if (lv > 32767L) lv = 32767L;
            else if (lv < -32768L) lv = -32768L;
            ((__global short*)dst)[d_idx] = (short)lv;
        } else if (dst_code == 5) {
            if (lv > 127L) lv = 127L;
            else if (lv < -128L) lv = -128L;
            ((__global char*)dst)[d_idx] = (char)lv;
        }
    }
}

__kernel void cast_all17_soft_f64(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint numel,
    const int src_code,
    const int dst_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    ulong s_idx = (ulong)src_off + (ulong)gid;
    ulong d_idx = (ulong)gid;

    if (src_code == 16) {
        ulong re = ((const __global ulong*)src)[s_idx * 2UL];
        ulong im = ((const __global ulong*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 16) {
            ((__global ulong*)dst)[d_idx * 2UL] = re;
            ((__global ulong*)dst)[d_idx * 2UL + 1UL] = im;
        } else if (dst_code == 15) {
            ((__global float*)dst)[d_idx * 2UL] = fire_f64_bits_to_f32(re);
            ((__global float*)dst)[d_idx * 2UL + 1UL] = fire_f64_bits_to_f32(im);
        } else if (dst_code == 7) {
            int nz = ((re & 0x7FFFFFFFFFFFFFFFUL) != 0UL) || ((im & 0x7FFFFFFFFFFFFFFFUL) != 0UL);
            dst[d_idx] = nz ? (uchar)1 : (uchar)0;
        } else {
            store_f64_bits_all17(dst, d_idx, dst_code, re);
        }
        return;
    }

    if (src_code == 15) {
        float re = ((const __global float*)src)[s_idx * 2UL];
        float im = ((const __global float*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 16) {
            ((__global ulong*)dst)[d_idx * 2UL] = fire_f32_to_f64_bits(re);
            ((__global ulong*)dst)[d_idx * 2UL + 1UL] = fire_f32_to_f64_bits(im);
        } else if (dst_code == 7) {
            dst[d_idx] = (re != 0.0f || im != 0.0f) ? (uchar)1 : (uchar)0;
        } else {
            store_f64_bits_all17(dst, d_idx, dst_code, fire_f32_to_f64_bits(re));
        }
        return;
    }

    if (src_code == 14) {
        ulong fb = ((const __global ulong*)src)[s_idx];
        store_f64_bits_all17(dst, d_idx, dst_code, fb);
        return;
    }

    if (src_code <= 2 || src_code == 8 || src_code == 9) {
        ulong fb = fire_f32_to_f64_bits(load_elem(src, s_idx, src_code));
        store_f64_bits_all17(dst, d_idx, dst_code, fb);
        return;
    }

    if (src_code == 13) {
        ulong uv = ((const __global ulong*)src)[s_idx];
        store_f64_bits_all17(dst, d_idx, dst_code, fire_u64_to_f64_bits(uv));
        return;
    }

    long lv = 0L;
    if (src_code == 3) lv = (long)(((const __global int*)src)[s_idx]);
    else if (src_code == 4) lv = ((const __global long*)src)[s_idx];
    else if (src_code == 5) lv = (long)(((const __global char*)src)[s_idx]);
    else if (src_code == 6) lv = (long)(src[s_idx]);
    else if (src_code == 7) lv = (src[s_idx] != (uchar)0) ? 1L : 0L;
    else if (src_code == 10) lv = (long)(((const __global short*)src)[s_idx]);
    else if (src_code == 11) lv = (long)(((const __global ushort*)src)[s_idx]);
    else if (src_code == 12) lv = (long)(ulong)(((const __global uint*)src)[s_idx]);
    store_f64_bits_all17(dst, d_idx, dst_code, fire_i64_to_f64_bits(lv));
}
"#
);

const COUNT_VALID_TARGETS_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define CNT_WG 64
__kernel void count_valid_targets(
    const __global uchar* targets,
    volatile __global uint* count_out,
    const uint t_off,
    const uint numel,
    const long ignore_index,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    ulong stride = (ulong)get_global_size(0);
    __local uint l_cnt[CNT_WG];

    uint acc = 0u;
    for (ulong i = gid; i < (ulong)numel; i += stride) {
        long t = load_index(targets, (ulong)t_off + i, is_i64);
        if (t != ignore_index) {
            acc += 1u;
        }
    }
    l_cnt[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            l_cnt[lid] += l_cnt[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u && l_cnt[0] != 0u) {
        atomic_add(count_out, l_cnt[0]);
    }
}
"#
);

const CLAMP_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void clamp_bwd_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* out,
    const uint go_off,
    const uint x_off,
    const uint numel,
    const uint has_min,
    const float min_val,
    const uint has_max,
    const float max_val,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float xv = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    float gv = load_elem(grad_out, (ulong)go_off + (ulong)gid, dtype_code);
    int keep = 1;
    if (has_min != 0u) {
        keep = keep && (xv > min_val);
    }
    if (has_max != 0u) {
        keep = keep && (xv < max_val);
    }
    store_elem(out, (ulong)gid, dtype_code, (keep != 0) ? gv : 0.0f);
}
"#
);

const UNARY_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unary_bwd_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* out,
    const uint go_off,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float xv = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    float gv = load_elem(grad_out, (ulong)go_off + (ulong)gid, dtype_code);
    float res;
    if (op_code == 0u) {
        res = (xv <= 0.0f) ? 0.0f : gv;
    } else if (op_code == 1u) {
        if (isnan(xv)) {
            res = NAN;
        } else if (xv > 0.0f) {
            res = gv;
        } else if (xv < 0.0f) {
            res = -gv;
        } else {
            res = 0.0f;
        }
    } else {
        float cdf = 0.5f * (1.0f + erf(xv * 0.7071067811865475f));
        float x_pdf = isinf(xv) ? 0.0f : (xv * 0.3989422804014327f * exp(-0.5f * xv * xv));
        res = gv * (cdf + x_pdf);
    }
    store_elem(out, (ulong)gid, dtype_code, res);
}
"#
);

const STRIDED_FILL_BYTES_SRC: &str = r#"
__kernel void strided_fill_bytes(
    __global uchar* dst,
    const uint numel,
    const uint rank,
    const uint elem_bytes,
    const uint dst_offset,
    const long raw_bits,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong elem_off = (ulong)dst_offset;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint st[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        elem_off += (ulong)coord * (ulong)st[d];
    }
    ulong bits = as_ulong(raw_bits);
    if (elem_bytes == 1u) {
        dst[elem_off] = (uchar)(bits & 0xFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[elem_off] = (ushort)(bits & 0xFFFFUL);
    } else if (elem_bytes == 4u) {
        ((__global uint*)dst)[elem_off] = (uint)(bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[elem_off] = bits;
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[elem_off * 2UL] = bits;
        ((__global ulong*)dst)[elem_off * 2UL + 1UL] = 0UL;
    }
}
"#;

const STRIDED_FILL_BYTES_ND_SRC: &str = r#"
__kernel void strided_fill_bytes_nd(
    __global uchar* dst,
    const __global uint* meta,
    const uint numel,
    const uint rank,
    const uint elem_bytes,
    const uint dst_offset,
    const long raw_bits
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong elem_off = (ulong)dst_offset;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = meta[d];
        uint coord = rem % sz;
        rem /= sz;
        elem_off += (ulong)coord * (ulong)meta[rank + (uint)d];
    }
    ulong bits = as_ulong(raw_bits);
    if (elem_bytes == 1u) {
        dst[elem_off] = (uchar)(bits & 0xFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[elem_off] = (ushort)(bits & 0xFFFFUL);
    } else if (elem_bytes == 4u) {
        ((__global uint*)dst)[elem_off] = (uint)(bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[elem_off] = bits;
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[elem_off * 2UL] = bits;
        ((__global ulong*)dst)[elem_off * 2UL + 1UL] = 0UL;
    }
}
"#;

const AXPY_STRIDED_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void axpy_strided_float(
    __global uchar* dst,
    const __global uchar* rhs,
    const uint numel,
    const uint rank,
    const uint dst_off,
    const uint rhs_off,
    const float alpha,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint ds0, const uint ds1, const uint ds2, const uint ds3,
    const uint ds4, const uint ds5, const uint ds6, const uint ds7,
    const uint rs0, const uint rs1, const uint rs2, const uint rs3,
    const uint rs4, const uint rs5, const uint rs6, const uint rs7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong d_pos = (ulong)dst_off;
    ulong r_pos = (ulong)rhs_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint dst_st[8] = { ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7 };
    uint rhs_st[8] = { rs0, rs1, rs2, rs3, rs4, rs5, rs6, rs7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        d_pos += (ulong)coord * (ulong)dst_st[d];
        r_pos += (ulong)coord * (ulong)rhs_st[d];
    }
    float dv = load_elem(dst, d_pos, dtype_code);
    float rv = load_elem(rhs, r_pos, dtype_code);
    store_elem(dst, d_pos, dtype_code, dv + alpha * rv);
}
"#
);

const AXPY_STRIDED_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void axpy_strided_nd_float(
    __global uchar* dst,
    const __global uchar* rhs,
    const __global uint* meta,
    const uint numel,
    const uint rank,
    const uint dst_off,
    const uint rhs_off,
    const float alpha,
    const int dtype_code
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong d_pos = (ulong)dst_off;
    ulong r_pos = (ulong)rhs_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = meta[d];
        uint coord = rem % sz;
        rem /= sz;
        d_pos += (ulong)coord * (ulong)meta[rank + (uint)d];
        r_pos += (ulong)coord * (ulong)meta[2u * rank + (uint)d];
    }
    float dv = load_elem(dst, d_pos, dtype_code);
    float rv = load_elem(rhs, r_pos, dtype_code);
    store_elem(dst, d_pos, dtype_code, dv + alpha * rv);
}
"#
);

const UNSCALE_CHECK_INF_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unscale_check_inf_float(
    __global uchar* grad,
    volatile __global uint* found_inf,
    const uint numel,
    const uint rank,
    const uint grad_off,
    const float inv_scale,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong pos = (ulong)grad_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint st[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        pos += (ulong)coord * (ulong)st[d];
    }
    float v = load_elem(grad, pos, dtype_code) * inv_scale;
    int bad = !isfinite(v);
    if (dtype_code == 0) {
        ((__global float*)grad)[pos] = v;
    } else if (dtype_code == 1) {
        ushort bits = fire_f32_to_f16(v);
        ((__global ushort*)grad)[pos] = bits;
        if (!isfinite(fire_f16_to_f32(bits))) bad = 1;
    } else {
        ushort bits = fire_f32_to_bf16(v);
        ((__global ushort*)grad)[pos] = bits;
        if (!isfinite(fire_bf16_to_f32(bits))) bad = 1;
    }
    if (bad != 0) {
        atomic_xchg(found_inf, 1u);
    }
}
"#
);

const UNSCALE_CHECK_INF_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unscale_check_inf_nd_float(
    __global uchar* grad,
    volatile __global uint* found_inf,
    const __global uint* meta,
    const uint numel,
    const uint rank,
    const uint grad_off,
    const float inv_scale,
    const int dtype_code
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong pos = (ulong)grad_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = meta[d];
        uint coord = rem % sz;
        rem /= sz;
        pos += (ulong)coord * (ulong)meta[rank + (uint)d];
    }
    float v = load_elem(grad, pos, dtype_code) * inv_scale;
    int bad = !isfinite(v);
    if (dtype_code == 0) {
        ((__global float*)grad)[pos] = v;
    } else if (dtype_code == 1) {
        ushort bits = fire_f32_to_f16(v);
        ((__global ushort*)grad)[pos] = bits;
        if (!isfinite(fire_f16_to_f32(bits))) bad = 1;
    } else {
        ushort bits = fire_f32_to_bf16(v);
        ((__global ushort*)grad)[pos] = bits;
        if (!isfinite(fire_bf16_to_f32(bits))) bad = 1;
    }
    if (bad != 0) {
        atomic_xchg(found_inf, 1u);
    }
}
"#
);

const COMPARE_IGPU_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline long load_int_any(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code == 3) return (long)(((const __global int*)buf)[idx]);
    if (dtype_code == 4) return ((const __global long*)buf)[idx];
    if (dtype_code == 5) return (long)(((const __global char*)buf)[idx]);
    if (dtype_code == 6) return (long)(buf[idx]);
    if (dtype_code == 10) return (long)(((const __global short*)buf)[idx]);
    if (dtype_code == 11) return (long)(((const __global ushort*)buf)[idx]);
    if (dtype_code == 12) return (long)(ulong)(((const __global uint*)buf)[idx]);
    return (buf[idx] != (uchar)0) ? 1L : 0L;
}

static inline int f64_bits_is_nan(ulong b) {
    return ((b & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) ? 1 : 0;
}

static inline long f64_bits_to_ordered(ulong b) {
    ulong mag = b & 0x7FFFFFFFFFFFFFFFUL;
    if (mag == 0UL) return 0L;
    return ((b >> 63UL) != 0UL) ? -(long)mag : (long)mag;
}

static inline int f64_bits_eq(ulong a, ulong b) {
    if (f64_bits_is_nan(a) || f64_bits_is_nan(b)) return 0;
    return (f64_bits_to_ordered(a) == f64_bits_to_ordered(b)) ? 1 : 0;
}

__kernel void compare_any(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint has_b,
    const float scalar_f32,
    const long scalar_i64_floor,
    const uint scalar_mode,
    const uint op_code,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong a_pos = (ulong)a_off;
    ulong b_pos = (ulong)b_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint a_st[8] = { as0, as1, as2, as3, as4, as5, as6, as7 };
    uint b_st[8] = { bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        a_pos += (ulong)coord * (ulong)a_st[d];
        b_pos += (ulong)coord * (ulong)b_st[d];
    }

    int res = 0;
    if (dtype_code <= 2 || dtype_code == 8 || dtype_code == 9) {
        float av = load_elem(a, a_pos, dtype_code);
        float bv = (has_b != 0u) ? load_elem(b, b_pos, dtype_code) : scalar_f32;
        if (op_code == 0u) res = (av == bv);
        else if (op_code == 1u) res = (av != bv);
        else if (op_code == 2u) res = (av < bv);
        else if (op_code == 3u) res = (av <= bv);
        else if (op_code == 4u) res = (av > bv);
        else res = (av >= bv);
    } else if (dtype_code == 14) {
        ulong ab = ((const __global ulong*)a)[a_pos];
        ulong bb = (has_b != 0u) ? ((const __global ulong*)b)[b_pos] : as_ulong(scalar_i64_floor);
        if (f64_bits_is_nan(ab) || f64_bits_is_nan(bb)) {
            res = (op_code == 1u);
        } else {
            long ao = f64_bits_to_ordered(ab);
            long bo = f64_bits_to_ordered(bb);
            if (op_code == 0u) res = (ao == bo);
            else if (op_code == 1u) res = (ao != bo);
            else if (op_code == 2u) res = (ao < bo);
            else if (op_code == 3u) res = (ao <= bo);
            else if (op_code == 4u) res = (ao > bo);
            else res = (ao >= bo);
        }
    } else if (dtype_code == 15) {
        float ar = ((const __global float*)a)[a_pos * 2UL];
        float ai = ((const __global float*)a)[a_pos * 2UL + 1UL];
        float br = (has_b != 0u) ? ((const __global float*)b)[b_pos * 2UL] : scalar_f32;
        float bi = (has_b != 0u) ? ((const __global float*)b)[b_pos * 2UL + 1UL] : 0.0f;
        int eq = (ar == br && ai == bi) ? 1 : 0;
        res = (op_code == 0u) ? eq : (1 - eq);
    } else if (dtype_code == 16) {
        ulong ar = ((const __global ulong*)a)[a_pos * 2UL];
        ulong ai = ((const __global ulong*)a)[a_pos * 2UL + 1UL];
        ulong br = (has_b != 0u) ? ((const __global ulong*)b)[b_pos * 2UL] : as_ulong(scalar_i64_floor);
        ulong bi = (has_b != 0u) ? ((const __global ulong*)b)[b_pos * 2UL + 1UL] : 0UL;
        int eq = (f64_bits_eq(ar, br) && f64_bits_eq(ai, bi)) ? 1 : 0;
        res = (op_code == 0u) ? eq : (1 - eq);
    } else if (dtype_code == 13) {
        ulong av = ((const __global ulong*)a)[a_pos];
        if (has_b != 0u) {
            ulong bv = ((const __global ulong*)b)[b_pos];
            if (op_code == 0u) res = (av == bv);
            else if (op_code == 1u) res = (av != bv);
            else if (op_code == 2u) res = (av < bv);
            else if (op_code == 3u) res = (av <= bv);
            else if (op_code == 4u) res = (av > bv);
            else res = (av >= bv);
        } else if (scalar_mode == 3u) {
            res = (op_code == 1u);
        } else if (scalar_mode == 4u) {
            res = (op_code == 1u || op_code == 4u || op_code == 5u);
        } else if (scalar_mode == 5u) {
            res = (op_code == 1u || op_code == 2u || op_code == 3u);
        } else {
            ulong sv = as_ulong(scalar_i64_floor);
            int frac = (scalar_mode == 1u);
            if (op_code == 0u) res = (!frac && av == sv);
            else if (op_code == 1u) res = (frac || av != sv);
            else if (op_code == 2u) res = (av < sv || (frac && av == sv));
            else if (op_code == 3u) res = (av <= sv);
            else if (op_code == 4u) res = (av > sv);
            else res = (av > sv || (!frac && av == sv));
        }
    } else {
        long av = load_int_any(a, a_pos, dtype_code);
        if (has_b != 0u) {
            long bv = load_int_any(b, b_pos, dtype_code);
            if (op_code == 0u) res = (av == bv);
            else if (op_code == 1u) res = (av != bv);
            else if (op_code == 2u) res = (av < bv);
            else if (op_code == 3u) res = (av <= bv);
            else if (op_code == 4u) res = (av > bv);
            else res = (av >= bv);
        } else if (scalar_mode == 3u) {
            // NaN scalar
            res = (op_code == 1u);
        } else if (scalar_mode == 4u) {
            // scalar < i64::MIN => av > scalar
            res = (op_code == 1u || op_code == 4u || op_code == 5u);
        } else if (scalar_mode == 5u) {
            // scalar >= 2^63 => av < scalar
            res = (op_code == 1u || op_code == 2u || op_code == 3u);
        } else {
            // scalar_mode: 0 = exact integer (scalar == floor), 1 = fractional (floor < scalar < floor + 1)
            int frac = (scalar_mode == 1u);
            if (op_code == 0u) res = (!frac && av == scalar_i64_floor);
            else if (op_code == 1u) res = (frac || av != scalar_i64_floor);
            else if (op_code == 2u) res = (av < scalar_i64_floor || (frac && av == scalar_i64_floor));
            else if (op_code == 3u) res = (av <= scalar_i64_floor);
            else if (op_code == 4u) res = (av > scalar_i64_floor);
            else res = (av > scalar_i64_floor || (!frac && av == scalar_i64_floor));
        }
    }
    out[flat] = (res != 0) ? (uchar)1 : (uchar)0;
}
"#
);

const WHERE_IGPU_SRC: &str = r#"
__kernel void where_bytes(
    const __global uchar* cond,
    const __global uchar* x,
    const __global uchar* y,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint elem_bytes,
    const uint c_off,
    const uint x_off,
    const uint y_off,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint cs0, const uint cs1, const uint cs2, const uint cs3,
    const uint cs4, const uint cs5, const uint cs6, const uint cs7,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3,
    const uint xs4, const uint xs5, const uint xs6, const uint xs7,
    const uint ys0, const uint ys1, const uint ys2, const uint ys3,
    const uint ys4, const uint ys5, const uint ys6, const uint ys7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong c_pos = (ulong)c_off;
    ulong x_pos = (ulong)x_off;
    ulong y_pos = (ulong)y_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint c_st[8] = { cs0, cs1, cs2, cs3, cs4, cs5, cs6, cs7 };
    uint x_st[8] = { xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7 };
    uint y_st[8] = { ys0, ys1, ys2, ys3, ys4, ys5, ys6, ys7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        c_pos += (ulong)coord * (ulong)c_st[d];
        x_pos += (ulong)coord * (ulong)x_st[d];
        y_pos += (ulong)coord * (ulong)y_st[d];
    }
    int take_x = (cond[c_pos] != (uchar)0);
    ulong src_pos = take_x ? x_pos : y_pos;
    const __global uchar* src = take_x ? x : y;
    ulong d_base = (ulong)flat * (ulong)elem_bytes;
    ulong s_base = src_pos * (ulong)elem_bytes;
    for (uint b = 0u; b < elem_bytes; ++b) {
        out[d_base + (ulong)b] = src[s_base + (ulong)b];
    }
}
"#;

const LOGICAL_IGPU_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline int load_truthy_any(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code <= 2 || dtype_code == 8 || dtype_code == 9) {
        return (load_elem(buf, idx, dtype_code) != 0.0f) ? 1 : 0;
    } else if (dtype_code == 3 || dtype_code == 12) {
        return (((const __global uint*)buf)[idx] != 0u) ? 1 : 0;
    } else if (dtype_code == 4 || dtype_code == 13) {
        return (((const __global ulong*)buf)[idx] != 0UL) ? 1 : 0;
    } else if (dtype_code == 10 || dtype_code == 11) {
        return (((const __global ushort*)buf)[idx] != (ushort)0) ? 1 : 0;
    } else if (dtype_code == 14) {
        return ((((const __global ulong*)buf)[idx] & 0x7FFFFFFFFFFFFFFFUL) != 0UL) ? 1 : 0;
    } else if (dtype_code == 15) {
        uint re = ((const __global uint*)buf)[idx * 2UL] & 0x7FFFFFFFu;
        uint im = ((const __global uint*)buf)[idx * 2UL + 1UL] & 0x7FFFFFFFu;
        return (re != 0u || im != 0u) ? 1 : 0;
    } else if (dtype_code == 16) {
        ulong re = ((const __global ulong*)buf)[idx * 2UL] & 0x7FFFFFFFFFFFFFFFUL;
        ulong im = ((const __global ulong*)buf)[idx * 2UL + 1UL] & 0x7FFFFFFFFFFFFFFFUL;
        return (re != 0UL || im != 0UL) ? 1 : 0;
    } else {
        return (buf[idx] != (uchar)0) ? 1 : 0;
    }
}

__kernel void logical_any(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int a_code,
    const int b_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong a_pos = (ulong)a_off;
    ulong b_pos = (ulong)b_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint a_st[8] = { as0, as1, as2, as3, as4, as5, as6, as7 };
    uint b_st[8] = { bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        a_pos += (ulong)coord * (ulong)a_st[d];
        b_pos += (ulong)coord * (ulong)b_st[d];
    }
    int ta = load_truthy_any(a, a_pos, a_code);
    int res;
    if (op_code == 2u) {
        res = (ta == 0) ? 1 : 0;
    } else {
        int tb = load_truthy_any(b, b_pos, b_code);
        res = (op_code == 0u) ? ((ta != 0 && tb != 0) ? 1 : 0) : ((ta != 0 || tb != 0) ? 1 : 0);
    }
    out[flat] = (uchar)res;
}

__kernel void any_all_dim_any(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint is_all,
    const int dtype_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    if (is_all != 0u) {
        uchar acc = (uchar)1;
        for (uint k = 0u; k < reduce_len; ++k) {
            if (load_truthy_any(x, base + (ulong)k * (ulong)inner, dtype_code) == 0) {
                acc = (uchar)0;
                break;
            }
        }
        out[idx] = acc;
    } else {
        uchar acc = (uchar)0;
        for (uint k = 0u; k < reduce_len; ++k) {
            if (load_truthy_any(x, base + (ulong)k * (ulong)inner, dtype_code) != 0) {
                acc = (uchar)1;
                break;
            }
        }
        out[idx] = acc;
    }
}
"#
);

const GATHER_SELECT_TRI_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void gather_bytes_nd(
    const __global uchar* src,
    const __global uchar* idx_buf,
    __global uchar* dst,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint src_off,
    const uint idx_off,
    const uint numel,
    const uint rank,
    const uint dim,
    const uint axis_len,
    const uint elem_bytes,
    const int idx_is_i64
) {
    ulong flat = (ulong)get_global_id(0);
    if (flat >= (ulong)numel) return;
    long raw_idx = load_index(idx_buf, (ulong)idx_off + flat, idx_is_i64);
    if (raw_idx < 0L || (ulong)raw_idx >= (ulong)axis_len) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = flat;
    ulong s_pos = (ulong)src_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        ulong sz = (ulong)meta[d];
        ulong coord = rem % sz;
        rem /= sz;
        ulong use_coord = ((uint)d == dim) ? (ulong)raw_idx : coord;
        s_pos += use_coord * (ulong)meta[rank + (uint)d];
    }
    ulong d_base = flat * (ulong)elem_bytes;
    ulong s_base = s_pos * (ulong)elem_bytes;
    for (uint b = 0u; b < elem_bytes; ++b) {
        dst[d_base + (ulong)b] = src[s_base + (ulong)b];
    }
}

__kernel void index_select_bytes(
    const __global uchar* src,
    const __global uchar* idx_buf,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint src_off,
    const uint idx_off,
    const uint outer,
    const uint src_dim,
    const uint out_dim,
    const uint inner,
    const uint elem_bytes,
    const int idx_is_i64
) {
    ulong flat = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)out_dim * (ulong)inner;
    if (flat >= total) return;
    ulong j = flat % (ulong)inner;
    ulong tmp = flat / (ulong)inner;
    ulong k = tmp % (ulong)out_dim;
    ulong o = tmp / (ulong)out_dim;
    long raw_idx = load_index(idx_buf, (ulong)idx_off + k, idx_is_i64);
    if (raw_idx < 0L || (ulong)raw_idx >= (ulong)src_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong s_pos = (ulong)src_off + (o * (ulong)src_dim + (ulong)raw_idx) * (ulong)inner + j;
    ulong d_base = flat * (ulong)elem_bytes;
    ulong s_base = s_pos * (ulong)elem_bytes;
    for (uint b = 0u; b < elem_bytes; ++b) {
        dst[d_base + (ulong)b] = src[s_base + (ulong)b];
    }
}

__kernel void tril_triu_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint batch,
    const uint rows,
    const uint cols,
    const long diagonal,
    const uint is_upper,
    const uint elem_bytes
) {
    ulong flat = (ulong)get_global_id(0);
    ulong total = (ulong)batch * (ulong)rows * (ulong)cols;
    if (flat >= total) return;
    ulong c = flat % (ulong)cols;
    ulong tmp = flat / (ulong)cols;
    ulong r = tmp % (ulong)rows;
    long diff = (long)c - (long)r;
    int keep = (is_upper != 0u) ? (diff >= diagonal) : (diff <= diagonal);
    ulong d_base = flat * (ulong)elem_bytes;
    if (keep != 0) {
        ulong s_base = ((ulong)src_off + flat) * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_base + (ulong)b] = src[s_base + (ulong)b];
        }
    } else {
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_base + (ulong)b] = (uchar)0;
        }
    }
}
"#
);

const SORT_TOPK_UNIQUE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline int sort_elem_is_nan(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code <= 2 || dtype_code == 8 || dtype_code == 9) {
        return isnan(load_elem(buf, idx, dtype_code)) ? 1 : 0;
    }
    if (dtype_code == 14) {
        ulong b = ((const __global ulong*)buf)[idx];
        return ((b & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) ? 1 : 0;
    }
    return 0;
}

static inline ulong load_sort_key(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code <= 2 || dtype_code == 8 || dtype_code == 9) {
        float fv = load_elem(buf, idx, dtype_code);
        if (isnan(fv)) return 0xFFFFFFFFFFFFFFFFUL;
        if (fv == 0.0f) return 0x8000000000000000UL;
        uint u = as_uint(fv);
        uint ord = ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
        return ((ulong)ord) << 32UL;
    }
    if (dtype_code == 14) {
        ulong b = ((const __global ulong*)buf)[idx];
        if ((b & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) return 0xFFFFFFFFFFFFFFFFUL;
        if ((b & 0x7FFFFFFFFFFFFFFFUL) == 0UL) return 0x8000000000000000UL;
        return ((b & 0x8000000000000000UL) != 0UL) ? ~b : (b | 0x8000000000000000UL);
    }
    if (dtype_code == 6 || dtype_code == 7) return (ulong)(buf[idx]);
    if (dtype_code == 11) return (ulong)(((const __global ushort*)buf)[idx]);
    if (dtype_code == 12) return (ulong)(((const __global uint*)buf)[idx]);
    if (dtype_code == 13) return ((const __global ulong*)buf)[idx];
    long sv = 0L;
    if (dtype_code == 5) sv = (long)(((const __global char*)buf)[idx]);
    else if (dtype_code == 10) sv = (long)(((const __global short*)buf)[idx]);
    else if (dtype_code == 3) sv = (long)(((const __global int*)buf)[idx]);
    else if (dtype_code == 4) sv = ((const __global long*)buf)[idx];
    return ((ulong)sv) ^ 0x8000000000000000UL;
}

static inline int sort_comes_before(ulong ka, uint pa, ulong kb, uint pb, uint descending) {
    if (ka != kb) {
        return (descending != 0u) ? (ka > kb) : (ka < kb);
    }
    return (pa < pb);
}

static inline void copy_elem_bytes(
    const __global uchar* src,
    ulong s_idx,
    __global uchar* dst,
    ulong d_idx,
    uint elem_bytes
) {
    ulong sb = s_idx * (ulong)elem_bytes;
    ulong db = d_idx * (ulong)elem_bytes;
    for (uint b = 0u; b < elem_bytes; ++b) {
        dst[db + (ulong)b] = src[sb + (ulong)b];
    }
}

__kernel void sort_heapsort_any(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    __global int* scratch_idxs,
    const uint x_off,
    const uint outer,
    const uint axis,
    const uint inner,
    const uint k_out,
    const uint descending,
    const uint elem_bytes,
    const int dtype_code
) {
    ulong slice = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (slice >= total) return;
    ulong o = slice / (ulong)inner;
    ulong j = slice % (ulong)inner;
    ulong x_base = (ulong)x_off + o * (ulong)axis * (ulong)inner + j;
    ulong out_base = o * (ulong)k_out * (ulong)inner + j;
    ulong sc_base = slice * (ulong)axis;

    for (uint p = 0u; p < axis; ++p) {
        scratch_idxs[sc_base + (ulong)p] = (int)p;
    }

    // Build max-heap (largest under sort_comes_before at root) for O(N log N) stable sort.
    if (axis > 1u) {
        for (int start = (int)(axis / 2u) - 1; start >= 0; --start) {
            uint root = (uint)start;
            for (;;) {
                uint child = root * 2u + 1u;
                if (child >= axis) break;
                uint p_root = (uint)scratch_idxs[sc_base + (ulong)root];
                ulong k_root = load_sort_key(x, x_base + (ulong)p_root * (ulong)inner, dtype_code);
                uint swap_idx = root;
                uint p_swap = p_root;
                ulong k_swap = k_root;

                uint p_left = (uint)scratch_idxs[sc_base + (ulong)child];
                ulong k_left = load_sort_key(x, x_base + (ulong)p_left * (ulong)inner, dtype_code);
                if (sort_comes_before(k_swap, p_swap, k_left, p_left, descending)) {
                    swap_idx = child;
                    p_swap = p_left;
                    k_swap = k_left;
                }
                if (child + 1u < axis) {
                    uint p_right = (uint)scratch_idxs[sc_base + (ulong)(child + 1u)];
                    ulong k_right = load_sort_key(x, x_base + (ulong)p_right * (ulong)inner, dtype_code);
                    if (sort_comes_before(k_swap, p_swap, k_right, p_right, descending)) {
                        swap_idx = child + 1u;
                    }
                }
                if (swap_idx == root) break;
                int tmp = scratch_idxs[sc_base + (ulong)root];
                scratch_idxs[sc_base + (ulong)root] = scratch_idxs[sc_base + (ulong)swap_idx];
                scratch_idxs[sc_base + (ulong)swap_idx] = tmp;
                root = swap_idx;
            }
        }
        for (uint end = axis - 1u; end > 0u; --end) {
            int tmp = scratch_idxs[sc_base + (ulong)end];
            scratch_idxs[sc_base + (ulong)end] = scratch_idxs[sc_base];
            scratch_idxs[sc_base] = tmp;
            uint root = 0u;
            for (;;) {
                uint child = root * 2u + 1u;
                if (child >= end) break;
                uint p_root = (uint)scratch_idxs[sc_base + (ulong)root];
                ulong k_root = load_sort_key(x, x_base + (ulong)p_root * (ulong)inner, dtype_code);
                uint swap_idx = root;
                uint p_swap = p_root;
                ulong k_swap = k_root;

                uint p_left = (uint)scratch_idxs[sc_base + (ulong)child];
                ulong k_left = load_sort_key(x, x_base + (ulong)p_left * (ulong)inner, dtype_code);
                if (sort_comes_before(k_swap, p_swap, k_left, p_left, descending)) {
                    swap_idx = child;
                    p_swap = p_left;
                    k_swap = k_left;
                }
                if (child + 1u < end) {
                    uint p_right = (uint)scratch_idxs[sc_base + (ulong)(child + 1u)];
                    ulong k_right = load_sort_key(x, x_base + (ulong)p_right * (ulong)inner, dtype_code);
                    if (sort_comes_before(k_swap, p_swap, k_right, p_right, descending)) {
                        swap_idx = child + 1u;
                    }
                }
                if (swap_idx == root) break;
                int t2 = scratch_idxs[sc_base + (ulong)root];
                scratch_idxs[sc_base + (ulong)root] = scratch_idxs[sc_base + (ulong)swap_idx];
                scratch_idxs[sc_base + (ulong)swap_idx] = t2;
                root = swap_idx;
            }
        }
    }

    for (uint r = 0u; r < k_out; ++r) {
        int pos = scratch_idxs[sc_base + (ulong)r];
        ulong dst_pos = out_base + (ulong)r * (ulong)inner;
        idxs_out[dst_pos] = pos;
        copy_elem_bytes(x, x_base + (ulong)(uint)pos * (ulong)inner, vals_out, dst_pos, elem_bytes);
    }
}

__kernel void unique_compact_sorted(
    const __global uchar* sorted_vals,
    const __global int* sorted_idxs,
    __global uchar* uniq_vals,
    __global long* inv_out,
    __global long* counts_out,
    __global int* first_pos_out,
    __global uint* uniq_len_out,
    const uint numel,
    const uint elem_bytes,
    const int dtype_code,
    const uint write_inv,
    const uint write_counts
) {
    if (get_global_id(0) != 0u) return;
    uint u = 0u;
    ulong prev_key = 0UL;
    int prev_nan = 1;
    for (uint i = 0u; i < numel; ++i) {
        int is_nan = sort_elem_is_nan(sorted_vals, (ulong)i, dtype_code);
        ulong k = load_sort_key(sorted_vals, (ulong)i, dtype_code);
        int orig_idx = sorted_idxs[i];
        int is_new = (i == 0u || is_nan != 0 || prev_nan != 0 || k != prev_key) ? 1 : 0;
        if (is_new != 0) {
            copy_elem_bytes(sorted_vals, (ulong)i, uniq_vals, (ulong)u, elem_bytes);
            first_pos_out[u] = orig_idx;
            if (write_counts != 0u) counts_out[u] = 1L;
            if (write_inv != 0u) inv_out[orig_idx] = (long)u;
            u += 1u;
            prev_key = k;
            prev_nan = is_nan;
        } else {
            uint cur = u - 1u;
            if (write_counts != 0u) counts_out[cur] += 1L;
            if (write_inv != 0u) inv_out[orig_idx] = (long)cur;
        }
    }
    uniq_len_out[0] = u;
}

__kernel void unique_reorder_unsorted(
    const __global uchar* src_vals,
    const __global long* src_counts,
    const __global int* order,
    __global uchar* dst_vals,
    __global long* dst_counts,
    __global int* old_to_new,
    const uint uniq_len,
    const uint elem_bytes,
    const uint has_counts
) {
    uint i = get_global_id(0);
    if (i >= uniq_len) return;
    int old_id = order[i];
    copy_elem_bytes(src_vals, (ulong)(uint)old_id, dst_vals, (ulong)i, elem_bytes);
    if (has_counts != 0u) {
        dst_counts[i] = src_counts[old_id];
    }
    old_to_new[old_id] = (int)i;
}

__kernel void unique_remap_inverse(
    __global long* inv,
    const __global int* old_to_new,
    const uint numel
) {
    uint i = get_global_id(0);
    if (i >= numel) return;
    int old_id = (int)inv[i];
    inv[i] = (long)old_to_new[old_id];
}
"#
);

#[inline]
fn any_igpu_dtype_code(dtype: DType, op: &str) -> FireResult<i32> {
    let _ = op;
    Ok(all17_dtype_code(dtype))
}

#[inline]
fn all17_dtype_code(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::I32 => 3,
        DType::I64 => 4,
        DType::I8 => 5,
        DType::U8 => 6,
        DType::Bool => 7,
        DType::F8E4M3Fn => 8,
        DType::F8E5M2 => 9,
        DType::I16 => 10,
        DType::U16 => 11,
        DType::U32 => 12,
        DType::U64 => 13,
        DType::F64 => 14,
        DType::Complex64 => 15,
        DType::Complex128 => 16,
    }
}

#[inline]
fn encode_scalar_raw_bits(dtype: DType, val: f64) -> u64 {
    match dtype {
        DType::F32 | DType::Complex64 => u64::from((val as f32).to_bits()),
        DType::F16 => u64::from(DType::f32_to_f16_bits(val as f32)),
        DType::BF16 => u64::from(DType::f32_to_bf16_bits(val as f32)),
        DType::F8E4M3Fn => u64::from(DType::f32_to_f8e4m3fn_bits(val as f32)),
        DType::F8E5M2 => u64::from(DType::f32_to_f8e5m2_bits(val as f32)),
        DType::F64 | DType::Complex128 => val.to_bits(),
        DType::I32 => u64::from((val as i32) as u32),
        DType::I64 => (val as i64) as u64,
        DType::I16 => u64::from((val as i16) as u16),
        DType::U16 => u64::from(val as u16),
        DType::U32 => u64::from(val as u32),
        DType::U64 => val as u64,
        DType::I8 => u64::from((val as i8) as u8),
        DType::U8 => u64::from(val as u8),
        DType::Bool => u64::from(val != 0.0),
    }
}

// ============================================================================
// Validation & Geometry Helpers
// ============================================================================

struct ReduceDimsPlan {
    out_shape: Shape,
    kept_dims: Vec<usize>,
    kept_strides: Vec<usize>,
    red_dims: Vec<usize>,
    red_strides: Vec<usize>,
    red_numel: usize,
}

fn plan_reduce_dims(
    shape: &Shape,
    strides: &Strides,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<ReduceDimsPlan> {
    let rank = shape.rank();
    let x_dims = shape.dims();
    let x_strides = strides.as_slice();
    let mut mask = vec![false; rank];

    if dims.is_empty() {
        mask.fill(true);
    } else {
        for &d in dims {
            if d >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "Reduction dimension {d} out of range for shape {shape}"
                )));
            }
            if mask[d] {
                return Err(FireError::InvalidArgument(format!(
                    "Duplicate reduction dimension {d} in {dims:?}"
                )));
            }
            mask[d] = true;
        }
    }

    let mut out_dims = Vec::with_capacity(rank);
    let mut kept_dims = Vec::new();
    let mut kept_strides = Vec::new();
    let mut red_dims = Vec::new();
    let mut red_strides = Vec::new();
    let mut red_numel: usize = 1;

    for ((&is_red, &d), &s) in mask.iter().zip(x_dims).zip(x_strides) {
        if is_red {
            if keepdim {
                out_dims.push(1);
            }
            red_dims.push(d);
            red_strides.push(s);
            red_numel = red_numel.saturating_mul(d);
        } else {
            out_dims.push(d);
            kept_dims.push(d);
            kept_strides.push(s);
        }
    }

    Ok(ReduceDimsPlan {
        out_shape: Shape::from(out_dims),
        kept_dims,
        kept_strides,
        red_dims,
        red_strides,
        red_numel,
    })
}

// ============================================================================
// Extended `IgpuContext` Native OpenCL Methods
// ============================================================================

impl IgpuContext {
    /// Runs elementwise `clamp(x, min, max)` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_clamp(
        &self,
        x: TensorView<'_>,
        min: Option<f32>,
        max: Option<f32>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        if min.is_none() && max.is_none() {
            return Err(FireError::InvalidArgument(
                "clamp requires at least one of min or max".into(),
            ));
        }
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(numel * x.dtype.byte_size())?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "clamp numel")?;
        let has_min = u32::from(min.is_some());
        let min_v = min.unwrap_or(0.0);
        let has_max = u32::from(max.is_some());
        let max_v = max.unwrap_or(0.0);

        let (compile_us, hit) =
            self.launch_cached_kernel("clamp_float", CLAMP_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, has_min)?;
                ctx.set_arg_f32(k, 5, min_v)?;
                ctx.set_arg_u32(k, 6, has_max)?;
                ctx.set_arg_f32(k, 7, max_v)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            })?;
        Ok((out, compile_us, hit))
    }

    /// Runs multi-axis or full-tensor reduction (`dims: &[]` reduces all axes) natively on iGPU.
    pub fn run_reduce_dims(
        &self,
        op: ReduceOp,
        x: TensorView<'_>,
        dims: &[usize],
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if x.dtype.is_integer() {
            let int_op = match op {
                ReduceOp::Sum => 0u32,
                ReduceOp::Max => 2u32,
                ReduceOp::Mean | ReduceOp::Var => {
                    return Err(FireError::DTypeMismatch(format!(
                        "OpenCL iGPU integer reduce_dims does not support {op:?} for {}",
                        x.dtype
                    )));
                }
            };
            let plan = plan_reduce_dims(x.shape, x.strides, dims, keepdim)?;
            if plan.red_numel == 0 && int_op == 2 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute max over an empty dimension".into(),
                ));
            }
            if plan.out_shape.numel() == 0 {
                return Ok((plan.out_shape, self.pool.alloc_zeroed(0)?, 0, true));
            }
            if plan.red_numel == 0 {
                return Ok((
                    plan.out_shape.clone(),
                    self.pool
                        .alloc_zeroed(plan.out_shape.numel() * x.dtype.byte_size())?,
                    0,
                    true,
                ));
            }
            if dims.is_empty() {
                if x.shape.rank() == 0 {
                    return match self.materialize_contiguous(x)? {
                        Some((buf, cu, hit)) => Ok((plan.out_shape, buf, cu, hit)),
                        None => Err(FireError::BackendError(
                            "Failed to materialize 0-D integer tensor on iGPU".into(),
                        )),
                    };
                }
                let (flat_buf, cu0, hit0) = match self.materialize_contiguous(x)? {
                    Some(v) => v,
                    None => {
                        return Err(FireError::BackendError(
                            "Failed to materialize integer tensor on iGPU".into(),
                        ))
                    }
                };
                let flat_shape = Shape::new(&[x.shape.numel()]);
                let flat_strides = Strides::contiguous(&flat_shape);
                let flat_storage = crate::StorageBuffer::Igpu(flat_buf);
                let flat_view = TensorView {
                    buf: &flat_storage,
                    shape: &flat_shape,
                    strides: &flat_strides,
                    offset: 0,
                    dtype: x.dtype,
                };
                let (_, out, cu1, hit1) =
                    self.run_int_reduce(flat_view, 0, false, int_op, x.dtype)?;
                return Ok((plan.out_shape, out, cu0 + cu1, hit0 && hit1));
            }
            let mut axes: Vec<usize> = dims.to_vec();
            axes.sort_unstable_by(|a, b| b.cmp(a));
            let mut cur_shape = x.shape.clone();
            let mut cur_buf: Option<IgpuBuffer> = None;
            let mut total_cu = 0u64;
            let mut all_hit = true;
            for &ax in &axes {
                let (next_shape, next_buf, cu, hit) = match cur_buf.take() {
                    None => self.run_int_reduce(x, ax, keepdim, int_op, x.dtype)?,
                    Some(buf) => {
                        let st = Strides::contiguous(&cur_shape);
                        let storage = crate::StorageBuffer::Igpu(buf);
                        let view = TensorView {
                            buf: &storage,
                            shape: &cur_shape,
                            strides: &st,
                            offset: 0,
                            dtype: x.dtype,
                        };
                        self.run_int_reduce(view, ax, keepdim, int_op, x.dtype)?
                    }
                };
                cur_shape = next_shape;
                cur_buf = Some(next_buf);
                total_cu += cu;
                all_hit &= hit;
            }
            let out = cur_buf.ok_or_else(|| {
                FireError::BackendError("Empty integer reduction axis loop".into())
            })?;
            return Ok((cur_shape, out, total_cu, all_hit));
        }

        let op_mode: u32 = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Mean => 1,
            ReduceOp::Var => 2,
            ReduceOp::Max => 3,
        };
        self.run_reduce_ext_impl(x, dims, keepdim, op_mode, 0, 0.0)
    }

    /// Runs multi-axis / global variance with Bessel `correction` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_var_ext(
        &self,
        x: TensorView<'_>,
        dims: &[usize],
        correction: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        self.run_reduce_ext_impl(x, dims, keepdim, 2, correction, 0.0)
    }

    /// Runs Lp / L0 / L+inf / L-inf vector norm along `dims` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_lp_norm(
        &self,
        x: TensorView<'_>,
        ord: f32,
        dims: &[usize],
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let _ = float_dtype_code(x.dtype)?;
        let plan = plan_reduce_dims(x.shape, x.strides, dims, keepdim)?;
        if plan.red_numel == 0 && (ord < 0.0 || ord == f32::INFINITY) {
            return Err(FireError::InvalidArgument(format!(
                "Cannot compute vector norm with ord={ord} over an empty dimension"
            )));
        }
        let out_numel = plan.out_shape.numel();
        if out_numel == 0 {
            return Ok((plan.out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if plan.red_numel == 0 {
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, 0.0)?;
            return Ok((plan.out_shape, out, cu, hit));
        }
        if ord.is_nan() {
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, f32::NAN)?;
            return Ok((plan.out_shape, out, cu, hit));
        }
        let op_mode: u32 = if ord == 0.0 {
            4
        } else if ord == 1.0 {
            5
        } else if ord == 2.0 {
            6
        } else if ord.is_infinite() && ord > 0.0 {
            7
        } else if ord.is_infinite() && ord < 0.0 {
            8
        } else {
            9
        };
        self.run_reduce_ext_impl(x, dims, keepdim, op_mode, 0, ord)
    }

    fn run_reduce_ext_impl(
        &self,
        x: TensorView<'_>,
        dims: &[usize],
        keepdim: bool,
        op_mode: u32,
        correction: usize,
        ord: f32,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let plan = plan_reduce_dims(x.shape, x.strides, dims, keepdim)?;
        let out_numel = plan.out_shape.numel();

        if plan.red_numel == 0 && op_mode == 3 {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
        if out_numel == 0 {
            return Ok((plan.out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if plan.red_numel == 0 {
            let fill_val = match op_mode {
                0 | 4 | 5 | 6 | 7 => 0.0f32,
                1 | 2 => f32::NAN,
                8 => f32::INFINITY,
                9 if ord < 0.0 => f32::INFINITY,
                _ => 0.0f32,
            };
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, fill_val)?;
            return Ok((plan.out_shape, out, cu, hit));
        }
        if op_mode == 2 && plan.red_numel <= correction {
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, f32::NAN)?;
            return Ok((plan.out_shape, out, cu, hit));
        }

        let src_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, src_buf.len())?;
        let x_mem = require_raw_mem(src_buf)?;
        let x_off = to_u32(x.offset, "reduce_ext x_off")?;
        let out = self.pool.alloc_uninit(out_numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;

        let out_n_u32 = to_u32(out_numel, "reduce_ext out_numel")?;
        let red_n_u32 = to_u32(plan.red_numel, "reduce_ext red_numel")?;
        let kept_rank = plan.kept_dims.len();
        let red_rank = plan.red_dims.len();
        let kept_rank_u32 = to_u32(kept_rank, "reduce_ext kept_rank")?;
        let red_rank_u32 = to_u32(red_rank, "reduce_ext red_rank")?;
        let corr_u32 = to_u32(correction, "reduce_ext correction")?;

        let wg = self.reduce_wg_size(plan.red_numel);
        let global = [out_numel * wg];
        let local = [wg];

        let mut all_dims = Vec::with_capacity(kept_rank + red_rank);
        all_dims.extend_from_slice(&plan.kept_dims);
        all_dims.extend_from_slice(&plan.red_dims);
        let mut all_strides = Vec::with_capacity(kept_rank + red_rank);
        all_strides.extend_from_slice(&plan.kept_strides);
        all_strides.extend_from_slice(&plan.red_strides);

        if all_dims.len() <= 8 {
            let d8 = pack_u32_8(&all_dims, "reduce_ext dims")?;
            let s8 = pack_u32_8(&all_strides, "reduce_ext strides")?;
            let (compile_us, hit) = self.launch_cached_kernel(
                "reduce_ext_float",
                REDUCE_EXT_SRC,
                &global,
                Some(&local),
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, out_n_u32)?;
                    ctx.set_arg_u32(k, 4, red_n_u32)?;
                    ctx.set_arg_u32(k, 5, kept_rank_u32)?;
                    ctx.set_arg_u32(k, 6, red_rank_u32)?;
                    ctx.set_arg_u32(k, 7, op_mode)?;
                    ctx.set_arg_u32(k, 8, corr_u32)?;
                    ctx.set_arg_f32(k, 9, ord)?;
                    ctx.set_arg_i32(k, 10, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (11 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (19 + i) as u32, s8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((plan.out_shape, out, compile_us, hit));
        }

        let mut meta_bytes = Vec::with_capacity(all_dims.len() * 8);
        for &d in &all_dims {
            meta_bytes.extend_from_slice(&to_u32(d, "reduce_ext_nd dim")?.to_le_bytes());
        }
        for &s in &all_strides {
            meta_bytes.extend_from_slice(&to_u32(s, "reduce_ext_nd stride")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (compile_us, hit) = self.launch_cached_kernel(
            "reduce_ext_nd_float",
            REDUCE_EXT_ND_SRC,
            &global,
            Some(&local),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, out_n_u32)?;
                ctx.set_arg_u32(k, 5, red_n_u32)?;
                ctx.set_arg_u32(k, 6, kept_rank_u32)?;
                ctx.set_arg_u32(k, 7, red_rank_u32)?;
                ctx.set_arg_u32(k, 8, op_mode)?;
                ctx.set_arg_u32(k, 9, corr_u32)?;
                ctx.set_arg_f32(k, 10, ord)?;
                ctx.set_arg_i32(k, 11, dtype_code)
            },
        )?;
        drop(meta_buf);
        Ok((plan.out_shape, out, compile_us, hit))
    }

    /// Runs `min(dim)` natively on iGPU returning `(shape, values, i32_indices, compile_us, hit)`.
    pub fn run_min_dim(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let out_shape = reduce_output_shape_local(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 {
            return Err(FireError::InvalidArgument(
                "Cannot compute min over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;
        let _ = to_u32(total, "min_dim total")?;

        let vals = self.pool.alloc_uninit(out_numel * x.dtype.byte_size())?;
        let idxs = self.pool.alloc_uninit(out_numel * 4)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;
        let outer_u32 = to_u32(outer, "min_dim outer")?;
        let len_u32 = to_u32(reduce_len, "min_dim len")?;
        let inner_u32 = to_u32(inner, "min_dim inner")?;

        if x.dtype.is_integer() {
            let int_code = int_dtype_code(x.dtype)?;
            let (compile_us, hit) = self.launch_cached_kernel(
                "argextremum_int",
                REDUCE_INT_SRC,
                &[total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, vals_mem)?;
                    ctx.set_arg_mem(k, 2, idxs_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, outer_u32)?;
                    ctx.set_arg_u32(k, 5, len_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)?;
                    ctx.set_arg_u32(k, 7, 1u32)?;
                    ctx.set_arg_u32(k, 8, 1u32)?;
                    ctx.set_arg_i32(k, 9, int_code)
                },
            )?;
            return Ok((out_shape, vals, idxs, compile_us, hit));
        }

        let dtype_code = float_dtype_code(x.dtype)?;
        let (compile_us, hit) =
            self.launch_cached_kernel("min_dim_float", MIN_DIM_SRC, &[total], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, outer_u32)?;
                ctx.set_arg_u32(k, 5, len_u32)?;
                ctx.set_arg_u32(k, 6, inner_u32)?;
                ctx.set_arg_u32(k, 7, 1)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            })?;
        Ok((out_shape, vals, idxs, compile_us, hit))
    }

    /// Runs `max(dim)` natively on iGPU returning `(shape, values, i32_indices, compile_us, hit)`.
    pub fn run_max_dim(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let out_shape = reduce_output_shape_local(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;
        let _ = to_u32(total, "max_dim total")?;

        let vals = self.pool.alloc_uninit(out_numel * x.dtype.byte_size())?;
        let idxs = self.pool.alloc_uninit(out_numel * 4)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;
        let outer_u32 = to_u32(outer, "max_dim outer")?;
        let len_u32 = to_u32(reduce_len, "max_dim len")?;
        let inner_u32 = to_u32(inner, "max_dim inner")?;

        if x.dtype.is_integer() {
            let int_code = int_dtype_code(x.dtype)?;
            let (compile_us, hit) = self.launch_cached_kernel(
                "argextremum_int",
                REDUCE_INT_SRC,
                &[total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, vals_mem)?;
                    ctx.set_arg_mem(k, 2, idxs_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, outer_u32)?;
                    ctx.set_arg_u32(k, 5, len_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)?;
                    ctx.set_arg_u32(k, 7, 0u32)?;
                    ctx.set_arg_u32(k, 8, 1u32)?;
                    ctx.set_arg_i32(k, 9, int_code)
                },
            )?;
            return Ok((out_shape, vals, idxs, compile_us, hit));
        }

        let dtype_code = float_dtype_code(x.dtype)?;
        let (compile_us, hit) =
            self.launch_cached_kernel("max_dim_float", MAX_DIM_SRC, &[total], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, outer_u32)?;
                ctx.set_arg_u32(k, 5, len_u32)?;
                ctx.set_arg_u32(k, 6, inner_u32)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            })?;
        Ok((out_shape, vals, idxs, compile_us, hit))
    }

    /// Runs `argmin(dim)` natively on iGPU returning compact `I32` indices.
    pub fn run_argmin(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let out_shape = reduce_output_shape_local(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 {
            return Err(FireError::InvalidArgument(
                "Cannot compute argmin over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;
        let _ = to_u32(total, "argmin total")?;

        let idxs = self.pool.alloc_uninit(out_numel * 4)?;
        let idxs_mem = require_raw_mem(&idxs)?;
        let outer_u32 = to_u32(outer, "argmin outer")?;
        let len_u32 = to_u32(reduce_len, "argmin len")?;
        let inner_u32 = to_u32(inner, "argmin inner")?;

        if x.dtype.is_integer() {
            let int_code = int_dtype_code(x.dtype)?;
            let (compile_us, hit) = self.launch_cached_kernel(
                "argextremum_int",
                REDUCE_INT_SRC,
                &[total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, idxs_mem)?;
                    ctx.set_arg_mem(k, 2, idxs_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, outer_u32)?;
                    ctx.set_arg_u32(k, 5, len_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)?;
                    ctx.set_arg_u32(k, 7, 1u32)?;
                    ctx.set_arg_u32(k, 8, 0u32)?;
                    ctx.set_arg_i32(k, 9, int_code)
                },
            )?;
            return Ok((out_shape, idxs, compile_us, hit));
        }

        let dtype_code = float_dtype_code(x.dtype)?;
        let (compile_us, hit) =
            self.launch_cached_kernel("min_dim_float", MIN_DIM_SRC, &[total], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idxs_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, outer_u32)?;
                ctx.set_arg_u32(k, 5, len_u32)?;
                ctx.set_arg_u32(k, 6, inner_u32)?;
                ctx.set_arg_u32(k, 7, 0)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            })?;
        Ok((out_shape, idxs, compile_us, hit))
    }

    /// Runs general 1D..N-D broadcasting PyTorch `matmul` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_matmul_nd(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "matmul_nd dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let dtype_code = float_dtype_code(a.dtype)?;
        let elem_size = a.dtype.byte_size();
        let ra = a.shape.rank();
        let rb = b.shape.rank();
        if ra == 0 || rb == 0 {
            return Err(FireError::ShapeMismatch(
                "matmul_nd requires inputs with rank >= 1".into(),
            ));
        }
        if (ra == 2 && rb == 2) || (ra == 3 && rb == 3 && a.shape.dims()[0] == b.shape.dims()[0]) {
            return self.run_matmul(a, b);
        }

        let prepended_a = ra == 1;
        let appended_b = rb == 1;

        let (a_dims, a_strides): (Vec<usize>, Vec<usize>) = if prepended_a {
            (vec![1, a.shape.dims()[0]], vec![0, a.strides.as_slice()[0]])
        } else {
            (a.shape.dims().to_vec(), a.strides.as_slice().to_vec())
        };
        let (b_dims, b_strides): (Vec<usize>, Vec<usize>) = if appended_b {
            (vec![b.shape.dims()[0], 1], vec![b.strides.as_slice()[0], 0])
        } else {
            (b.shape.dims().to_vec(), b.strides.as_slice().to_vec())
        };

        let na = a_dims.len();
        let nb = b_dims.len();
        let m = a_dims[na - 2];
        let k_a = a_dims[na - 1];
        let k_b = b_dims[nb - 2];
        let n = b_dims[nb - 1];
        if k_a != k_b {
            return Err(FireError::ShapeMismatch(format!(
                "matmul_nd inner dim mismatch: {} vs {}",
                a.shape, b.shape
            )));
        }

        let a_batch_shape = Shape::new(&a_dims[..na - 2]);
        let b_batch_shape = Shape::new(&b_dims[..nb - 2]);
        let batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;

        let mut out_dims = batch_shape.dims().to_vec();
        if !prepended_a {
            out_dims.push(m);
        }
        if !appended_b {
            out_dims.push(n);
        }
        let out_shape = Shape::from(out_dims);
        let batch_numel = batch_shape.numel();
        let out_bytes = out_shape.numel() * elem_size;
        if batch_numel == 0 || m == 0 || n == 0 || k_a == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, a.shape, a.strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, b.shape, b.strides, elem_size, b_buf.len())?;

        let a_b_strides =
            Strides::new(&a_strides[..na - 2]).expand(&a_batch_shape, &batch_shape)?;
        let b_b_strides =
            Strides::new(&b_strides[..nb - 2]).expand(&b_batch_shape, &batch_shape)?;

        if batch_shape.rank() <= 6 {
            let out = self.pool.alloc_uninit(out_bytes)?;
            let out_mem = require_raw_mem(&out)?;
            let tile = self.tile_size_2d();
            let global = [
                n.div_ceil(tile) * tile,
                m.div_ceil(tile) * tile,
                batch_numel,
            ];
            let local = [tile, tile, 1];
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let bd6 = pack_u32_6(batch_shape.dims(), "matmul_nd batch_dims")?;
            let as6 = pack_u32_6(a_b_strides.as_slice(), "matmul_nd a_b_strides")?;
            let bs6 = pack_u32_6(b_b_strides.as_slice(), "matmul_nd b_b_strides")?;

            let src = matmul_nd_tiled_source(tile);
            let batch_u32 = to_u32(batch_numel, "matmul_nd batch")?;
            let br_u32 = to_u32(batch_shape.rank(), "matmul_nd batch_rank")?;
            let m_u32 = to_u32(m, "matmul_nd M")?;
            let n_u32 = to_u32(n, "matmul_nd N")?;
            let k_u32 = to_u32(k_a, "matmul_nd K")?;
            let a_off_u32 = to_u32(a.offset, "matmul_nd a_off")?;
            let sa_r = to_u32(a_strides[na - 2], "matmul_nd sa_r")?;
            let sa_c = to_u32(a_strides[na - 1], "matmul_nd sa_c")?;
            let b_off_u32 = to_u32(b.offset, "matmul_nd b_off")?;
            let sb_r = to_u32(b_strides[nb - 2], "matmul_nd sb_r")?;
            let sb_c = to_u32(b_strides[nb - 1], "matmul_nd sb_c")?;

            let (compile_us, hit) = self.launch_cached_kernel(
                "matmul_nd_tiled_float",
                &src,
                &global,
                Some(&local),
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, a_mem)?;
                    ctx.set_arg_mem(kh, 1, b_mem)?;
                    ctx.set_arg_mem(kh, 2, out_mem)?;
                    ctx.set_arg_u32(kh, 3, batch_u32)?;
                    ctx.set_arg_u32(kh, 4, br_u32)?;
                    ctx.set_arg_u32(kh, 5, m_u32)?;
                    ctx.set_arg_u32(kh, 6, n_u32)?;
                    ctx.set_arg_u32(kh, 7, k_u32)?;
                    ctx.set_arg_u32(kh, 8, a_off_u32)?;
                    ctx.set_arg_u32(kh, 9, sa_r)?;
                    ctx.set_arg_u32(kh, 10, sa_c)?;
                    ctx.set_arg_u32(kh, 11, b_off_u32)?;
                    ctx.set_arg_u32(kh, 12, sb_r)?;
                    ctx.set_arg_u32(kh, 13, sb_c)?;
                    ctx.set_arg_i32(kh, 14, dtype_code)?;
                    for i in 0..6 {
                        ctx.set_arg_u32(kh, (15 + i) as u32, bd6[i])?;
                        ctx.set_arg_u32(kh, (21 + i) as u32, as6[i])?;
                        ctx.set_arg_u32(kh, (27 + i) as u32, bs6[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out_shape, out, compile_us, hit));
        }

        // Batch rank > 6: materialize expanded batch views on device, then invoke tiled 3D matmul.
        let mut a_exp_dims = batch_shape.dims().to_vec();
        a_exp_dims.extend_from_slice(&[m, k_a]);
        let mut a_exp_s = a_b_strides.as_slice().to_vec();
        a_exp_s.extend_from_slice(&[a_strides[na - 2], a_strides[na - 1]]);
        let (a_mat, _, _) = self.strided_copy_any(
            a_buf,
            elem_size,
            a.offset,
            &Shape::from(a_exp_dims),
            &Strides::new(&a_exp_s),
        )?;

        let mut b_exp_dims = batch_shape.dims().to_vec();
        b_exp_dims.extend_from_slice(&[k_b, n]);
        let mut b_exp_s = b_b_strides.as_slice().to_vec();
        b_exp_s.extend_from_slice(&[b_strides[nb - 2], b_strides[nb - 1]]);
        let (b_mat, _, _) = self.strided_copy_any(
            b_buf,
            elem_size,
            b.offset,
            &Shape::from(b_exp_dims),
            &Strides::new(&b_exp_s),
        )?;

        let a_3d = Shape::new(&[batch_numel, m, k_a]);
        let b_3d = Shape::new(&[batch_numel, k_b, n]);
        let a_3d_s = Strides::contiguous(&a_3d);
        let b_3d_s = Strides::contiguous(&b_3d);
        let a_sb = crate::StorageBuffer::Igpu(a_mat);
        let b_sb = crate::StorageBuffer::Igpu(b_mat);
        let a_view = TensorView {
            buf: &a_sb,
            shape: &a_3d,
            strides: &a_3d_s,
            offset: 0,
            dtype: a.dtype,
        };
        let b_view = TensorView {
            buf: &b_sb,
            shape: &b_3d,
            strides: &b_3d_s,
            offset: 0,
            dtype: b.dtype,
        };
        let (_, res_buf, cu, hit) = self.run_matmul(a_view, b_view)?;
        Ok((out_shape, res_buf, cu, hit))
    }

    /// Runs fused tiled `addmm(bias, mat1, mat2, beta, alpha) = beta * bias + alpha * (mat1 @ mat2)`.
    pub fn run_addmm(
        &self,
        bias: TensorView<'_>,
        mat1: TensorView<'_>,
        mat2: TensorView<'_>,
        beta: f32,
        alpha: f32,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if bias.dtype != mat1.dtype || mat1.dtype != mat2.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "addmm dtype mismatch: {}, {}, {}",
                bias.dtype, mat1.dtype, mat2.dtype
            )));
        }
        let dtype_code = float_dtype_code(mat1.dtype)?;
        let elem_size = mat1.dtype.byte_size();
        if mat1.shape.rank() != 2 || mat2.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "addmm requires 2D mat1 and mat2, got {} and {}",
                mat1.shape, mat2.shape
            )));
        }
        let m = mat1.shape.dims()[0];
        let k1 = mat1.shape.dims()[1];
        let k2 = mat2.shape.dims()[0];
        let n = mat2.shape.dims()[1];
        if k1 != k2 {
            return Err(FireError::ShapeMismatch(format!(
                "addmm inner dim mismatch: {} vs {}",
                mat1.shape, mat2.shape
            )));
        }
        let out_shape = Shape::new(&[m, n]);
        let bias_strides = bias.strides.expand(bias.shape, &out_shape)?;

        if m == 0 || n == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let skip_gemm = k1 == 0 || alpha == 0.0;
        if skip_gemm && beta == 0.0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(m * n * elem_size)?,
                0,
                true,
            ));
        }

        let out = self.pool.alloc_uninit(m * n * elem_size)?;
        let out_mem = require_raw_mem(&out)?;

        let (bias_mem, bias_off, sb_r, sb_c) = if beta != 0.0 {
            let bias_buf = require_igpu_buf(&bias)?;
            validate_view_bounds(
                bias.offset,
                &out_shape,
                &bias_strides,
                elem_size,
                bias_buf.len(),
            )?;
            (
                require_raw_mem(bias_buf)?,
                to_u32(bias.offset, "addmm bias_off")?,
                to_u32(bias_strides.as_slice()[0], "addmm sb_r")?,
                to_u32(bias_strides.as_slice()[1], "addmm sb_c")?,
            )
        } else {
            (out_mem, 0u32, 0u32, 0u32)
        };

        let (a_mem, b_mem, k_u32, a_off, sa_r, sa_c, b_off, sm_r, sm_c) = if skip_gemm {
            (out_mem, out_mem, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32)
        } else {
            let a_buf = require_igpu_buf(&mat1)?;
            let b_buf = require_igpu_buf(&mat2)?;
            validate_view_bounds(
                mat1.offset,
                mat1.shape,
                mat1.strides,
                elem_size,
                a_buf.len(),
            )?;
            validate_view_bounds(
                mat2.offset,
                mat2.shape,
                mat2.strides,
                elem_size,
                b_buf.len(),
            )?;
            (
                require_raw_mem(a_buf)?,
                require_raw_mem(b_buf)?,
                to_u32(k1, "addmm K")?,
                to_u32(mat1.offset, "addmm a_off")?,
                to_u32(mat1.strides.as_slice()[0], "addmm sa_r")?,
                to_u32(mat1.strides.as_slice()[1], "addmm sa_c")?,
                to_u32(mat2.offset, "addmm b_off")?,
                to_u32(mat2.strides.as_slice()[0], "addmm sm_r")?,
                to_u32(mat2.strides.as_slice()[1], "addmm sm_c")?,
            )
        };

        let tile = self.tile_size_2d();
        let src = addmm_tiled_source(tile);
        let global = [n.div_ceil(tile) * tile, m.div_ceil(tile) * tile];
        let local = [tile, tile];
        let m_u32 = to_u32(m, "addmm M")?;
        let n_u32 = to_u32(n, "addmm N")?;
        let eff_alpha = if skip_gemm { 0.0 } else { alpha };

        let (compile_us, hit) = self.launch_cached_kernel(
            "addmm_tiled_float",
            &src,
            &global,
            Some(&local),
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, bias_mem)?;
                ctx.set_arg_mem(kh, 1, a_mem)?;
                ctx.set_arg_mem(kh, 2, b_mem)?;
                ctx.set_arg_mem(kh, 3, out_mem)?;
                ctx.set_arg_u32(kh, 4, m_u32)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_u32(kh, 6, k_u32)?;
                ctx.set_arg_u32(kh, 7, bias_off)?;
                ctx.set_arg_u32(kh, 8, sb_r)?;
                ctx.set_arg_u32(kh, 9, sb_c)?;
                ctx.set_arg_u32(kh, 10, a_off)?;
                ctx.set_arg_u32(kh, 11, sa_r)?;
                ctx.set_arg_u32(kh, 12, sa_c)?;
                ctx.set_arg_u32(kh, 13, b_off)?;
                ctx.set_arg_u32(kh, 14, sm_r)?;
                ctx.set_arg_u32(kh, 15, sm_c)?;
                ctx.set_arg_f32(kh, 16, beta)?;
                ctx.set_arg_f32(kh, 17, eff_alpha)?;
                ctx.set_arg_i32(kh, 18, dtype_code)
            },
        )?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs 1D outer product `outer(a [M], b [N]) -> [M, N]` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_outer(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "outer dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let dtype_code = float_dtype_code(a.dtype)?;
        let elem_size = a.dtype.byte_size();
        if a.shape.rank() != 1 || b.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "outer requires two 1D tensors, got {} and {}",
                a.shape, b.shape
            )));
        }
        let m = a.shape.dims()[0];
        let n = b.shape.dims()[0];
        let out_shape = Shape::new(&[m, n]);
        if m == 0 || n == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, a.shape, a.strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, b.shape, b.strides, elem_size, b_buf.len())?;
        let a_mem = require_raw_mem(a_buf)?;
        let b_mem = require_raw_mem(b_buf)?;

        let out = self.pool.alloc_uninit(m * n * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let a_off = to_u32(a.offset, "outer a_off")?;
        let sa = to_u32(a.strides.as_slice()[0], "outer sa")?;
        let b_off = to_u32(b.offset, "outer b_off")?;
        let sb = to_u32(b.strides.as_slice()[0], "outer sb")?;
        let m_u32 = to_u32(m, "outer M")?;
        let n_u32 = to_u32(n, "outer N")?;

        let (compile_us, hit) =
            self.launch_cached_kernel("outer_float", OUTER_SRC, &[n, m], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, a_off)?;
                ctx.set_arg_u32(k, 4, sa)?;
                ctx.set_arg_u32(k, 5, b_off)?;
                ctx.set_arg_u32(k, 6, sb)?;
                ctx.set_arg_u32(k, 7, m_u32)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            })?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs 1D convolution forward natively on iGPU (`F32`/`F16`/`BF16`, groups, stride, padding, dilation).
    pub fn run_conv1d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: Conv1dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv1d(&x, &w, bias.as_ref(), params)?;
        let n = x.shape.dims()[0];
        let c_in = x.shape.dims()[1];
        let l_in = x.shape.dims()[2];
        let c_out = w.shape.dims()[0];
        let k = w.shape.dims()[2];
        let l_out = out_shape.dims()[2];
        let total = out_shape.numel();
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv1d total")?;

        let empty_in = x.shape.numel() == 0 || w.shape.numel() == 0;
        if empty_in && bias.is_none() {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(total * elem_size)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _xt, w_mem, w_off, _wt, b_mem, b_off, has_bias, _bt) = if empty_in {
            let bv = bias.ok_or_else(|| FireError::BackendError("conv1d missing bias".into()))?;
            let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
            (bm, 0u32, None, bm, 0u32, None, bm, bo, 1u32, bt)
        } else {
            let (xm, xo, xt) = self.ensure_contiguous_igpu(x)?;
            let (wm, wo, wt) = self.ensure_contiguous_igpu(w)?;
            let (bm, bo, hb, bt) = match bias {
                Some(bv) => {
                    let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                    (bm, bo, 1u32, bt)
                }
                None => (wm, 0u32, 0u32, None),
            };
            (xm, xo, xt, wm, wo, wt, bm, bo, hb, bt)
        };

        let out = self.pool.alloc_uninit(total * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(n, "conv1d N")?;
        let c_in_u32 = to_u32(c_in, "conv1d C_in")?;
        let l_in_u32 = to_u32(l_in, "conv1d L_in")?;
        let c_out_u32 = to_u32(c_out, "conv1d C_out")?;
        let k_u32 = to_u32(k, "conv1d K")?;
        let l_out_u32 = to_u32(l_out, "conv1d L_out")?;
        let stride_u32 = to_u32(params.stride, "conv1d stride")?;
        let pad_u32 = to_u32(params.padding, "conv1d padding")?;
        let dil_u32 = to_u32(params.dilation, "conv1d dilation")?;
        let grp_u32 = to_u32(params.groups, "conv1d groups")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "conv1d_fwd_float",
            CONV1D_FWD_SRC,
            &[total],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, x_mem)?;
                ctx.set_arg_mem(kh, 1, w_mem)?;
                ctx.set_arg_mem(kh, 2, b_mem)?;
                ctx.set_arg_mem(kh, 3, out_mem)?;
                ctx.set_arg_u32(kh, 4, x_off)?;
                ctx.set_arg_u32(kh, 5, w_off)?;
                ctx.set_arg_u32(kh, 6, b_off)?;
                ctx.set_arg_u32(kh, 7, has_bias)?;
                ctx.set_arg_u32(kh, 8, n_u32)?;
                ctx.set_arg_u32(kh, 9, c_in_u32)?;
                ctx.set_arg_u32(kh, 10, l_in_u32)?;
                ctx.set_arg_u32(kh, 11, c_out_u32)?;
                ctx.set_arg_u32(kh, 12, k_u32)?;
                ctx.set_arg_u32(kh, 13, l_out_u32)?;
                ctx.set_arg_u32(kh, 14, stride_u32)?;
                ctx.set_arg_u32(kh, 15, pad_u32)?;
                ctx.set_arg_u32(kh, 16, dil_u32)?;
                ctx.set_arg_u32(kh, 17, grp_u32)?;
                ctx.set_arg_i32(kh, 18, dtype_code)
            },
        )?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs 1D convolution backward natively on iGPU (`F32`/`F16`/`BF16`, zero atomics).
    pub fn run_conv1d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: Conv1dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let expected_go = validate_conv1d_backward(&grad_out, &x, &w, params)?;

        let n = x.shape.dims()[0];
        let c_in = x.shape.dims()[1];
        let l_in = x.shape.dims()[2];
        let c_out = w.shape.dims()[0];
        let k = w.shape.dims()[2];
        let l_out = expected_go.dims()[2];
        let x_numel = x.shape.numel();
        let w_numel = w.shape.numel();
        let go_numel = grad_out.shape.numel();

        if go_numel == 0 {
            let gx = self.pool.alloc_zeroed(x_numel * elem_size)?;
            let gw = self.pool.alloc_zeroed(w_numel * elem_size)?;
            let gb = if has_bias {
                Some(self.pool.alloc_zeroed(c_out * elem_size)?)
            } else {
                None
            };
            return Ok((gx, gw, gb, 0, true));
        }

        let _ = to_u32(go_numel, "conv1d_bwd go_numel")?;
        let n_u32 = to_u32(n, "conv1d_bwd N")?;
        let c_in_u32 = to_u32(c_in, "conv1d_bwd C_in")?;
        let l_in_u32 = to_u32(l_in, "conv1d_bwd L_in")?;
        let c_out_u32 = to_u32(c_out, "conv1d_bwd C_out")?;
        let k_u32 = to_u32(k, "conv1d_bwd K")?;
        let l_out_u32 = to_u32(l_out, "conv1d_bwd L_out")?;
        let stride_u32 = to_u32(params.stride, "conv1d_bwd stride")?;
        let pad_u32 = to_u32(params.padding, "conv1d_bwd padding")?;
        let dil_u32 = to_u32(params.dilation, "conv1d_bwd dilation")?;
        let grp_u32 = to_u32(params.groups, "conv1d_bwd groups")?;

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        if x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(x_numel * elem_size)?;
            let gw = self.pool.alloc_zeroed(w_numel * elem_size)?;
            let mut total_cu = 0u64;
            let mut all_hit = true;
            let gb = if has_bias {
                let gb_buf = self.pool.alloc_uninit(c_out * elem_size)?;
                let gb_mem = require_raw_mem(&gb_buf)?;
                let (cu_b, hit_b) = self.launch_cached_kernel(
                    "conv_bwd_bias_float",
                    CONV_BWD_BIAS_SRC,
                    &[c_out],
                    None,
                    |ctx, kh| {
                        ctx.set_arg_mem(kh, 0, go_mem)?;
                        ctx.set_arg_mem(kh, 1, gb_mem)?;
                        ctx.set_arg_u32(kh, 2, go_off)?;
                        ctx.set_arg_u32(kh, 3, n_u32)?;
                        ctx.set_arg_u32(kh, 4, c_out_u32)?;
                        ctx.set_arg_u32(kh, 5, l_out_u32)?;
                        ctx.set_arg_i32(kh, 6, dtype_code)
                    },
                )?;
                total_cu += cu_b;
                all_hit &= hit_b;
                Some(gb_buf)
            } else {
                None
            };
            return Ok((gx, gw, gb, total_cu, all_hit));
        }

        let _ = to_u32(x_numel, "conv1d_bwd x_numel")?;
        let _ = to_u32(w_numel, "conv1d_bwd w_numel")?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let gx = self.pool.alloc_uninit(x_numel * elem_size)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv1d_bwd_x_float",
            CONV1D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, w_mem)?;
                ctx.set_arg_mem(kh, 2, gx_mem)?;
                ctx.set_arg_u32(kh, 3, go_off)?;
                ctx.set_arg_u32(kh, 4, w_off)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_u32(kh, 6, c_in_u32)?;
                ctx.set_arg_u32(kh, 7, l_in_u32)?;
                ctx.set_arg_u32(kh, 8, c_out_u32)?;
                ctx.set_arg_u32(kh, 9, k_u32)?;
                ctx.set_arg_u32(kh, 10, l_out_u32)?;
                ctx.set_arg_u32(kh, 11, stride_u32)?;
                ctx.set_arg_u32(kh, 12, pad_u32)?;
                ctx.set_arg_u32(kh, 13, dil_u32)?;
                ctx.set_arg_u32(kh, 14, grp_u32)?;
                ctx.set_arg_i32(kh, 15, dtype_code)
            },
        )?;

        let gw = self.pool.alloc_uninit(w_numel * elem_size)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv1d_bwd_w_float",
            CONV1D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, x_mem)?;
                ctx.set_arg_mem(kh, 2, gw_mem)?;
                ctx.set_arg_u32(kh, 3, go_off)?;
                ctx.set_arg_u32(kh, 4, x_off)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_u32(kh, 6, c_in_u32)?;
                ctx.set_arg_u32(kh, 7, l_in_u32)?;
                ctx.set_arg_u32(kh, 8, c_out_u32)?;
                ctx.set_arg_u32(kh, 9, k_u32)?;
                ctx.set_arg_u32(kh, 10, l_out_u32)?;
                ctx.set_arg_u32(kh, 11, stride_u32)?;
                ctx.set_arg_u32(kh, 12, pad_u32)?;
                ctx.set_arg_u32(kh, 13, dil_u32)?;
                ctx.set_arg_u32(kh, 14, grp_u32)?;
                ctx.set_arg_i32(kh, 15, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let gb_buf = self.pool.alloc_uninit(c_out * elem_size)?;
            let gb_mem = require_raw_mem(&gb_buf)?;
            let (cu_b, hit_b) = self.launch_cached_kernel(
                "conv_bwd_bias_float",
                CONV_BWD_BIAS_SRC,
                &[c_out],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, go_mem)?;
                    ctx.set_arg_mem(kh, 1, gb_mem)?;
                    ctx.set_arg_u32(kh, 2, go_off)?;
                    ctx.set_arg_u32(kh, 3, n_u32)?;
                    ctx.set_arg_u32(kh, 4, c_out_u32)?;
                    ctx.set_arg_u32(kh, 5, l_out_u32)?;
                    ctx.set_arg_i32(kh, 6, dtype_code)
                },
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    /// Runs 2D convolution forward natively on iGPU (`F32`/`F16`/`BF16`, groups, stride, padding, dilation).
    pub fn run_conv2d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: Conv2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv2d(&x, &w, bias.as_ref(), params)?;
        let n = x.shape.dims()[0];
        let c_in = x.shape.dims()[1];
        let h_in = x.shape.dims()[2];
        let w_in = x.shape.dims()[3];
        let c_out = w.shape.dims()[0];
        let k_h = w.shape.dims()[2];
        let k_w = w.shape.dims()[3];
        let h_out = out_shape.dims()[2];
        let w_out = out_shape.dims()[3];
        let total = out_shape.numel();
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv2d total")?;

        let empty_in = x.shape.numel() == 0 || w.shape.numel() == 0;
        if empty_in && bias.is_none() {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(total * elem_size)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _xt, w_mem, w_off, _wt, b_mem, b_off, has_bias, _bt) = if empty_in {
            let bv = bias.ok_or_else(|| FireError::BackendError("conv2d missing bias".into()))?;
            let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
            (bm, 0u32, None, bm, 0u32, None, bm, bo, 1u32, bt)
        } else {
            let (xm, xo, xt) = self.ensure_contiguous_igpu(x)?;
            let (wm, wo, wt) = self.ensure_contiguous_igpu(w)?;
            let (bm, bo, hb, bt) = match bias {
                Some(bv) => {
                    let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                    (bm, bo, 1u32, bt)
                }
                None => (wm, 0u32, 0u32, None),
            };
            (xm, xo, xt, wm, wo, wt, bm, bo, hb, bt)
        };

        let out = self.pool.alloc_uninit(total * elem_size)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(n, "conv2d N")?;
        let c_in_u32 = to_u32(c_in, "conv2d C_in")?;
        let h_in_u32 = to_u32(h_in, "conv2d H_in")?;
        let w_in_u32 = to_u32(w_in, "conv2d W_in")?;
        let c_out_u32 = to_u32(c_out, "conv2d C_out")?;
        let kh_u32 = to_u32(k_h, "conv2d K_h")?;
        let kw_u32 = to_u32(k_w, "conv2d K_w")?;
        let ho_u32 = to_u32(h_out, "conv2d H_out")?;
        let wo_u32 = to_u32(w_out, "conv2d W_out")?;
        let sh_u32 = to_u32(params.stride[0], "conv2d sh")?;
        let sw_u32 = to_u32(params.stride[1], "conv2d sw")?;
        let ph_u32 = to_u32(params.padding[0], "conv2d ph")?;
        let pw_u32 = to_u32(params.padding[1], "conv2d pw")?;
        let dh_u32 = to_u32(params.dilation[0], "conv2d dh")?;
        let dw_u32 = to_u32(params.dilation[1], "conv2d dw")?;
        let grp_u32 = to_u32(params.groups, "conv2d groups")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "conv2d_fwd_float",
            CONV2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_bias)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, c_in_u32)?;
                ctx.set_arg_u32(k, 10, h_in_u32)?;
                ctx.set_arg_u32(k, 11, w_in_u32)?;
                ctx.set_arg_u32(k, 12, c_out_u32)?;
                ctx.set_arg_u32(k, 13, kh_u32)?;
                ctx.set_arg_u32(k, 14, kw_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sh_u32)?;
                ctx.set_arg_u32(k, 18, sw_u32)?;
                ctx.set_arg_u32(k, 19, ph_u32)?;
                ctx.set_arg_u32(k, 20, pw_u32)?;
                ctx.set_arg_u32(k, 21, dh_u32)?;
                ctx.set_arg_u32(k, 22, dw_u32)?;
                ctx.set_arg_u32(k, 23, grp_u32)?;
                ctx.set_arg_i32(k, 24, dtype_code)
            },
        )?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs 2D convolution backward natively on iGPU (`F32`/`F16`/`BF16`, zero atomics).
    pub fn run_conv2d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: Conv2dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let expected_go = validate_conv2d_backward(&grad_out, &x, &w, params)?;

        let n = x.shape.dims()[0];
        let c_in = x.shape.dims()[1];
        let h_in = x.shape.dims()[2];
        let w_in = x.shape.dims()[3];
        let c_out = w.shape.dims()[0];
        let k_h = w.shape.dims()[2];
        let k_w = w.shape.dims()[3];
        let h_out = expected_go.dims()[2];
        let w_out = expected_go.dims()[3];
        let x_numel = x.shape.numel();
        let w_numel = w.shape.numel();
        let go_numel = grad_out.shape.numel();

        if go_numel == 0 {
            let gx = self.pool.alloc_zeroed(x_numel * elem_size)?;
            let gw = self.pool.alloc_zeroed(w_numel * elem_size)?;
            let gb = if has_bias {
                Some(self.pool.alloc_zeroed(c_out * elem_size)?)
            } else {
                None
            };
            return Ok((gx, gw, gb, 0, true));
        }

        let _ = to_u32(go_numel, "conv2d_bwd go_numel")?;
        let n_u32 = to_u32(n, "conv2d_bwd N")?;
        let c_in_u32 = to_u32(c_in, "conv2d_bwd C_in")?;
        let h_in_u32 = to_u32(h_in, "conv2d_bwd H_in")?;
        let w_in_u32 = to_u32(w_in, "conv2d_bwd W_in")?;
        let c_out_u32 = to_u32(c_out, "conv2d_bwd C_out")?;
        let kh_u32 = to_u32(k_h, "conv2d_bwd K_h")?;
        let kw_u32 = to_u32(k_w, "conv2d_bwd K_w")?;
        let ho_u32 = to_u32(h_out, "conv2d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "conv2d_bwd W_out")?;
        let sh_u32 = to_u32(params.stride[0], "conv2d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[1], "conv2d_bwd sw")?;
        let ph_u32 = to_u32(params.padding[0], "conv2d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[1], "conv2d_bwd pw")?;
        let dh_u32 = to_u32(params.dilation[0], "conv2d_bwd dh")?;
        let dw_u32 = to_u32(params.dilation[1], "conv2d_bwd dw")?;
        let grp_u32 = to_u32(params.groups, "conv2d_bwd groups")?;

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        if x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(x_numel * elem_size)?;
            let gw = self.pool.alloc_zeroed(w_numel * elem_size)?;
            let mut total_cu = 0u64;
            let mut all_hit = true;
            let gb = if has_bias {
                let gb_buf = self.pool.alloc_uninit(c_out * elem_size)?;
                let gb_mem = require_raw_mem(&gb_buf)?;
                let spatial_u32 = to_u32(h_out * w_out, "conv2d_bwd spatial")?;
                let (cu_b, hit_b) = self.launch_cached_kernel(
                    "conv_bwd_bias_float",
                    CONV_BWD_BIAS_SRC,
                    &[c_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gb_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, n_u32)?;
                        ctx.set_arg_u32(k, 4, c_out_u32)?;
                        ctx.set_arg_u32(k, 5, spatial_u32)?;
                        ctx.set_arg_i32(k, 6, dtype_code)
                    },
                )?;
                total_cu += cu_b;
                all_hit &= hit_b;
                Some(gb_buf)
            } else {
                None
            };
            return Ok((gx, gw, gb, total_cu, all_hit));
        }

        let _ = to_u32(x_numel, "conv2d_bwd x_numel")?;
        let _ = to_u32(w_numel, "conv2d_bwd w_numel")?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let gx = self.pool.alloc_uninit(x_numel * elem_size)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv2d_bwd_x_float",
            CONV2D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, c_in_u32)?;
                ctx.set_arg_u32(k, 7, h_in_u32)?;
                ctx.set_arg_u32(k, 8, w_in_u32)?;
                ctx.set_arg_u32(k, 9, c_out_u32)?;
                ctx.set_arg_u32(k, 10, kh_u32)?;
                ctx.set_arg_u32(k, 11, kw_u32)?;
                ctx.set_arg_u32(k, 12, ho_u32)?;
                ctx.set_arg_u32(k, 13, wo_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, ph_u32)?;
                ctx.set_arg_u32(k, 17, pw_u32)?;
                ctx.set_arg_u32(k, 18, dh_u32)?;
                ctx.set_arg_u32(k, 19, dw_u32)?;
                ctx.set_arg_u32(k, 20, grp_u32)?;
                ctx.set_arg_i32(k, 21, dtype_code)
            },
        )?;

        let gw = self.pool.alloc_uninit(w_numel * elem_size)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv2d_bwd_w_float",
            CONV2D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, c_in_u32)?;
                ctx.set_arg_u32(k, 7, h_in_u32)?;
                ctx.set_arg_u32(k, 8, w_in_u32)?;
                ctx.set_arg_u32(k, 9, c_out_u32)?;
                ctx.set_arg_u32(k, 10, kh_u32)?;
                ctx.set_arg_u32(k, 11, kw_u32)?;
                ctx.set_arg_u32(k, 12, ho_u32)?;
                ctx.set_arg_u32(k, 13, wo_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, ph_u32)?;
                ctx.set_arg_u32(k, 17, pw_u32)?;
                ctx.set_arg_u32(k, 18, dh_u32)?;
                ctx.set_arg_u32(k, 19, dw_u32)?;
                ctx.set_arg_u32(k, 20, grp_u32)?;
                ctx.set_arg_i32(k, 21, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let gb_buf = self.pool.alloc_uninit(c_out * elem_size)?;
            let gb_mem = require_raw_mem(&gb_buf)?;
            let spatial_u32 = to_u32(h_out * w_out, "conv2d_bwd spatial")?;
            let (cu_b, hit_b) = self.launch_cached_kernel(
                "conv_bwd_bias_float",
                CONV_BWD_BIAS_SRC,
                &[c_out],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, gb_mem)?;
                    ctx.set_arg_u32(k, 2, go_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, c_out_u32)?;
                    ctx.set_arg_u32(k, 5, spatial_u32)?;
                    ctx.set_arg_i32(k, 6, dtype_code)
                },
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    /// Runs 2D max pooling forward natively on iGPU returning `(shape, values, i32_indices, compile_us, hit)`.
    pub fn run_max_pool2d(
        &self,
        x: TensorView<'_>,
        params: Pool2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool2d(&x, params)?;
        let n = x.shape.dims()[0];
        let c = x.shape.dims()[1];
        let h = x.shape.dims()[2];
        let w = x.shape.dims()[3];
        let h_out = out_shape.dims()[2];
        let w_out = out_shape.dims()[3];
        let planes = n * c;
        let total = out_shape.numel();
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }
        let _ = to_u32(total, "max_pool2d total")?;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(total * x.dtype.byte_size())?;
        let idxs = self.pool.alloc_uninit(total * 4)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "max_pool2d planes")?;
        let h_u32 = to_u32(h, "max_pool2d H")?;
        let w_u32 = to_u32(w, "max_pool2d W")?;
        let ho_u32 = to_u32(h_out, "max_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "max_pool2d W_out")?;
        let kh_u32 = to_u32(params.kernel_size[0], "max_pool2d kh")?;
        let kw_u32 = to_u32(params.kernel_size[1], "max_pool2d kw")?;
        let sh_u32 = to_u32(params.stride[0], "max_pool2d sh")?;
        let sw_u32 = to_u32(params.stride[1], "max_pool2d sw")?;
        let ph_u32 = to_u32(params.padding[0], "max_pool2d ph")?;
        let pw_u32 = to_u32(params.padding[1], "max_pool2d pw")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "max_pool2d_fwd_float",
            MAX_POOL2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, h_u32)?;
                ctx.set_arg_u32(k, 6, w_u32)?;
                ctx.set_arg_u32(k, 7, ho_u32)?;
                ctx.set_arg_u32(k, 8, wo_u32)?;
                ctx.set_arg_u32(k, 9, kh_u32)?;
                ctx.set_arg_u32(k, 10, kw_u32)?;
                ctx.set_arg_u32(k, 11, sh_u32)?;
                ctx.set_arg_u32(k, 12, sw_u32)?;
                ctx.set_arg_u32(k, 13, ph_u32)?;
                ctx.set_arg_u32(k, 14, pw_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, compile_us, hit))
    }

    /// Runs 2D max pooling backward natively on iGPU using portable `atomic_add_f32` accumulation
    /// with atomic out-of-bounds index verification.
    pub fn run_max_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_max_pool2d_backward(&grad_out, &indices, in_shape, grad_out.dtype)?;
        let h_in = in_shape.dims()[2];
        let w_in = in_shape.dims()[3];
        let h_out = grad_out.shape.dims()[2];
        let w_out = grad_out.shape.dims()[3];

        let in_numel = in_shape.numel();
        let total_out = grad_out.shape.numel();
        if total_out == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(in_numel * grad_out.dtype.byte_size())?,
                0,
                true,
            ));
        }
        let in_plane_size = h_in * w_in;
        if in_plane_size == 0 {
            return Err(FireError::OutOfBounds(
                "max_pool2d_backward index out of bounds for empty spatial plane".into(),
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let grad_in_f32 = self.pool.alloc_zeroed(in_numel * 4)?;
        let gi_mem = require_raw_mem(&grad_in_f32)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let total_u32 = to_u32(total_out, "max_pool2d_bwd total_out")?;
        let out_ps_u32 = to_u32(h_out * w_out, "max_pool2d_bwd out_plane_size")?;
        let in_ps_u32 = to_u32(in_plane_size, "max_pool2d_bwd in_plane_size")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_pool2d_bwd_f32",
            MAX_POOL2D_BWD_F32_SRC,
            &[total_out],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gi_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, out_ps_u32)?;
                ctx.set_arg_u32(k, 8, in_ps_u32)?;
                ctx.set_arg_i32(k, 9, 0)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "max_pool2d_backward index out of bounds for plane size {in_plane_size}"
            )));
        }

        if grad_out.dtype == DType::F32 {
            return Ok((grad_in_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_in_f32, in_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    /// Runs 2D average pooling forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_avg_pool2d(
        &self,
        x: TensorView<'_>,
        params: Pool2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool2d(&x, params)?;
        let n = x.shape.dims()[0];
        let c = x.shape.dims()[1];
        let h = x.shape.dims()[2];
        let w = x.shape.dims()[3];
        let h_out = out_shape.dims()[2];
        let w_out = out_shape.dims()[3];
        let planes = n * c;
        let total = out_shape.numel();
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "avg_pool2d total")?;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(total * x.dtype.byte_size())?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "avg_pool2d planes")?;
        let h_u32 = to_u32(h, "avg_pool2d H")?;
        let w_u32 = to_u32(w, "avg_pool2d W")?;
        let ho_u32 = to_u32(h_out, "avg_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "avg_pool2d W_out")?;
        let kh_u32 = to_u32(params.kernel_size[0], "avg_pool2d kh")?;
        let kw_u32 = to_u32(params.kernel_size[1], "avg_pool2d kw")?;
        let sh_u32 = to_u32(params.stride[0], "avg_pool2d sh")?;
        let sw_u32 = to_u32(params.stride[1], "avg_pool2d sw")?;
        let ph_u32 = to_u32(params.padding[0], "avg_pool2d ph")?;
        let pw_u32 = to_u32(params.padding[1], "avg_pool2d pw")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (compile_us, hit) = self.launch_cached_kernel(
            "avg_pool2d_fwd_float",
            AVG_POOL2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, h_u32)?;
                ctx.set_arg_u32(k, 5, w_u32)?;
                ctx.set_arg_u32(k, 6, ho_u32)?;
                ctx.set_arg_u32(k, 7, wo_u32)?;
                ctx.set_arg_u32(k, 8, kh_u32)?;
                ctx.set_arg_u32(k, 9, kw_u32)?;
                ctx.set_arg_u32(k, 10, sh_u32)?;
                ctx.set_arg_u32(k, 11, sw_u32)?;
                ctx.set_arg_u32(k, 12, ph_u32)?;
                ctx.set_arg_u32(k, 13, pw_u32)?;
                ctx.set_arg_u32(k, 14, cip_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs 2D average pooling backward natively on iGPU (`F32`/`F16`/`BF16`, zero atomics).
    pub fn run_avg_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        params: Pool2dParams,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let out_shape = validate_avg_pool2d_backward(&grad_out, in_shape, params)?;
        let n = in_shape.dims()[0];
        let c = in_shape.dims()[1];
        let h = in_shape.dims()[2];
        let w = in_shape.dims()[3];
        let h_out = out_shape.dims()[2];
        let w_out = out_shape.dims()[3];
        let planes = n * c;

        let in_numel = in_shape.numel();
        if in_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if grad_out.shape.numel() == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(in_numel * grad_out.dtype.byte_size())?,
                0,
                true,
            ));
        }
        let _ = to_u32(in_numel, "avg_pool2d_bwd in_numel")?;

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self
            .pool
            .alloc_uninit(in_numel * grad_out.dtype.byte_size())?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "avg_pool2d_bwd planes")?;
        let h_u32 = to_u32(h, "avg_pool2d_bwd H")?;
        let w_u32 = to_u32(w, "avg_pool2d_bwd W")?;
        let ho_u32 = to_u32(h_out, "avg_pool2d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "avg_pool2d_bwd W_out")?;
        let kh_u32 = to_u32(params.kernel_size[0], "avg_pool2d_bwd kh")?;
        let kw_u32 = to_u32(params.kernel_size[1], "avg_pool2d_bwd kw")?;
        let sh_u32 = to_u32(params.stride[0], "avg_pool2d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[1], "avg_pool2d_bwd sw")?;
        let ph_u32 = to_u32(params.padding[0], "avg_pool2d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[1], "avg_pool2d_bwd pw")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (compile_us, hit) = self.launch_cached_kernel(
            "avg_pool2d_bwd_float",
            AVG_POOL2D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, h_u32)?;
                ctx.set_arg_u32(k, 5, w_u32)?;
                ctx.set_arg_u32(k, 6, ho_u32)?;
                ctx.set_arg_u32(k, 7, wo_u32)?;
                ctx.set_arg_u32(k, 8, kh_u32)?;
                ctx.set_arg_u32(k, 9, kw_u32)?;
                ctx.set_arg_u32(k, 10, sh_u32)?;
                ctx.set_arg_u32(k, 11, sw_u32)?;
                ctx.set_arg_u32(k, 12, ph_u32)?;
                ctx.set_arg_u32(k, 13, pw_u32)?;
                ctx.set_arg_u32(k, 14, cip_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;
        Ok((grad_in, compile_us, hit))
    }

    /// Runs constant N-D padding (PyTorch last-dim-first pairs, including negative crop) natively on iGPU.
    pub fn run_pad(
        &self,
        x: TensorView<'_>,
        pad: &[isize],
        value: f32,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_pad(&x, pad)?;
        let rank = x.shape.rank();
        let in_dims = x.shape.dims();
        let out_dims = out_shape.dims();
        let mut pad_left = vec![0isize; rank];
        for p in 0..(pad.len() / 2) {
            let dim_idx = rank - 1 - p;
            pad_left[dim_idx] = pad[2 * p];
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if x.shape.numel() == 0 {
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, value)?;
            return Ok((out_shape, out, cu, hit));
        }

        let src_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, src_buf.len())?;
        let x_mem = require_raw_mem(src_buf)?;
        let x_off = to_u32(x.offset, "pad x_off")?;
        let out = self.pool.alloc_uninit(out_numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let out_n_u32 = to_u32(out_numel, "pad out_numel")?;
        let rank_u32 = to_u32(rank, "pad rank")?;

        if rank <= 8 {
            let od8 = pack_u32_8(out_dims, "pad out_dims")?;
            let id8 = pack_u32_8(in_dims, "pad in_dims")?;
            let is8 = pack_u32_8(x.strides.as_slice(), "pad in_strides")?;
            let mut pl8 = [0i32; 8];
            for (slot, &v) in pl8.iter_mut().zip(pad_left.iter()) {
                *slot = to_i32(v, "pad left")?;
            }
            let (compile_us, hit) = self.launch_cached_kernel(
                "pad_const_float",
                PAD_CONST_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, out_n_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_f32(k, 5, value)?;
                    ctx.set_arg_i32(k, 6, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (7 + i) as u32, od8[i])?;
                        ctx.set_arg_u32(k, (15 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (23 + i) as u32, is8[i])?;
                        ctx.set_arg_i32(k, (31 + i) as u32, pl8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out_shape, out, compile_us, hit));
        }

        let mut meta_bytes = Vec::with_capacity(rank * 16);
        for &d in out_dims {
            meta_bytes.extend_from_slice(&to_i32(d as isize, "pad_nd od")?.to_le_bytes());
        }
        for &d in in_dims {
            meta_bytes.extend_from_slice(&to_i32(d as isize, "pad_nd id")?.to_le_bytes());
        }
        for &s in x.strides.as_slice() {
            meta_bytes.extend_from_slice(&to_i32(s as isize, "pad_nd is")?.to_le_bytes());
        }
        for &pl in &pad_left {
            meta_bytes.extend_from_slice(&to_i32(pl, "pad_nd pl")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (compile_us, hit) = self.launch_cached_kernel(
            "pad_const_nd_float",
            PAD_CONST_ND_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, out_n_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_f32(k, 6, value)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        drop(meta_buf);
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs fused `RMSNorm` backward natively on iGPU returning `(grad_x, Option<grad_weight>, compile_us, hit)`.
    pub fn run_rms_norm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        eps: f32,
    ) -> FireResult<(IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let d = validate_rms_norm_backward(&grad_out, &x, weight.as_ref())?;

        let numel = x.shape.numel();
        if numel == 0 || d == 0 {
            let gx = self.pool.alloc_zeroed(numel * elem_size)?;
            let gw = match weight {
                Some(_) => Some(self.pool.alloc_zeroed(d * elem_size)?),
                None => None,
            };
            return Ok((gx, gw, 0, true));
        }

        let rows = numel / d;
        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, has_weight, _wt) = match weight {
            Some(w) => {
                let (wm, wo, wt) = self.ensure_contiguous_igpu(w)?;
                (wm, wo, 1u32, wt)
            }
            None => (x_mem, 0u32, 0u32, None),
        };

        let grad_x = self.pool.alloc_uninit(numel * elem_size)?;
        let gx_mem = require_raw_mem(&grad_x)?;
        let inv_rms_buf = self.pool.alloc_uninit(rows * 4)?;
        let inv_rms_mem = require_raw_mem(&inv_rms_buf)?;
        let rows_u32 = to_u32(rows, "rms_norm_bwd rows")?;
        let d_u32 = to_u32(d, "rms_norm_bwd d")?;

        let (cu_x, hit_x) = self.launch_cached_kernel(
            "rms_norm_bwd_x_float",
            RMS_NORM_BWD_X_SRC,
            &[rows],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, w_mem)?;
                ctx.set_arg_mem(k, 3, gx_mem)?;
                ctx.set_arg_mem(k, 4, inv_rms_mem)?;
                ctx.set_arg_u32(k, 5, go_off)?;
                ctx.set_arg_u32(k, 6, x_off)?;
                ctx.set_arg_u32(k, 7, w_off)?;
                ctx.set_arg_u32(k, 8, has_weight)?;
                ctx.set_arg_u32(k, 9, rows_u32)?;
                ctx.set_arg_u32(k, 10, d_u32)?;
                ctx.set_arg_f32(k, 11, eps)?;
                ctx.set_arg_i32(k, 12, dtype_code)
            },
        )?;

        let mut total_cu = cu_x;
        let mut all_hit = hit_x;
        let grad_w = if weight.is_some() {
            let gw = self.pool.alloc_uninit(d * elem_size)?;
            let gw_mem = require_raw_mem(&gw)?;
            let (cu_w, hit_w) = self.launch_cached_kernel(
                "rms_norm_bwd_w_float",
                RMS_NORM_BWD_W_SRC,
                &[d],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, x_mem)?;
                    ctx.set_arg_mem(k, 2, inv_rms_mem)?;
                    ctx.set_arg_mem(k, 3, gw_mem)?;
                    ctx.set_arg_u32(k, 4, go_off)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, rows_u32)?;
                    ctx.set_arg_u32(k, 7, d_u32)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            total_cu += cu_w;
            all_hit &= hit_w;
            Some(gw)
        } else {
            None
        };
        drop(inv_rms_buf);
        Ok((grad_x, grad_w, total_cu, all_hit))
    }

    /// Runs `LayerNorm` along the last dimension natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_layer_norm(
        &self,
        x: TensorView<'_>,
        weight: TensorView<'_>,
        bias: TensorView<'_>,
        eps: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        if x.dtype != weight.dtype || x.dtype != bias.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "LayerNorm dtype mismatch: {}, {}, {}",
                x.dtype, weight.dtype, bias.dtype
            )));
        }
        let Some(&d) = x.shape.dims().last() else {
            return Err(FireError::ShapeMismatch(
                "LayerNorm requires input rank >= 1".into(),
            ));
        };
        if weight.shape.dims() != [d] || bias.shape.dims() != [d] {
            return Err(FireError::ShapeMismatch(format!(
                "LayerNorm weight {} and bias {} must match last dim [{d}]",
                weight.shape, bias.shape
            )));
        }
        let numel = x.shape.numel();
        if numel == 0 || d == 0 {
            return Ok((self.pool.alloc_zeroed(numel * elem_size)?, 0, true));
        }

        let rows = numel / d;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(weight)?;
        let (b_mem, b_off, _bt) = self.ensure_contiguous_igpu(bias)?;
        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let rows_u32 = to_u32(rows, "layer_norm rows")?;
        let d_u32 = to_u32(d, "layer_norm d")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "layer_norm_fwd_float",
            LAYER_NORM_FWD_SRC,
            &[rows],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, rows_u32)?;
                ctx.set_arg_u32(k, 8, d_u32)?;
                ctx.set_arg_f32(k, 9, eps)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((out, compile_us, hit))
    }

    /// Runs fused `LayerNorm` backward natively on iGPU returning `(grad_x, grad_w, grad_b, compile_us, hit)`.
    pub fn run_layer_norm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        weight: TensorView<'_>,
        eps: f32,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let d = validate_layer_norm_backward(&grad_out, &x, &weight)?;

        let numel = x.shape.numel();
        if numel == 0 || d == 0 {
            return Ok((
                self.pool.alloc_zeroed(numel * elem_size)?,
                self.pool.alloc_zeroed(d * elem_size)?,
                self.pool.alloc_zeroed(d * elem_size)?,
                0,
                true,
            ));
        }

        let rows = numel / d;
        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(weight)?;

        let grad_x = self.pool.alloc_uninit(numel * elem_size)?;
        let gx_mem = require_raw_mem(&grad_x)?;
        let mean_buf = self.pool.alloc_uninit(rows * 4)?;
        let mean_mem = require_raw_mem(&mean_buf)?;
        let inv_std_buf = self.pool.alloc_uninit(rows * 4)?;
        let inv_std_mem = require_raw_mem(&inv_std_buf)?;
        let rows_u32 = to_u32(rows, "layer_norm_bwd rows")?;
        let d_u32 = to_u32(d, "layer_norm_bwd d")?;

        let (cu_x, hit_x) = self.launch_cached_kernel(
            "layer_norm_bwd_x_float",
            LAYER_NORM_BWD_X_SRC,
            &[rows],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, w_mem)?;
                ctx.set_arg_mem(k, 3, gx_mem)?;
                ctx.set_arg_mem(k, 4, mean_mem)?;
                ctx.set_arg_mem(k, 5, inv_std_mem)?;
                ctx.set_arg_u32(k, 6, go_off)?;
                ctx.set_arg_u32(k, 7, x_off)?;
                ctx.set_arg_u32(k, 8, w_off)?;
                ctx.set_arg_u32(k, 9, rows_u32)?;
                ctx.set_arg_u32(k, 10, d_u32)?;
                ctx.set_arg_f32(k, 11, eps)?;
                ctx.set_arg_i32(k, 12, dtype_code)
            },
        )?;

        let grad_w = self.pool.alloc_uninit(d * elem_size)?;
        let gw_mem = require_raw_mem(&grad_w)?;
        let grad_b = self.pool.alloc_uninit(d * elem_size)?;
        let gb_mem = require_raw_mem(&grad_b)?;
        let (cu_wb, hit_wb) = self.launch_cached_kernel(
            "layer_norm_bwd_wb_float",
            LAYER_NORM_BWD_WB_SRC,
            &[d],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, mean_mem)?;
                ctx.set_arg_mem(k, 3, inv_std_mem)?;
                ctx.set_arg_mem(k, 4, gw_mem)?;
                ctx.set_arg_mem(k, 5, gb_mem)?;
                ctx.set_arg_u32(k, 6, go_off)?;
                ctx.set_arg_u32(k, 7, x_off)?;
                ctx.set_arg_u32(k, 8, rows_u32)?;
                ctx.set_arg_u32(k, 9, d_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        drop((mean_buf, inv_std_buf));
        Ok((grad_x, grad_w, grad_b, cu_x + cu_wb, hit_x && hit_wb))
    }

    /// Runs embedding lookup natively on iGPU (`F32`/`F16`/`BF16`, `I32`/`I64` indices) with atomic OOB checking.
    pub fn run_embedding(
        &self,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(weight.dtype)?;
        let is_i64 = index_is_i64(indices.dtype, "embedding")?;
        let (vocab, dim, out_shape) = validate_embedding(&weight, &indices)?;

        let n_indices = indices.shape.numel();
        if n_indices == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if vocab == 0 {
            return Err(FireError::OutOfBounds(
                "Embedding index out of bounds for empty vocab size 0".into(),
            ));
        }

        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let (w_mem, w_off, _wt) = if dim > 0 {
            self.ensure_contiguous_igpu(weight)?
        } else {
            (idx_mem, 0u32, None)
        };
        let out = self
            .pool
            .alloc_uninit(n_indices * dim * weight.dtype.byte_size())?;
        let out_mem = if dim > 0 {
            require_raw_mem(&out)?
        } else {
            idx_mem
        };

        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;
        let n_idx_u32 = to_u32(n_indices, "embedding n_indices")?;
        let vocab_u32 = to_u32(vocab, "embedding vocab")?;
        let dim_u32 = to_u32(dim, "embedding dim")?;
        let global_n = n_indices * dim.max(1);
        let _ = to_u32(global_n, "embedding global_n")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "embedding_fwd_float",
            EMBEDDING_FWD_SRC,
            &[global_n],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, w_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, n_idx_u32)?;
                ctx.set_arg_u32(k, 7, vocab_u32)?;
                ctx.set_arg_u32(k, 8, dim_u32)?;
                ctx.set_arg_i32(k, 9, is_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "Embedding index out of bounds for vocab size {vocab}"
            )));
        }
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs embedding backward natively on iGPU using `atomic_add_f32` accumulation + atomic OOB checking.
    pub fn run_embedding_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        vocab_size: usize,
        embed_dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let is_i64 = index_is_i64(indices.dtype, "embedding_backward")?;
        let gw_numel = validate_embedding_backward(&grad_out, &indices, vocab_size, embed_dim)?;
        let n_indices = indices.shape.numel();
        if n_indices == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(gw_numel * grad_out.dtype.byte_size())?,
                0,
                true,
            ));
        }
        if vocab_size == 0 {
            return Err(FireError::OutOfBounds(
                "embedding_backward index out of bounds for vocab_size 0".into(),
            ));
        }

        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let (go_mem, go_off, _got) = if embed_dim > 0 {
            self.ensure_contiguous_igpu(grad_out)?
        } else {
            (idx_mem, 0u32, None)
        };
        let grad_w_f32 = if embed_dim > 0 {
            Some(self.pool.alloc_zeroed(gw_numel * 4)?)
        } else {
            None
        };
        let gw_mem = match &grad_w_f32 {
            Some(buf) => require_raw_mem(buf)?,
            None => idx_mem,
        };
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_idx_u32 = to_u32(n_indices, "embedding_bwd n_indices")?;
        let vocab_u32 = to_u32(vocab_size, "embedding_bwd vocab")?;
        let dim_u32 = to_u32(embed_dim, "embedding_bwd dim")?;
        let global_n = n_indices * embed_dim.max(1);
        let _ = to_u32(global_n, "embedding_bwd global_n")?;

        let (cu, hit) = self.launch_cached_kernel(
            "embedding_bwd_f32",
            EMBEDDING_BWD_F32_SRC,
            &[global_n],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, n_idx_u32)?;
                ctx.set_arg_u32(k, 7, vocab_u32)?;
                ctx.set_arg_u32(k, 8, dim_u32)?;
                ctx.set_arg_i32(k, 9, is_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "embedding_backward index out of bounds for vocab size {vocab_size}"
            )));
        }

        let Some(grad_w_f32) = grad_w_f32 else {
            return Ok((self.pool.alloc_zeroed(0)?, cu, hit));
        };
        if grad_out.dtype == DType::F32 {
            return Ok((grad_w_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_w_f32, gw_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    /// Runs mean cross-entropy loss natively on iGPU (`F32`/`F16`/`BF16`, `I32` targets).
    pub fn run_cross_entropy(
        &self,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
    ) -> FireResult<(f32, u64, bool)> {
        let dtype_code = float_dtype_code(logits.dtype)?;
        let (n, v) = validate_cross_entropy(&logits, &targets)?;
        let (l_mem, l_off, _lt) = self.ensure_contiguous_igpu(logits)?;
        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;

        let row_loss = self.pool.alloc_uninit(n * 4)?;
        let row_valid = self.pool.alloc_uninit(n * 4)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let rl_mem = require_raw_mem(&row_loss)?;
        let rv_mem = require_raw_mem(&row_valid)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(n, "ce N")?;
        let v_u32 = to_u32(v, "ce V")?;
        let wg_v = self.reduce_wg_size(v);

        let (cu1, hit1) = self.launch_cached_kernel(
            "ce_fwd_rows_float",
            CE_FWD_ROWS_SRC,
            &[n * wg_v],
            Some(&[wg_v]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, l_mem)?;
                ctx.set_arg_mem(k, 1, t_mem)?;
                ctx.set_arg_mem(k, 2, rl_mem)?;
                ctx.set_arg_mem(k, 3, rv_mem)?;
                ctx.set_arg_mem(k, 4, oob_mem)?;
                ctx.set_arg_u32(k, 5, l_off)?;
                ctx.set_arg_u32(k, 6, t_off)?;
                ctx.set_arg_u32(k, 7, n_u32)?;
                ctx.set_arg_u32(k, 8, v_u32)?;
                ctx.set_arg_u32(k, 9, 0)?;
                ctx.set_arg_i64(k, 10, -100)?;
                ctx.set_arg_f32(k, 11, 0.0)?;
                ctx.set_arg_i32(k, 12, 0)?;
                ctx.set_arg_i32(k, 13, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy target out of bounds for vocab size {v}"
            )));
        }

        let out_scalar = self.pool.alloc_uninit(4)?;
        let out_mem = require_raw_mem(&out_scalar)?;
        let wg_n = self.reduce_wg_size(n);
        let (cu2, hit2) = self.launch_cached_kernel(
            "ce_reduce_loss_float",
            CE_REDUCE_LOSS_SRC,
            &[wg_n],
            Some(&[wg_n]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, rl_mem)?;
                ctx.set_arg_mem(k, 1, rv_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, 1)?;
                ctx.set_arg_i32(k, 5, 0)
            },
        )?;

        let loss = self.pool.read_f32_scalar(&out_scalar)?;
        Ok((loss, cu1 + cu2, hit1 && hit2))
    }

    /// Runs mean cross-entropy backward natively on iGPU (`F32`/`F16`/`BF16`, `I32` targets).
    pub fn run_cross_entropy_backward(
        &self,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        grad_loss: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(logits.dtype)?;
        let (n, v) = validate_cross_entropy(&logits, &targets)?;
        let (l_mem, l_off, _lt) = self.ensure_contiguous_igpu(logits)?;
        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;

        let grad_logits = self.pool.alloc_uninit(n * v * logits.dtype.byte_size())?;
        let gl_mem = require_raw_mem(&grad_logits)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(n, "ce_bwd N")?;
        let v_u32 = to_u32(v, "ce_bwd V")?;
        let wg_v = self.reduce_wg_size(v);

        let (cu, hit) = self.launch_cached_kernel(
            "ce_bwd_rows_float",
            CE_BWD_ROWS_SRC,
            &[n * wg_v],
            Some(&[wg_v]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, l_mem)?;
                ctx.set_arg_mem(k, 1, l_mem)?;
                ctx.set_arg_mem(k, 2, t_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_mem(k, 4, gl_mem)?;
                ctx.set_arg_mem(k, 5, oob_mem)?;
                ctx.set_arg_u32(k, 6, 0)?;
                ctx.set_arg_u32(k, 7, l_off)?;
                ctx.set_arg_u32(k, 8, t_off)?;
                ctx.set_arg_u32(k, 9, n_u32)?;
                ctx.set_arg_u32(k, 10, v_u32)?;
                ctx.set_arg_u32(k, 11, 1)?;
                ctx.set_arg_u32(k, 12, 1)?;
                ctx.set_arg_f32(k, 13, grad_loss)?;
                ctx.set_arg_u32(k, 14, 0)?;
                ctx.set_arg_i64(k, 15, -100)?;
                ctx.set_arg_f32(k, 16, 0.0)?;
                ctx.set_arg_i32(k, 17, 0)?;
                ctx.set_arg_i32(k, 18, dtype_code)?;
                ctx.set_arg_f32(k, 19, 1.0)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy_backward target out of bounds for vocab size {v}"
            )));
        }
        Ok((grad_logits, cu, hit))
    }

    /// Runs extended cross-entropy (`ignore_index`, `reduction`, `label_smoothing`) natively on iGPU.
    pub fn run_cross_entropy_ext(
        &self,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(logits.dtype)?;
        let is_i64 = index_is_i64(targets.dtype, "cross_entropy_ext")?;
        let (n, v) = validate_cross_entropy_ext(&logits, &targets, opts)?;

        let out_shape = match opts.reduction {
            ReductionMode::None => Shape::new(&[n]),
            ReductionMode::Mean | ReductionMode::Sum => Shape::scalar(),
        };
        if n == 0 {
            return match opts.reduction {
                ReductionMode::None => Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true)),
                ReductionMode::Sum => {
                    let (buf, cu, hit) = self.fill_float_buf(1, logits.dtype, 0.0)?;
                    Ok((out_shape, buf, cu, hit))
                }
                ReductionMode::Mean => {
                    let (buf, cu, hit) = self.fill_float_buf(1, logits.dtype, f32::NAN)?;
                    Ok((out_shape, buf, cu, hit))
                }
            };
        }

        let (l_mem, l_off, _lt) = self.ensure_contiguous_igpu(logits)?;
        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;

        let row_loss = self.pool.alloc_uninit(n * 4)?;
        let row_valid = self.pool.alloc_uninit(n * 4)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let rl_mem = require_raw_mem(&row_loss)?;
        let rv_mem = require_raw_mem(&row_valid)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(n, "ce_ext N")?;
        let v_u32 = to_u32(v, "ce_ext V")?;
        let wg_v = self.reduce_wg_size(v);

        let (cu1, hit1) = self.launch_cached_kernel(
            "ce_fwd_rows_float",
            CE_FWD_ROWS_SRC,
            &[n * wg_v],
            Some(&[wg_v]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, l_mem)?;
                ctx.set_arg_mem(k, 1, t_mem)?;
                ctx.set_arg_mem(k, 2, rl_mem)?;
                ctx.set_arg_mem(k, 3, rv_mem)?;
                ctx.set_arg_mem(k, 4, oob_mem)?;
                ctx.set_arg_u32(k, 5, l_off)?;
                ctx.set_arg_u32(k, 6, t_off)?;
                ctx.set_arg_u32(k, 7, n_u32)?;
                ctx.set_arg_u32(k, 8, v_u32)?;
                ctx.set_arg_u32(k, 9, 1)?;
                ctx.set_arg_i64(k, 10, opts.ignore_index)?;
                ctx.set_arg_f32(k, 11, opts.label_smoothing)?;
                ctx.set_arg_i32(k, 12, is_i64)?;
                ctx.set_arg_i32(k, 13, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy_ext target out of bounds for vocab size {v}"
            )));
        }

        match opts.reduction {
            ReductionMode::None => {
                if logits.dtype == DType::F32 {
                    Ok((out_shape, row_loss, cu1, hit1))
                } else {
                    let (casted, cu2, hit2) = self.cast_f32_to_dtype(&row_loss, n, logits.dtype)?;
                    Ok((out_shape, casted, cu1 + cu2, hit1 && hit2))
                }
            }
            ReductionMode::Mean | ReductionMode::Sum => {
                let is_mean = u32::from(opts.reduction == ReductionMode::Mean);
                let out = self.pool.alloc_uninit(logits.dtype.byte_size())?;
                let out_mem = require_raw_mem(&out)?;
                let wg_n = self.reduce_wg_size(n);
                let (cu2, hit2) = self.launch_cached_kernel(
                    "ce_reduce_loss_float",
                    CE_REDUCE_LOSS_SRC,
                    &[wg_n],
                    Some(&[wg_n]),
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, rl_mem)?;
                        ctx.set_arg_mem(k, 1, rv_mem)?;
                        ctx.set_arg_mem(k, 2, out_mem)?;
                        ctx.set_arg_u32(k, 3, n_u32)?;
                        ctx.set_arg_u32(k, 4, is_mean)?;
                        ctx.set_arg_i32(k, 5, dtype_code)
                    },
                )?;
                Ok((out_shape, out, cu1 + cu2, hit1 && hit2))
            }
        }
    }

    /// Runs extended cross-entropy backward natively on iGPU (`ignore_index`, `reduction`, `label_smoothing`).
    pub fn run_cross_entropy_ext_backward(
        &self,
        grad_out: TensorView<'_>,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_cross_entropy_ext_backward_scaled(grad_out, logits, targets, opts, 1.0)
    }

    /// Runs extended cross-entropy backward natively on iGPU multiplying each valid row's gradient
    /// scale by `scale` in `f32` op-math (avoiding `F16`/`BF16` precision loss in chunked CE).
    pub fn run_cross_entropy_ext_backward_scaled(
        &self,
        grad_out: TensorView<'_>,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
        scale: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(logits.dtype)?;
        let is_i64 = index_is_i64(targets.dtype, "cross_entropy_ext_backward")?;
        let (n, v) = validate_cross_entropy_ext_backward(&grad_out, &logits, &targets, opts)?;

        if n == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (l_mem, l_off, _lt) = self.ensure_contiguous_igpu(logits)?;
        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;

        let n_u32 = to_u32(n, "ce_ext_bwd N")?;
        let v_u32 = to_u32(v, "ce_ext_bwd V")?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;
        let valid_count_buf = self.pool.alloc_zeroed(4)?;
        let vc_mem = require_raw_mem(&valid_count_buf)?;

        let mut total_cu = 0u64;
        let mut all_hit = true;
        if opts.reduction == ReductionMode::Mean {
            let wg_n = self.reduce_wg_size(n);
            let (cu_c, hit_c) = self.launch_cached_kernel(
                "ce_count_valid",
                CE_COUNT_VALID_SRC,
                &[wg_n],
                Some(&[wg_n]),
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, t_mem)?;
                    ctx.set_arg_mem(k, 1, vc_mem)?;
                    ctx.set_arg_mem(k, 2, oob_mem)?;
                    ctx.set_arg_u32(k, 3, t_off)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, v_u32)?;
                    ctx.set_arg_u32(k, 6, 1)?;
                    ctx.set_arg_i64(k, 7, opts.ignore_index)?;
                    ctx.set_arg_i32(k, 8, is_i64)
                },
            )?;
            total_cu += cu_c;
            all_hit &= hit_c;
            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "cross_entropy_ext_backward target out of bounds for vocab size {v}"
                )));
            }
        }

        let red_mode: u32 = match opts.reduction {
            ReductionMode::None => 0,
            ReductionMode::Mean => 1,
            ReductionMode::Sum => 2,
        };
        let grad_logits = self.pool.alloc_uninit(n * v * logits.dtype.byte_size())?;
        let gl_mem = require_raw_mem(&grad_logits)?;
        let wg_v = self.reduce_wg_size(v);

        let (cu_b, hit_b) = self.launch_cached_kernel(
            "ce_bwd_rows_float",
            CE_BWD_ROWS_SRC,
            &[n * wg_v],
            Some(&[wg_v]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, l_mem)?;
                ctx.set_arg_mem(k, 2, t_mem)?;
                ctx.set_arg_mem(k, 3, vc_mem)?;
                ctx.set_arg_mem(k, 4, gl_mem)?;
                ctx.set_arg_mem(k, 5, oob_mem)?;
                ctx.set_arg_u32(k, 6, go_off)?;
                ctx.set_arg_u32(k, 7, l_off)?;
                ctx.set_arg_u32(k, 8, t_off)?;
                ctx.set_arg_u32(k, 9, n_u32)?;
                ctx.set_arg_u32(k, 10, v_u32)?;
                ctx.set_arg_u32(k, 11, red_mode)?;
                ctx.set_arg_u32(k, 12, 0)?;
                ctx.set_arg_f32(k, 13, 0.0)?;
                ctx.set_arg_u32(k, 14, 1)?;
                ctx.set_arg_i64(k, 15, opts.ignore_index)?;
                ctx.set_arg_f32(k, 16, opts.label_smoothing)?;
                ctx.set_arg_i32(k, 17, is_i64)?;
                ctx.set_arg_i32(k, 18, dtype_code)?;
                ctx.set_arg_f32(k, 19, scale)
            },
        )?;
        total_cu += cu_b;
        all_hit &= hit_b;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy_ext_backward target out of bounds for vocab size {v}"
            )));
        }
        Ok((grad_logits, total_cu, all_hit))
    }

    /// Runs `O(T)` Flash-style SDPA forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_sdpa(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        is_causal: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let (out, _lse, cu, hit) = self.run_sdpa_ext(
            q,
            k,
            v,
            SdpaOpts {
                is_causal,
                enable_gqa: false,
                window_size: None,
                scale: None,
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `O(T)` Flash-style SDPA with GQA, sliding window, and custom scale natively on iGPU,
    /// returning `(out [B, H_q, T_q, D_v], lse [B, H_q, T_q] F32, compile_us, hit)`.
    pub fn run_sdpa_ext(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        opts: SdpaOpts,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(q.dtype)?;
        let elem_size = q.dtype.byte_size();
        let (b, h_q, h_kv, t_q, t_k, d, d_v) = validate_sdpa_ext(&q, &k, &v, opts)?;
        let window_size = match opts.window_size {
            None => 0u32,
            Some(w) => to_u32(w, "sdpa window_size")?,
        };
        let scale = opts.scale.unwrap_or(1.0 / (d as f32).sqrt());

        let total_rows = b * h_q * t_q;
        let out_numel = total_rows * d_v;
        if total_rows == 0 || d_v == 0 {
            let out = self.pool.alloc_zeroed(out_numel * elem_size)?;
            let (lse, cu, hit) = if total_rows == 0 {
                (self.pool.alloc_zeroed(0)?, 0, true)
            } else {
                self.fill_float_buf(total_rows, DType::F32, f32::NEG_INFINITY)?
            };
            return Ok((out, lse, cu, hit));
        }
        if t_k == 0 {
            let out = self.pool.alloc_zeroed(out_numel * elem_size)?;
            let (lse, cu, hit) = self.fill_float_buf(total_rows, DType::F32, f32::NEG_INFINITY)?;
            return Ok((out, lse, cu, hit));
        }
        let _ = to_u32(total_rows, "sdpa total_rows")?;

        let (q_mem, q_off, _qt) = self.ensure_contiguous_igpu(q)?;
        let (k_mem, k_off, _kt) = self.ensure_contiguous_igpu(k)?;
        let (v_mem, v_off, _vt) = self.ensure_contiguous_igpu(v)?;

        let out = self.pool.alloc_uninit(out_numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let lse = self.pool.alloc_uninit(total_rows * 4)?;
        let lse_mem = require_raw_mem(&lse)?;

        let b_u32 = to_u32(b, "sdpa B")?;
        let hq_u32 = to_u32(h_q, "sdpa H_q")?;
        let hkv_u32 = to_u32(h_kv, "sdpa H_kv")?;
        let tq_u32 = to_u32(t_q, "sdpa T_q")?;
        let tk_u32 = to_u32(t_k, "sdpa T_k")?;
        let d_u32 = to_u32(d, "sdpa D")?;
        let dv_u32 = to_u32(d_v, "sdpa D_v")?;
        let causal_u32 = u32::from(opts.is_causal);
        let wg = self.reduce_wg_size(d.max(d_v));

        let (compile_us, hit) = self.launch_cached_kernel(
            "sdpa_ext_fwd_float",
            SDPA_EXT_FWD_SRC,
            &[total_rows * wg],
            Some(&[wg]),
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, q_mem)?;
                ctx.set_arg_mem(kh, 1, k_mem)?;
                ctx.set_arg_mem(kh, 2, v_mem)?;
                ctx.set_arg_mem(kh, 3, out_mem)?;
                ctx.set_arg_mem(kh, 4, lse_mem)?;
                ctx.set_arg_u32(kh, 5, q_off)?;
                ctx.set_arg_u32(kh, 6, k_off)?;
                ctx.set_arg_u32(kh, 7, v_off)?;
                ctx.set_arg_u32(kh, 8, b_u32)?;
                ctx.set_arg_u32(kh, 9, hq_u32)?;
                ctx.set_arg_u32(kh, 10, hkv_u32)?;
                ctx.set_arg_u32(kh, 11, tq_u32)?;
                ctx.set_arg_u32(kh, 12, tk_u32)?;
                ctx.set_arg_u32(kh, 13, d_u32)?;
                ctx.set_arg_u32(kh, 14, dv_u32)?;
                ctx.set_arg_u32(kh, 15, causal_u32)?;
                ctx.set_arg_u32(kh, 16, window_size)?;
                ctx.set_arg_f32(kh, 17, scale)?;
                ctx.set_arg_i32(kh, 18, dtype_code)
            },
        )?;
        Ok((out, lse, compile_us, hit))
    }

    /// Runs `O(T)` FlashAttention-2 SDPA backward (GQA + causal + sliding window + custom scale)
    /// natively on iGPU with zero atomics, returning `(grad_q, grad_k, grad_v, compile_us, hit)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sdpa_ext_backward(
        &self,
        grad_out: TensorView<'_>,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        out: TensorView<'_>,
        lse: TensorView<'_>,
        opts: SdpaOpts,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(q.dtype)?;
        let elem_size = q.dtype.byte_size();
        let (b, h_q, h_kv, t_q, t_k, d, d_v) =
            validate_sdpa_ext_backward(&grad_out, &q, &k, &v, &out, &lse, opts)?;
        let window_size = match opts.window_size {
            None => 0u32,
            Some(w) => to_u32(w, "sdpa_bwd window_size")?,
        };
        let scale = opts.scale.unwrap_or(1.0 / (d as f32).sqrt());

        let total_q_rows = b * h_q * t_q;
        let total_kv_rows = b * h_kv * t_k;
        if total_q_rows == 0 || total_kv_rows == 0 || d_v == 0 {
            return Ok((
                self.pool.alloc_zeroed(q.shape.numel() * elem_size)?,
                self.pool.alloc_zeroed(k.shape.numel() * elem_size)?,
                self.pool.alloc_zeroed(v.shape.numel() * elem_size)?,
                0,
                true,
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (q_mem, q_off, _qt) = self.ensure_contiguous_igpu(q)?;
        let (k_mem, k_off, _kt) = self.ensure_contiguous_igpu(k)?;
        let (v_mem, v_off, _vt) = self.ensure_contiguous_igpu(v)?;
        let (o_mem, o_off, _ot) = self.ensure_contiguous_igpu(out)?;
        let (lse_mem, lse_off, _lt) = self.ensure_contiguous_igpu(lse)?;

        let delta_buf = self.pool.alloc_uninit(total_q_rows * 4)?;
        let delta_mem = require_raw_mem(&delta_buf)?;
        let total_q_u32 = to_u32(total_q_rows, "sdpa_bwd total_q_rows")?;
        let _ = to_u32(total_kv_rows, "sdpa_bwd total_kv_rows")?;
        let b_u32 = to_u32(b, "sdpa_bwd B")?;
        let hq_u32 = to_u32(h_q, "sdpa_bwd H_q")?;
        let hkv_u32 = to_u32(h_kv, "sdpa_bwd H_kv")?;
        let tq_u32 = to_u32(t_q, "sdpa_bwd T_q")?;
        let tk_u32 = to_u32(t_k, "sdpa_bwd T_k")?;
        let d_u32 = to_u32(d, "sdpa_bwd D")?;
        let dv_u32 = to_u32(d_v, "sdpa_bwd D_v")?;
        let causal_u32 = u32::from(opts.is_causal);
        let wg = self.reduce_wg_size(d.max(d_v));

        // 1. Precompute row-wise D_i = dot(dO_i, O_i).
        let (cu1, hit1) = self.launch_cached_kernel(
            "sdpa_bwd_delta_float",
            SDPA_BWD_DELTA_SRC,
            &[total_q_rows],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, o_mem)?;
                ctx.set_arg_mem(kh, 2, delta_mem)?;
                ctx.set_arg_u32(kh, 3, go_off)?;
                ctx.set_arg_u32(kh, 4, o_off)?;
                ctx.set_arg_u32(kh, 5, total_q_u32)?;
                ctx.set_arg_u32(kh, 6, dv_u32)?;
                ctx.set_arg_i32(kh, 7, dtype_code)
            },
        )?;

        // 2. Compute grad_q [B, H_q, T_q, D].
        let grad_q = self.pool.alloc_uninit(q.shape.numel() * elem_size)?;
        let gq_mem = require_raw_mem(&grad_q)?;
        let (cu2, hit2) = self.launch_cached_kernel(
            "sdpa_bwd_dq_float",
            SDPA_BWD_DQ_SRC,
            &[total_q_rows * wg],
            Some(&[wg]),
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, q_mem)?;
                ctx.set_arg_mem(kh, 2, k_mem)?;
                ctx.set_arg_mem(kh, 3, v_mem)?;
                ctx.set_arg_mem(kh, 4, lse_mem)?;
                ctx.set_arg_mem(kh, 5, delta_mem)?;
                ctx.set_arg_mem(kh, 6, gq_mem)?;
                ctx.set_arg_u32(kh, 7, go_off)?;
                ctx.set_arg_u32(kh, 8, q_off)?;
                ctx.set_arg_u32(kh, 9, k_off)?;
                ctx.set_arg_u32(kh, 10, v_off)?;
                ctx.set_arg_u32(kh, 11, lse_off)?;
                ctx.set_arg_u32(kh, 12, b_u32)?;
                ctx.set_arg_u32(kh, 13, hq_u32)?;
                ctx.set_arg_u32(kh, 14, hkv_u32)?;
                ctx.set_arg_u32(kh, 15, tq_u32)?;
                ctx.set_arg_u32(kh, 16, tk_u32)?;
                ctx.set_arg_u32(kh, 17, d_u32)?;
                ctx.set_arg_u32(kh, 18, dv_u32)?;
                ctx.set_arg_u32(kh, 19, causal_u32)?;
                ctx.set_arg_u32(kh, 20, window_size)?;
                ctx.set_arg_f32(kh, 21, scale)?;
                ctx.set_arg_i32(kh, 22, dtype_code)
            },
        )?;

        // 3. Compute grad_k [B, H_kv, T_k, D] and grad_v [B, H_kv, T_k, D_v] (zero-atomic GQA sum).
        let grad_k = self.pool.alloc_uninit(k.shape.numel() * elem_size)?;
        let gk_mem = require_raw_mem(&grad_k)?;
        let grad_v = self.pool.alloc_uninit(v.shape.numel() * elem_size)?;
        let gv_mem = require_raw_mem(&grad_v)?;
        let (cu3, hit3) = self.launch_cached_kernel(
            "sdpa_bwd_dkv_float",
            SDPA_BWD_DKV_SRC,
            &[total_kv_rows * wg],
            Some(&[wg]),
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, q_mem)?;
                ctx.set_arg_mem(kh, 2, k_mem)?;
                ctx.set_arg_mem(kh, 3, v_mem)?;
                ctx.set_arg_mem(kh, 4, lse_mem)?;
                ctx.set_arg_mem(kh, 5, delta_mem)?;
                ctx.set_arg_mem(kh, 6, gk_mem)?;
                ctx.set_arg_mem(kh, 7, gv_mem)?;
                ctx.set_arg_u32(kh, 8, go_off)?;
                ctx.set_arg_u32(kh, 9, q_off)?;
                ctx.set_arg_u32(kh, 10, k_off)?;
                ctx.set_arg_u32(kh, 11, v_off)?;
                ctx.set_arg_u32(kh, 12, lse_off)?;
                ctx.set_arg_u32(kh, 13, b_u32)?;
                ctx.set_arg_u32(kh, 14, hq_u32)?;
                ctx.set_arg_u32(kh, 15, hkv_u32)?;
                ctx.set_arg_u32(kh, 16, tq_u32)?;
                ctx.set_arg_u32(kh, 17, tk_u32)?;
                ctx.set_arg_u32(kh, 18, d_u32)?;
                ctx.set_arg_u32(kh, 19, dv_u32)?;
                ctx.set_arg_u32(kh, 20, causal_u32)?;
                ctx.set_arg_u32(kh, 21, window_size)?;
                ctx.set_arg_f32(kh, 22, scale)?;
                ctx.set_arg_i32(kh, 23, dtype_code)
            },
        )?;

        drop(delta_buf);
        Ok((
            grad_q,
            grad_k,
            grad_v,
            cu1 + cu2 + cu3,
            hit1 && hit2 && hit3,
        ))
    }

    /// Concatenates iGPU tensor views along `dim` natively on-device for any dtype (zero host fallback).
    pub fn run_cat(
        &self,
        views: &[TensorView<'_>],
        dim: usize,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        const CAT_SLICE_BYTES_SRC: &str = r#"
__kernel void cat_slice_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint outer_count,
    const uint block_bytes,
    const uint out_outer_stride,
    const uint dst_base
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer_count * (ulong)block_bytes;
    if (gid >= total) return;
    ulong o = gid / (ulong)block_bytes;
    ulong b = gid % (ulong)block_bytes;
    dst[o * (ulong)out_outer_stride + (ulong)dst_base + b] = src[gid];
}
"#;
        let first = views.first().ok_or_else(|| {
            FireError::InvalidArgument("cat() expects a non-empty list of tensors".into())
        })?;
        let rank = first.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "cat(): dim {dim} invalid for rank {rank}"
            )));
        }
        let dtype = first.dtype;
        let ref_dims = first.shape.dims();
        let mut axis_total = 0usize;
        for v in views {
            if v.dtype != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "cat(): dtype mismatch ({dtype} vs {})",
                    v.dtype
                )));
            }
            if v.shape.rank() != rank {
                return Err(FireError::ShapeMismatch(format!(
                    "cat(): rank mismatch (expected {rank}, got {})",
                    v.shape.rank()
                )));
            }
            for (ax, (&e, &a)) in ref_dims.iter().zip(v.shape.dims()).enumerate() {
                if ax != dim && e != a {
                    return Err(FireError::ShapeMismatch(format!(
                        "cat(): size mismatch at dim {ax} (expected {e}, got {a})"
                    )));
                }
            }
            axis_total = axis_total
                .checked_add(v.shape.dims()[dim])
                .ok_or_else(|| FireError::InvalidArgument("cat(): output dim overflow".into()))?;
        }

        let mut out_dims = ref_dims.to_vec();
        out_dims[dim] = axis_total;
        let out_shape = Shape::try_new(&out_dims)?;
        let elem_size = dtype.byte_size();
        let total_bytes = out_shape
            .numel()
            .checked_mul(elem_size)
            .ok_or_else(|| FireError::InvalidArgument("cat(): byte size overflow".into()))?;
        let out = self.alloc_zeroed(total_bytes)?;
        if out_shape.numel() == 0 {
            return Ok((out_shape, out, 0, true));
        }

        let outer: usize = out_dims[..dim].iter().copied().product();
        let inner: usize = out_dims[dim + 1..].iter().copied().product();
        let inner_bytes = inner * elem_size;
        let out_outer_stride = to_u32(axis_total * inner_bytes, "cat out_outer_stride")?;
        let outer_u32 = to_u32(outer, "cat outer")?;
        let mut total_cu = 0u64;
        let mut all_hit = true;
        let mut axis_offset = 0usize;

        for v in views {
            let t_axis = v.shape.dims()[dim];
            if t_axis > 0 {
                let (src_owned, cu_m, hit_m) = if v.is_dense_zero_offset() {
                    let v_buf = require_igpu_buf(v)?;
                    let need = v.shape.numel().checked_mul(elem_size).ok_or_else(|| {
                        FireError::InvalidArgument("cat(): input byte size overflow".into())
                    })?;
                    if v_buf.len() < need {
                        return Err(FireError::OutOfBounds(format!(
                            "cat(): iGPU input buffer length {} is smaller than required {need} bytes",
                            v_buf.len()
                        )));
                    }
                    (None, 0u64, true)
                } else {
                    let (buf, cu, hit) = self.materialize_contiguous(*v)?.ok_or_else(|| {
                        FireError::BackendError("cat iGPU materialize returned None".into())
                    })?;
                    (Some(buf), cu, hit)
                };
                total_cu += cu_m;
                all_hit &= hit_m;
                let src_mem = match &src_owned {
                    Some(b) => require_raw_mem(b)?,
                    None => require_raw_mem(require_igpu_buf(v)?)?,
                };
                let block_bytes = t_axis * inner_bytes;
                let block_u32 = to_u32(block_bytes, "cat block_bytes")?;
                let dst_base = to_u32(axis_offset * inner_bytes, "cat dst_base")?;
                let total_copy = outer * block_bytes;
                let _ = to_u32(total_copy, "cat total_copy")?;
                let dst_mem = require_raw_mem(&out)?;
                let (cu, hit) = self.launch_cached_kernel(
                    "cat_slice_bytes",
                    CAT_SLICE_BYTES_SRC,
                    &[total_copy],
                    None,
                    |ctx, kh| {
                        ctx.set_arg_mem(kh, 0, src_mem)?;
                        ctx.set_arg_mem(kh, 1, dst_mem)?;
                        ctx.set_arg_u32(kh, 2, outer_u32)?;
                        ctx.set_arg_u32(kh, 3, block_u32)?;
                        ctx.set_arg_u32(kh, 4, out_outer_stride)?;
                        ctx.set_arg_u32(kh, 5, dst_base)
                    },
                )?;
                total_cu += cu;
                all_hit &= hit;
            }
            axis_offset += t_axis;
        }
        Ok((out_shape, out, total_cu, all_hit))
    }

    /// Writes a dense contiguous source `IgpuBuffer` into a strided destination view on-device.
    pub fn copy_into_strided(
        &self,
        dst: &mut IgpuBuffer,
        dst_shape: &Shape,
        dst_strides: &Strides,
        dst_offset: usize,
        elem_bytes: usize,
        src: &IgpuBuffer,
    ) -> FireResult<(u64, bool)> {
        const STRIDED_WRITE_BYTES_SRC: &str = r#"
__kernel void strided_write_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint numel,
    const uint rank,
    const uint elem_bytes,
    const uint dst_offset,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong elem_off = (ulong)dst_offset;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint st[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        elem_off += (ulong)coord * (ulong)st[d];
    }
    ulong s_base = (ulong)flat * (ulong)elem_bytes;
    ulong d_base = elem_off * (ulong)elem_bytes;
    for (uint b = 0; b < elem_bytes; ++b) {
        dst[d_base + (ulong)b] = src[s_base + (ulong)b];
    }
}
"#;
        if dst_shape.rank() != dst_strides.as_slice().len() {
            return Err(FireError::ShapeMismatch(format!(
                "copy_into_strided rank {} does not match strides len {}",
                dst_shape.rank(),
                dst_strides.as_slice().len()
            )));
        }
        let numel = dst_shape.numel();
        let src_need = numel.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::InvalidArgument("copy_into_strided byte size overflow".into())
        })?;
        if src.len() < src_need {
            return Err(FireError::OutOfBounds(format!(
                "copy_into_strided source buffer length {} is smaller than required {src_need} bytes",
                src.len()
            )));
        }
        validate_view_bounds(dst_offset, dst_shape, dst_strides, elem_bytes, dst.len())?;
        if numel == 0 {
            return Ok((0, true));
        }
        if dst_shape.rank() > 8 {
            return Err(FireError::InvalidArgument(format!(
                "copy_into_strided supports rank <= 8 on iGPU, got {}",
                dst_shape.rank()
            )));
        }
        let shape_u8 = pack_u32_8(dst_shape.dims(), "strided_write shape")?;
        let strides_u8 = pack_u32_8(dst_strides.as_slice(), "strided_write strides")?;
        let numel_u32 = to_u32(numel, "strided_write numel")?;
        let rank_u32 = to_u32(dst_shape.rank(), "strided_write rank")?;
        let eb_u32 = to_u32(elem_bytes, "strided_write elem_bytes")?;
        let off_u32 = to_u32(dst_offset, "strided_write dst_offset")?;
        let src_mem = require_raw_mem(src)?;
        let dst_mem = require_raw_mem(dst)?;
        self.launch_cached_kernel(
            "strided_write_bytes",
            STRIDED_WRITE_BYTES_SRC,
            &[numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, src_mem)?;
                ctx.set_arg_mem(kh, 1, dst_mem)?;
                ctx.set_arg_u32(kh, 2, numel_u32)?;
                ctx.set_arg_u32(kh, 3, rank_u32)?;
                ctx.set_arg_u32(kh, 4, eb_u32)?;
                ctx.set_arg_u32(kh, 5, off_u32)?;
                for i in 0..8 {
                    ctx.set_arg_u32(kh, (6 + i) as u32, shape_u8[i])?;
                    ctx.set_arg_u32(kh, (14 + i) as u32, strides_u8[i])?;
                }
                Ok(())
            },
        )
    }

    /// Casts a tensor view on iGPU across ALL 17x17 dtype pairs (including `I16`, `U16`, `U32`,
    /// `U64`, `F8E4M3Fn`, `F8E5M2`, `F64`, `Complex64`, `Complex128`) with zero host fallback.
    pub fn run_cast(
        &self,
        x: TensorView<'_>,
        dst_dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let src_code = all17_dtype_code(x.dtype);
        let dst_code = all17_dtype_code(dst_dtype);
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        if x.dtype == dst_dtype {
            let src_buf = require_igpu_buf(&x)?;
            let elem_size = dst_dtype.byte_size();
            if x.is_dense_zero_offset() {
                let bytes = numel
                    .checked_mul(elem_size)
                    .ok_or_else(|| FireError::InvalidArgument("cast byte size overflow".into()))?;
                if src_buf.len() < bytes {
                    return Err(FireError::OutOfBounds(format!(
                        "cast buffer length {} smaller than required {bytes} bytes",
                        src_buf.len()
                    )));
                }
                let out = self.pool.alloc_uninit(bytes)?;
                self.pool.copy_buffer_range(src_buf, 0, &out, 0, bytes)?;
                return Ok((out, 0, true));
            }
            return self.strided_copy_any(src_buf, elem_size, x.offset, x.shape, x.strides);
        }

        let (src_mem, src_off, _tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel
            .checked_mul(dst_dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("cast output byte size overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "cast numel")?;

        let needs_f64 = matches!(x.dtype, DType::F64 | DType::Complex128)
            || matches!(dst_dtype, DType::F64 | DType::Complex128);
        let (kname, ksrc) = if !needs_f64 {
            ("cast_any", CAST_ANY_SRC)
        } else if self.supports_fp64() {
            ("cast_all17_fp64", CAST_ALL17_FP64_SRC)
        } else {
            ("cast_all17_soft_f64", CAST_ALL17_SOFT_F64_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[numel], None, |ctx, k| {
            ctx.set_arg_mem(k, 0, src_mem)?;
            ctx.set_arg_mem(k, 1, out_mem)?;
            ctx.set_arg_u32(k, 2, src_off)?;
            ctx.set_arg_u32(k, 3, numel_u32)?;
            ctx.set_arg_i32(k, 4, src_code)?;
            ctx.set_arg_i32(k, 5, dst_code)
        })?;
        Ok((out, cu, hit))
    }

    /// Counts elements in `targets` (`I32` or `I64`) not equal to `ignore_index` natively on iGPU
    /// with a single 4-byte scalar readback.
    pub fn run_count_valid_targets(
        &self,
        targets: TensorView<'_>,
        ignore_index: i64,
    ) -> FireResult<(usize, u64, bool)> {
        let is_i64 = index_is_i64(targets.dtype, "count_valid_targets")?;
        let numel = targets.shape.numel();
        if numel == 0 {
            return Ok((0, 0, true));
        }

        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;
        let numel_u32 = to_u32(numel, "count_valid_targets numel")?;
        let count_buf = self.pool.alloc_zeroed(4)?;
        let count_mem = require_raw_mem(&count_buf)?;

        let wg = self.reduce_wg_size(numel);
        let num_groups = numel.div_ceil(wg).min(256);
        let (cu, hit) = self.launch_cached_kernel(
            "count_valid_targets",
            COUNT_VALID_TARGETS_SRC,
            &[num_groups * wg],
            Some(&[wg]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, t_mem)?;
                ctx.set_arg_mem(k, 1, count_mem)?;
                ctx.set_arg_u32(k, 2, t_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_i64(k, 4, ignore_index)?;
                ctx.set_arg_i32(k, 5, is_i64)
            },
        )?;
        let count = self.pool.read_u32_scalar(&count_buf)? as usize;
        Ok((count, cu, hit))
    }

    /// Runs `clamp` backward natively on iGPU (`F32`/`F16`/`BF16`), rounding bounds to `x.dtype`.
    pub fn run_clamp_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        min: Option<f64>,
        max: Option<f64>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "clamp_backward dtype mismatch: grad_out={} vs x={}",
                grad_out.dtype, x.dtype
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "clamp_backward shape mismatch: grad_out={} vs x={}",
                grad_out.shape, x.shape
            )));
        }
        if min.is_none() && max.is_none() {
            return Err(FireError::InvalidArgument(
                "clamp_backward requires at least one of min or max".into(),
            ));
        }

        let numel = x.shape.numel();
        let elem_size = x.dtype.byte_size();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let min_q = min.map(|v| quantize_bound_f64(v, x.dtype) as f32);
        let max_q = max.map(|v| quantize_bound_f64(v, x.dtype) as f32);
        if min_q.is_some_and(f32::is_nan)
            || max_q.is_some_and(f32::is_nan)
            || matches!((min_q, max_q), (Some(lo), Some(hi)) if lo >= hi)
        {
            return Ok((self.pool.alloc_zeroed(numel * elem_size)?, 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "clamp_bwd numel")?;
        let has_min = u32::from(min_q.is_some());
        let min_v = min_q.unwrap_or(0.0);
        let has_max = u32::from(max_q.is_some());
        let max_v = max_q.unwrap_or(0.0);

        let (cu, hit) = self.launch_cached_kernel(
            "clamp_bwd_float",
            CLAMP_BWD_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, numel_u32)?;
                ctx.set_arg_u32(k, 6, has_min)?;
                ctx.set_arg_f32(k, 7, min_v)?;
                ctx.set_arg_u32(k, 8, has_max)?;
                ctx.set_arg_f32(k, 9, max_v)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs analytical unary backward (`Relu`, `Abs`, `Gelu`) natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_unary_backward(
        &self,
        op: UnaryOp,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op_code: u32 = match op {
            UnaryOp::Relu => 0,
            UnaryOp::Abs => 1,
            UnaryOp::Gelu => 2,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "unary_backward only supports Relu, Abs, and Gelu; got {op:?}"
                )));
            }
        };
        let dtype_code = float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "unary_backward dtype mismatch: grad_out={} vs x={}",
                grad_out.dtype, x.dtype
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "unary_backward shape mismatch: grad_out={} vs x={}",
                grad_out.shape, x.shape
            )));
        }

        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(numel * x.dtype.byte_size())?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "unary_bwd numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "unary_bwd_float",
            UNARY_BWD_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, numel_u32)?;
                ctx.set_arg_u32(k, 6, op_code)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Fills a strided iGPU tensor view in-place for any dtype with zero host fallback.
    pub fn run_fill_strided(
        &self,
        dst: &mut IgpuBuffer,
        shape: &Shape,
        strides: &Strides,
        offset: usize,
        dtype: DType,
        val: f64,
    ) -> FireResult<(u64, bool)> {
        if shape.rank() != strides.as_slice().len() {
            return Err(FireError::ShapeMismatch(format!(
                "fill_strided rank {} does not match strides len {}",
                shape.rank(),
                strides.as_slice().len()
            )));
        }
        let elem_bytes = dtype.byte_size();
        validate_view_bounds(offset, shape, strides, elem_bytes, dst.len())?;
        let numel = shape.numel();
        if numel == 0 {
            return Ok((0, true));
        }

        let dst_mem = require_raw_mem(dst)?;
        let numel_u32 = to_u32(numel, "fill_strided numel")?;
        let rank = shape.rank();
        let rank_u32 = to_u32(rank, "fill_strided rank")?;
        let eb_u32 = to_u32(elem_bytes, "fill_strided elem_bytes")?;
        let off_u32 = to_u32(offset, "fill_strided offset")?;
        let raw_bits = encode_scalar_raw_bits(dtype, val) as i64;

        if rank <= 8 {
            let d8 = pack_u32_8(shape.dims(), "fill_strided dims")?;
            let s8 = pack_u32_8(strides.as_slice(), "fill_strided strides")?;
            return self.launch_cached_kernel(
                "strided_fill_bytes",
                STRIDED_FILL_BYTES_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, dst_mem)?;
                    ctx.set_arg_u32(k, 1, numel_u32)?;
                    ctx.set_arg_u32(k, 2, rank_u32)?;
                    ctx.set_arg_u32(k, 3, eb_u32)?;
                    ctx.set_arg_u32(k, 4, off_u32)?;
                    ctx.set_arg_i64(k, 5, raw_bits)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (6 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (14 + i) as u32, s8[i])?;
                    }
                    Ok(())
                },
            );
        }

        let mut meta_bytes = Vec::with_capacity(rank * 8);
        for &d in shape.dims() {
            meta_bytes.extend_from_slice(&to_u32(d, "fill_strided_nd dim")?.to_le_bytes());
        }
        for &s in strides.as_slice() {
            meta_bytes.extend_from_slice(&to_u32(s, "fill_strided_nd stride")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let res = self.launch_cached_kernel(
            "strided_fill_bytes_nd",
            STRIDED_FILL_BYTES_ND_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, dst_mem)?;
                ctx.set_arg_mem(k, 1, meta_mem)?;
                ctx.set_arg_u32(k, 2, numel_u32)?;
                ctx.set_arg_u32(k, 3, rank_u32)?;
                ctx.set_arg_u32(k, 4, eb_u32)?;
                ctx.set_arg_u32(k, 5, off_u32)?;
                ctx.set_arg_i64(k, 6, raw_bits)
            },
        );
        drop(meta_buf);
        res
    }

    /// Executes in-place strided `dst[i] = dst[i] + alpha * rhs[i]` accumulating in `f32`
    /// (`F32`/`F16`/`BF16`) natively on iGPU.
    #[allow(clippy::too_many_arguments)]
    pub fn run_axpy_strided(
        &self,
        dst: &mut IgpuBuffer,
        shape: &Shape,
        strides: &Strides,
        offset: usize,
        dtype: DType,
        rhs: TensorView<'_>,
        alpha: f32,
    ) -> FireResult<(u64, bool)> {
        let dtype_code = float_dtype_code(dtype)?;
        if rhs.dtype != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "axpy_strided dtype mismatch: dst={dtype} vs rhs={}",
                rhs.dtype
            )));
        }
        if shape.rank() != strides.as_slice().len() {
            return Err(FireError::ShapeMismatch(format!(
                "axpy_strided rank {} does not match strides len {}",
                shape.rank(),
                strides.as_slice().len()
            )));
        }
        let elem_size = dtype.byte_size();
        validate_view_bounds(offset, shape, strides, elem_size, dst.len())?;
        let rhs_strides_exp = rhs.strides.expand(rhs.shape, shape)?;
        let rhs_buf = require_igpu_buf(&rhs)?;
        validate_view_bounds(
            rhs.offset,
            shape,
            &rhs_strides_exp,
            elem_size,
            rhs_buf.len(),
        )?;

        let numel = shape.numel();
        if numel == 0 {
            return Ok((0, true));
        }

        let dst_mem = require_raw_mem(dst)?;
        let raw_rhs_mem = require_raw_mem(rhs_buf)?;
        // Avoid in-place aliasing hazards when dst and rhs share the same OpenCL buffer.
        let (rhs_tmp, rhs_mem, rhs_off, rhs_strides_used, cu_m, hit_m) = if dst_mem == raw_rhs_mem {
            let (tmp, cu, hit) =
                self.strided_copy_any(rhs_buf, elem_size, rhs.offset, shape, &rhs_strides_exp)?;
            let m = require_raw_mem(&tmp)?;
            (Some(tmp), m, 0usize, Strides::contiguous(shape), cu, hit)
        } else {
            (None, raw_rhs_mem, rhs.offset, rhs_strides_exp, 0u64, true)
        };

        let numel_u32 = to_u32(numel, "axpy_strided numel")?;
        let rank = shape.rank();
        let rank_u32 = to_u32(rank, "axpy_strided rank")?;
        let dst_off_u32 = to_u32(offset, "axpy_strided dst_off")?;
        let rhs_off_u32 = to_u32(rhs_off, "axpy_strided rhs_off")?;

        let (cu, hit) = if rank <= 8 {
            let d8 = pack_u32_8(shape.dims(), "axpy_strided dims")?;
            let ds8 = pack_u32_8(strides.as_slice(), "axpy_strided dst_strides")?;
            let rs8 = pack_u32_8(rhs_strides_used.as_slice(), "axpy_strided rhs_strides")?;
            self.launch_cached_kernel(
                "axpy_strided_float",
                AXPY_STRIDED_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, dst_mem)?;
                    ctx.set_arg_mem(k, 1, rhs_mem)?;
                    ctx.set_arg_u32(k, 2, numel_u32)?;
                    ctx.set_arg_u32(k, 3, rank_u32)?;
                    ctx.set_arg_u32(k, 4, dst_off_u32)?;
                    ctx.set_arg_u32(k, 5, rhs_off_u32)?;
                    ctx.set_arg_f32(k, 6, alpha)?;
                    ctx.set_arg_i32(k, 7, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (8 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (16 + i) as u32, ds8[i])?;
                        ctx.set_arg_u32(k, (24 + i) as u32, rs8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let mut meta_bytes = Vec::with_capacity(rank * 12);
            for &d in shape.dims() {
                meta_bytes.extend_from_slice(&to_u32(d, "axpy_strided_nd dim")?.to_le_bytes());
            }
            for &s in strides.as_slice() {
                meta_bytes.extend_from_slice(&to_u32(s, "axpy_strided_nd dst_s")?.to_le_bytes());
            }
            for &s in rhs_strides_used.as_slice() {
                meta_bytes.extend_from_slice(&to_u32(s, "axpy_strided_nd rhs_s")?.to_le_bytes());
            }
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "axpy_strided_nd_float",
                AXPY_STRIDED_ND_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, dst_mem)?;
                    ctx.set_arg_mem(k, 1, rhs_mem)?;
                    ctx.set_arg_mem(k, 2, meta_mem)?;
                    ctx.set_arg_u32(k, 3, numel_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, dst_off_u32)?;
                    ctx.set_arg_u32(k, 6, rhs_off_u32)?;
                    ctx.set_arg_f32(k, 7, alpha)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            drop(meta_buf);
            res
        };
        drop(rhs_tmp);
        Ok((cu + cu_m, hit && hit_m))
    }

    /// Multiplies `grad` in-place by `inv_scale` in `f32` (`F32`/`F16`/`BF16`) natively on iGPU
    /// and returns whether any resulting value is non-finite (`NaN`/`±Inf`).
    pub fn run_unscale_check_inf(
        &self,
        grad: &mut IgpuBuffer,
        shape: &Shape,
        strides: &Strides,
        offset: usize,
        dtype: DType,
        inv_scale: f32,
    ) -> FireResult<(bool, u64, bool)> {
        let dtype_code = float_dtype_code(dtype)?;
        if shape.rank() != strides.as_slice().len() {
            return Err(FireError::ShapeMismatch(format!(
                "unscale_check_inf rank {} does not match strides len {}",
                shape.rank(),
                strides.as_slice().len()
            )));
        }
        validate_view_bounds(offset, shape, strides, dtype.byte_size(), grad.len())?;
        let numel = shape.numel();
        if numel == 0 {
            return Ok((false, 0, true));
        }

        let grad_mem = require_raw_mem(grad)?;
        let found_buf = self.pool.alloc_zeroed(4)?;
        let found_mem = require_raw_mem(&found_buf)?;
        let numel_u32 = to_u32(numel, "unscale_check_inf numel")?;
        let rank = shape.rank();
        let rank_u32 = to_u32(rank, "unscale_check_inf rank")?;
        let off_u32 = to_u32(offset, "unscale_check_inf offset")?;

        let (cu, hit) = if rank <= 8 {
            let d8 = pack_u32_8(shape.dims(), "unscale_check_inf dims")?;
            let s8 = pack_u32_8(strides.as_slice(), "unscale_check_inf strides")?;
            self.launch_cached_kernel(
                "unscale_check_inf_float",
                UNSCALE_CHECK_INF_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, grad_mem)?;
                    ctx.set_arg_mem(k, 1, found_mem)?;
                    ctx.set_arg_u32(k, 2, numel_u32)?;
                    ctx.set_arg_u32(k, 3, rank_u32)?;
                    ctx.set_arg_u32(k, 4, off_u32)?;
                    ctx.set_arg_f32(k, 5, inv_scale)?;
                    ctx.set_arg_i32(k, 6, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (7 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (15 + i) as u32, s8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let mut meta_bytes = Vec::with_capacity(rank * 8);
            for &d in shape.dims() {
                meta_bytes.extend_from_slice(&to_u32(d, "unscale_nd dim")?.to_le_bytes());
            }
            for &s in strides.as_slice() {
                meta_bytes.extend_from_slice(&to_u32(s, "unscale_nd stride")?.to_le_bytes());
            }
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "unscale_check_inf_nd_float",
                UNSCALE_CHECK_INF_ND_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, grad_mem)?;
                    ctx.set_arg_mem(k, 1, found_mem)?;
                    ctx.set_arg_mem(k, 2, meta_mem)?;
                    ctx.set_arg_u32(k, 3, numel_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, off_u32)?;
                    ctx.set_arg_f32(k, 6, inv_scale)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            drop(meta_buf);
            res
        };
        let found_inf = self.pool.read_u32_scalar(&found_buf)? != 0;
        Ok((found_inf, cu, hit))
    }

    /// Runs broadcasted tensor or scalar comparison natively on iGPU (`0=Eq,1=Ne,2=Lt,3=Le,4=Gt,5=Ge`),
    /// returning a compact `DType::Bool` buffer.
    pub fn run_compare(
        &self,
        a: TensorView<'_>,
        b: Option<TensorView<'_>>,
        scalar: f64,
        op_code: u32,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if op_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "compare_igpu invalid op_code {op_code} (expected 0..=5)"
            )));
        }
        let dtype_code = any_igpu_dtype_code(a.dtype, "compare_igpu")?;
        let elem_size = a.dtype.byte_size();
        if let Some(bv) = b {
            if bv.dtype != a.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "compare_igpu dtype mismatch: {} vs {}",
                    a.dtype, bv.dtype
                )));
            }
        }
        let a_exp = a.strides.expand(a.shape, out_shape)?;
        let a_buf = require_igpu_buf(&a)?;
        validate_view_bounds(a.offset, out_shape, &a_exp, elem_size, a_buf.len())?;

        let b_exp = match b {
            Some(bv) => {
                let s = bv.strides.expand(bv.shape, out_shape)?;
                let b_buf = require_igpu_buf(&bv)?;
                validate_view_bounds(bv.offset, out_shape, &s, elem_size, b_buf.len())?;
                Some((bv, b_buf, s))
            }
            None => None,
        };

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let numel_u32 = to_u32(numel, "compare_igpu numel")?;
        let out = self.pool.alloc_uninit(numel)?;
        let out_mem = require_raw_mem(&out)?;

        if matches!(a.dtype, DType::Complex64 | DType::Complex128) && op_code > 1 {
            return Err(FireError::DTypeMismatch(format!(
                "compare_igpu ordering op {op_code} is unsupported for complex dtype {}",
                a.dtype
            )));
        }
        let (scalar_i64_floor, scalar_mode): (i64, u32) =
            if matches!(a.dtype, DType::F64 | DType::Complex128) {
                (scalar.to_bits() as i64, 0)
            } else if a.dtype == DType::U64 {
                if scalar.is_nan() {
                    (0, 3)
                } else if scalar < 0.0 {
                    (0, 4)
                } else if scalar >= 18_446_744_073_709_551_616.0 {
                    (0, 5)
                } else {
                    let fl = scalar.floor();
                    ((fl as u64) as i64, u32::from(scalar != fl))
                }
            } else if scalar.is_nan() {
                (0, 3)
            } else if scalar < -9_223_372_036_854_775_808.0 {
                (0, 4)
            } else if scalar >= 9_223_372_036_854_775_808.0 {
                (0, 5)
            } else {
                let fl = scalar.floor();
                (fl as i64, u32::from(scalar != fl))
            };
        let scalar_f32 = scalar as f32;
        let has_b = u32::from(b_exp.is_some());

        let (a_tmp, b_tmp, a_mem, b_mem, a_off, b_off, rank_u32, d8, as8, bs8, cu_m, hit_m) =
            if out_shape.rank() <= 8 {
                let am = require_raw_mem(a_buf)?;
                let (bm, bo, bs) = match &b_exp {
                    Some((bv, bb, bs)) => (
                        require_raw_mem(bb)?,
                        to_u32(bv.offset, "compare b_off")?,
                        pack_u32_8(bs.as_slice(), "compare b_strides")?,
                    ),
                    None => (am, 0u32, [0u32; 8]),
                };
                (
                    None,
                    None,
                    am,
                    bm,
                    to_u32(a.offset, "compare a_off")?,
                    bo,
                    to_u32(out_shape.rank(), "compare rank")?,
                    pack_u32_8(out_shape.dims(), "compare dims")?,
                    pack_u32_8(a_exp.as_slice(), "compare a_strides")?,
                    bs,
                    0u64,
                    true,
                )
            } else {
                let (at, cu_a, hit_a) =
                    self.strided_copy_any(a_buf, elem_size, a.offset, out_shape, &a_exp)?;
                let am = require_raw_mem(&at)?;
                let (bt, bm, cu_b, hit_b) = match &b_exp {
                    Some((bv, bb, bs)) => {
                        let (t, cu, hit) =
                            self.strided_copy_any(bb, elem_size, bv.offset, out_shape, bs)?;
                        let m = require_raw_mem(&t)?;
                        (Some(t), m, cu, hit)
                    }
                    None => (None, am, 0u64, true),
                };
                let mut d8 = [0u32; 8];
                let mut s8 = [0u32; 8];
                d8[0] = numel_u32;
                s8[0] = 1;
                (
                    Some(at),
                    bt,
                    am,
                    bm,
                    0u32,
                    0u32,
                    1u32,
                    d8,
                    s8,
                    s8,
                    cu_a + cu_b,
                    hit_a && hit_b,
                )
            };

        let (cu, hit) = self.launch_cached_kernel(
            "compare_any",
            COMPARE_IGPU_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_u32(k, 4, rank_u32)?;
                ctx.set_arg_u32(k, 5, a_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_b)?;
                ctx.set_arg_f32(k, 8, scalar_f32)?;
                ctx.set_arg_i64(k, 9, scalar_i64_floor)?;
                ctx.set_arg_u32(k, 10, scalar_mode)?;
                ctx.set_arg_u32(k, 11, op_code)?;
                ctx.set_arg_i32(k, 12, dtype_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (13 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (21 + i) as u32, as8[i])?;
                    ctx.set_arg_u32(k, (29 + i) as u32, bs8[i])?;
                }
                Ok(())
            },
        )?;
        drop((a_tmp, b_tmp));
        Ok((out, cu + cu_m, hit && hit_m))
    }

    /// Runs broadcasted `where(cond, x, y)` natively on iGPU (`cond: Bool`, matching `x`/`y` dtype).
    pub fn run_where(
        &self,
        cond: TensorView<'_>,
        x: TensorView<'_>,
        y: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if cond.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "where_igpu condition must be Bool, got {}",
                cond.dtype
            )));
        }
        if x.dtype != y.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "where_igpu dtype mismatch: x={} vs y={}",
                x.dtype, y.dtype
            )));
        }
        let elem_bytes = x.dtype.byte_size();
        let c_exp = cond.strides.expand(cond.shape, out_shape)?;
        let x_exp = x.strides.expand(x.shape, out_shape)?;
        let y_exp = y.strides.expand(y.shape, out_shape)?;

        let c_buf = require_igpu_buf(&cond)?;
        let x_buf = require_igpu_buf(&x)?;
        let y_buf = require_igpu_buf(&y)?;
        validate_view_bounds(cond.offset, out_shape, &c_exp, 1, c_buf.len())?;
        validate_view_bounds(x.offset, out_shape, &x_exp, elem_bytes, x_buf.len())?;
        validate_view_bounds(y.offset, out_shape, &y_exp, elem_bytes, y_buf.len())?;

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let numel_u32 = to_u32(numel, "where_igpu numel")?;
        let eb_u32 = to_u32(elem_bytes, "where_igpu elem_bytes")?;
        let out_bytes = numel
            .checked_mul(elem_bytes)
            .ok_or_else(|| FireError::InvalidArgument("where_igpu byte size overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let (
            c_tmp,
            x_tmp,
            y_tmp,
            c_mem,
            x_mem,
            y_mem,
            c_off,
            x_off,
            y_off,
            rank_u32,
            d8,
            cs8,
            xs8,
            ys8,
            cu_m,
            hit_m,
        ) = if out_shape.rank() <= 8 {
            (
                None,
                None,
                None,
                require_raw_mem(c_buf)?,
                require_raw_mem(x_buf)?,
                require_raw_mem(y_buf)?,
                to_u32(cond.offset, "where c_off")?,
                to_u32(x.offset, "where x_off")?,
                to_u32(y.offset, "where y_off")?,
                to_u32(out_shape.rank(), "where rank")?,
                pack_u32_8(out_shape.dims(), "where dims")?,
                pack_u32_8(c_exp.as_slice(), "where c_strides")?,
                pack_u32_8(x_exp.as_slice(), "where x_strides")?,
                pack_u32_8(y_exp.as_slice(), "where y_strides")?,
                0u64,
                true,
            )
        } else {
            let (ct, cu_c, hit_c) =
                self.strided_copy_any(c_buf, 1, cond.offset, out_shape, &c_exp)?;
            let (xt, cu_x, hit_x) =
                self.strided_copy_any(x_buf, elem_bytes, x.offset, out_shape, &x_exp)?;
            let (yt, cu_y, hit_y) =
                self.strided_copy_any(y_buf, elem_bytes, y.offset, out_shape, &y_exp)?;
            let cm = require_raw_mem(&ct)?;
            let xm = require_raw_mem(&xt)?;
            let ym = require_raw_mem(&yt)?;
            let mut d8 = [0u32; 8];
            let mut s8 = [0u32; 8];
            d8[0] = numel_u32;
            s8[0] = 1;
            (
                Some(ct),
                Some(xt),
                Some(yt),
                cm,
                xm,
                ym,
                0u32,
                0u32,
                0u32,
                1u32,
                d8,
                s8,
                s8,
                s8,
                cu_c + cu_x + cu_y,
                hit_c && hit_x && hit_y,
            )
        };

        let (cu, hit) =
            self.launch_cached_kernel("where_bytes", WHERE_IGPU_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, c_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, y_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, numel_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, eb_u32)?;
                ctx.set_arg_u32(k, 7, c_off)?;
                ctx.set_arg_u32(k, 8, x_off)?;
                ctx.set_arg_u32(k, 9, y_off)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (18 + i) as u32, cs8[i])?;
                    ctx.set_arg_u32(k, (26 + i) as u32, xs8[i])?;
                    ctx.set_arg_u32(k, (34 + i) as u32, ys8[i])?;
                }
                Ok(())
            })?;
        drop((c_tmp, x_tmp, y_tmp));
        Ok((out, cu + cu_m, hit && hit_m))
    }

    /// Runs broadcasted logical ops natively on iGPU (`0=And, 1=Or, 2=Not`), returning `DType::Bool`.
    pub fn run_logical(
        &self,
        a: TensorView<'_>,
        b: Option<TensorView<'_>>,
        op_code: u32,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if op_code > 2 {
            return Err(FireError::InvalidArgument(format!(
                "logical_igpu invalid op_code {op_code} (expected 0=And, 1=Or, 2=Not)"
            )));
        }
        if op_code < 2 && b.is_none() {
            return Err(FireError::InvalidArgument(
                "logical_igpu And/Or requires second operand b".into(),
            ));
        }
        let a_code = any_igpu_dtype_code(a.dtype, "logical_igpu")?;
        let a_exp = a.strides.expand(a.shape, out_shape)?;
        let a_buf = require_igpu_buf(&a)?;
        validate_view_bounds(
            a.offset,
            out_shape,
            &a_exp,
            a.dtype.byte_size(),
            a_buf.len(),
        )?;

        let (b_code, b_exp) = match b {
            Some(bv) if op_code < 2 => {
                let bc = any_igpu_dtype_code(bv.dtype, "logical_igpu")?;
                let s = bv.strides.expand(bv.shape, out_shape)?;
                let bb = require_igpu_buf(&bv)?;
                validate_view_bounds(bv.offset, out_shape, &s, bv.dtype.byte_size(), bb.len())?;
                (bc, Some((bv, bb, s)))
            }
            _ => (a_code, None),
        };

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let numel_u32 = to_u32(numel, "logical_igpu numel")?;
        let out = self.pool.alloc_uninit(numel)?;
        let out_mem = require_raw_mem(&out)?;

        let (a_tmp, b_tmp, a_mem, b_mem, a_off, b_off, rank_u32, d8, as8, bs8, cu_m, hit_m) =
            if out_shape.rank() <= 8 {
                let am = require_raw_mem(a_buf)?;
                let (bm, bo, bs) = match &b_exp {
                    Some((bv, bb, bs)) => (
                        require_raw_mem(bb)?,
                        to_u32(bv.offset, "logical b_off")?,
                        pack_u32_8(bs.as_slice(), "logical b_strides")?,
                    ),
                    None => (am, 0u32, [0u32; 8]),
                };
                (
                    None,
                    None,
                    am,
                    bm,
                    to_u32(a.offset, "logical a_off")?,
                    bo,
                    to_u32(out_shape.rank(), "logical rank")?,
                    pack_u32_8(out_shape.dims(), "logical dims")?,
                    pack_u32_8(a_exp.as_slice(), "logical a_strides")?,
                    bs,
                    0u64,
                    true,
                )
            } else {
                let (at, cu_a, hit_a) =
                    self.strided_copy_any(a_buf, a.dtype.byte_size(), a.offset, out_shape, &a_exp)?;
                let am = require_raw_mem(&at)?;
                let (bt, bm, cu_b, hit_b) = match &b_exp {
                    Some((bv, bb, bs)) => {
                        let (t, cu, hit) = self.strided_copy_any(
                            bb,
                            bv.dtype.byte_size(),
                            bv.offset,
                            out_shape,
                            bs,
                        )?;
                        let m = require_raw_mem(&t)?;
                        (Some(t), m, cu, hit)
                    }
                    None => (None, am, 0u64, true),
                };
                let mut d8 = [0u32; 8];
                let mut s8 = [0u32; 8];
                d8[0] = numel_u32;
                s8[0] = 1;
                (
                    Some(at),
                    bt,
                    am,
                    bm,
                    0u32,
                    0u32,
                    1u32,
                    d8,
                    s8,
                    s8,
                    cu_a + cu_b,
                    hit_a && hit_b,
                )
            };

        let (cu, hit) = self.launch_cached_kernel(
            "logical_any",
            LOGICAL_IGPU_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_u32(k, 4, rank_u32)?;
                ctx.set_arg_u32(k, 5, a_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, op_code)?;
                ctx.set_arg_i32(k, 8, a_code)?;
                ctx.set_arg_i32(k, 9, b_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (18 + i) as u32, as8[i])?;
                    ctx.set_arg_u32(k, (26 + i) as u32, bs8[i])?;
                }
                Ok(())
            },
        )?;
        drop((a_tmp, b_tmp));
        Ok((out, cu + cu_m, hit && hit_m))
    }

    /// Runs `any` (`is_all = false`) or `all` (`is_all = true`) over all elements (`dim = None`) or
    /// along `dim = Some(d)` natively on iGPU for all 17 dtypes, returning a `DType::Bool` buffer.
    pub fn run_any_all(
        &self,
        x: TensorView<'_>,
        dim: Option<usize>,
        keepdim: bool,
        is_all: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = all17_dtype_code(x.dtype);
        let (out_shape, outer, reduce_len, inner) = match dim {
            None => (
                if keepdim {
                    Shape::from(vec![1usize; x.shape.rank()])
                } else {
                    Shape::scalar()
                },
                1usize,
                x.shape.numel(),
                1usize,
            ),
            Some(d) => {
                let sh = reduce_output_shape_local(x.shape, d, keepdim)?;
                let dims = x.shape.dims();
                (
                    sh,
                    dims[..d].iter().product(),
                    dims[d],
                    dims[d + 1..].iter().product(),
                )
            }
        };
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if reduce_len == 0 {
            let fill_byte = u8::from(is_all);
            let buf = self.pool.alloc_from_bytes(&vec![fill_byte; out_numel])?;
            return Ok((out_shape, buf, 0, true));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(out_numel)?;
        let out_mem = require_raw_mem(&out)?;
        let total = outer * inner;
        let outer_u32 = to_u32(outer, "any_all outer")?;
        let len_u32 = to_u32(reduce_len, "any_all reduce_len")?;
        let inner_u32 = to_u32(inner, "any_all inner")?;
        let _ = to_u32(total, "any_all total")?;

        let (cu, hit) = self.launch_cached_kernel(
            "any_all_dim_any",
            LOGICAL_IGPU_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, u32::from(is_all))?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs N-D `gather(x, dim, index)` natively on iGPU across all 17 dtypes with bounds validation.
    pub fn run_gather(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let idx_is_i64 = index_is_i64(index.dtype, "gather")?;
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "gather dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        if index.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "gather index rank {} must match input rank {rank}",
                index.shape.rank()
            )));
        }
        for (ax, (&xd, &id)) in x
            .shape
            .dims()
            .iter()
            .zip(index.shape.dims().iter())
            .enumerate()
        {
            if ax != dim && id > xd {
                return Err(FireError::ShapeMismatch(format!(
                    "gather index dim {ax} ({id}) exceeds input dim ({xd})"
                )));
            }
        }
        let numel = index.shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_bytes, x_buf.len())?;
        let x_mem = require_raw_mem(x_buf)?;
        let (idx_mem, idx_off, _idx_tmp) = self.ensure_contiguous_igpu(index)?;

        let out = self.pool.alloc_uninit(numel * elem_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let mut meta_bytes = Vec::with_capacity(rank * 8);
        for &d in index.shape.dims() {
            meta_bytes.extend_from_slice(&to_u32(d, "gather idx dim")?.to_le_bytes());
        }
        for &s in x.strides.as_slice() {
            meta_bytes.extend_from_slice(&to_u32(s, "gather src stride")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;

        let src_off = to_u32(x.offset, "gather src_off")?;
        let numel_u32 = to_u32(numel, "gather numel")?;
        let rank_u32 = to_u32(rank, "gather rank")?;
        let dim_u32 = to_u32(dim, "gather dim")?;
        let axis_u32 = to_u32(x.shape.dims()[dim], "gather axis_len")?;
        let eb_u32 = to_u32(elem_bytes, "gather elem_bytes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "gather_bytes_nd",
            GATHER_SELECT_TRI_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, meta_mem)?;
                ctx.set_arg_mem(k, 4, oob_mem)?;
                ctx.set_arg_u32(k, 5, src_off)?;
                ctx.set_arg_u32(k, 6, idx_off)?;
                ctx.set_arg_u32(k, 7, numel_u32)?;
                ctx.set_arg_u32(k, 8, rank_u32)?;
                ctx.set_arg_u32(k, 9, dim_u32)?;
                ctx.set_arg_u32(k, 10, axis_u32)?;
                ctx.set_arg_u32(k, 11, eb_u32)?;
                ctx.set_arg_i32(k, 12, idx_is_i64)
            },
        )?;
        drop(meta_buf);
        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "gather index out of bounds for dim {dim} of size {}",
                x.shape.dims()[dim]
            )));
        }
        Ok((out, cu, hit))
    }

    /// Runs `index_select(x, dim, index)` natively on iGPU across all 17 dtypes with bounds validation.
    pub fn run_index_select(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let idx_is_i64 = index_is_i64(index.dtype, "index_select")?;
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "index_select dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        if index.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "index_select index must be 1-D, got {}",
                index.shape
            )));
        }
        let dims = x.shape.dims();
        let src_dim = dims[dim];
        let out_dim = index.shape.dims()[0];
        let mut out_dims = dims.to_vec();
        out_dims[dim] = out_dim;
        let out_shape = Shape::try_new(&out_dims)?;
        let total = out_shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (idx_mem, idx_off, _idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let out = self.pool.alloc_uninit(total * elem_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let outer_u32 = to_u32(outer, "index_select outer")?;
        let src_dim_u32 = to_u32(src_dim, "index_select src_dim")?;
        let out_dim_u32 = to_u32(out_dim, "index_select out_dim")?;
        let inner_u32 = to_u32(inner, "index_select inner")?;
        let eb_u32 = to_u32(elem_bytes, "index_select elem_bytes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "index_select_bytes",
            GATHER_SELECT_TRI_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, outer_u32)?;
                ctx.set_arg_u32(k, 7, src_dim_u32)?;
                ctx.set_arg_u32(k, 8, out_dim_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_u32(k, 10, eb_u32)?;
                ctx.set_arg_i32(k, 11, idx_is_i64)
            },
        )?;
        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_select index out of bounds for dim {dim} of size {src_dim}"
            )));
        }
        Ok((out_shape, out, cu, hit))
    }

    /// Runs broadcasted `masked_fill(x, mask, value)` natively on iGPU across all 17 dtypes.
    pub fn run_masked_fill(
        &self,
        x: TensorView<'_>,
        mask: TensorView<'_>,
        value: f64,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let elem_bytes = x.dtype.byte_size();
        let bits = encode_scalar_raw_bits(x.dtype, value);
        let mut scalar_bytes = vec![0u8; elem_bytes];
        if elem_bytes <= 8 {
            scalar_bytes.copy_from_slice(&bits.to_le_bytes()[..elem_bytes]);
        } else {
            scalar_bytes[..8].copy_from_slice(&bits.to_le_bytes());
        }
        let fill_buf = self.pool.alloc_from_bytes(&scalar_bytes)?;
        let fill_storage = crate::StorageBuffer::Igpu(fill_buf);
        let scalar_shape = Shape::scalar();
        let scalar_strides = Strides::contiguous(&scalar_shape);
        let fill_view = TensorView {
            buf: &fill_storage,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 0,
            dtype: x.dtype,
        };
        self.run_where(mask, fill_view, x, out_shape)
    }

    /// Runs `tril` (`upper = false`) or `triu` (`upper = true`) natively on iGPU across all 17 dtypes.
    pub fn run_tril_triu(
        &self,
        x: TensorView<'_>,
        diagonal: isize,
        upper: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dims = x.shape.dims();
        if dims.len() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "tril/triu requires input rank >= 2, got {}",
                x.shape
            )));
        }
        let total = x.shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if total == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let rows = dims[dims.len() - 2];
        let cols = dims[dims.len() - 1];
        let batch: usize = dims[..dims.len() - 2].iter().product();

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(total * elem_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let batch_u32 = to_u32(batch, "tril_triu batch")?;
        let rows_u32 = to_u32(rows, "tril_triu rows")?;
        let cols_u32 = to_u32(cols, "tril_triu cols")?;
        let eb_u32 = to_u32(elem_bytes, "tril_triu elem_bytes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "tril_triu_bytes",
            GATHER_SELECT_TRI_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, batch_u32)?;
                ctx.set_arg_u32(k, 4, rows_u32)?;
                ctx.set_arg_u32(k, 5, cols_u32)?;
                ctx.set_arg_i64(k, 6, diagonal as i64)?;
                ctx.set_arg_u32(k, 7, u32::from(upper))?;
                ctx.set_arg_u32(k, 8, eb_u32)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs stable `topk` along `dim` natively on iGPU across all 15 non-complex dtypes
    /// (including `I16`, `U16`, `U32`, `U64`, `F64`), returning `(out_shape, values, i32_indices, cu, hit)`.
    pub fn run_topk(
        &self,
        x: TensorView<'_>,
        k: usize,
        dim: usize,
        largest: bool,
        _sorted: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        if matches!(x.dtype, DType::Complex64 | DType::Complex128) {
            return Err(FireError::DTypeMismatch(format!(
                "sort/topk does not support complex dtype {}",
                x.dtype
            )));
        }
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "topk dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let axis = dims[dim];
        if k > axis {
            return Err(FireError::OutOfBounds(format!(
                "selected index k ({k}) out of range for dim {dim} (size {axis})"
            )));
        }
        if axis > i32::MAX as usize {
            return Err(FireError::OutOfBounds(format!(
                "topk dim {dim} size {axis} exceeds I32"
            )));
        }
        let mut out_dims = dims.to_vec();
        out_dims[dim] = k;
        let out_shape = Shape::try_new(&out_dims)?;
        let out_numel = out_shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let slices = outer * inner;

        let vals = self.pool.alloc_uninit(out_numel * elem_bytes)?;
        let idxs = self.pool.alloc_uninit(out_numel * 4)?;
        let scratch = self.pool.alloc_uninit(slices * axis * 4)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;
        let scratch_mem = require_raw_mem(&scratch)?;

        let outer_u32 = to_u32(outer, "topk outer")?;
        let axis_u32 = to_u32(axis, "topk axis")?;
        let inner_u32 = to_u32(inner, "topk inner")?;
        let k_u32 = to_u32(k, "topk k")?;
        let eb_u32 = to_u32(elem_bytes, "topk elem_bytes")?;
        let dtype_code = all17_dtype_code(x.dtype);

        let (cu, hit) = self.launch_cached_kernel(
            "sort_heapsort_any",
            SORT_TOPK_UNIQUE_SRC,
            &[slices],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, x_mem)?;
                ctx.set_arg_mem(kh, 1, vals_mem)?;
                ctx.set_arg_mem(kh, 2, idxs_mem)?;
                ctx.set_arg_mem(kh, 3, scratch_mem)?;
                ctx.set_arg_u32(kh, 4, x_off)?;
                ctx.set_arg_u32(kh, 5, outer_u32)?;
                ctx.set_arg_u32(kh, 6, axis_u32)?;
                ctx.set_arg_u32(kh, 7, inner_u32)?;
                ctx.set_arg_u32(kh, 8, k_u32)?;
                ctx.set_arg_u32(kh, 9, u32::from(largest))?;
                ctx.set_arg_u32(kh, 10, eb_u32)?;
                ctx.set_arg_i32(kh, 11, dtype_code)
            },
        )?;
        drop(scratch);
        Ok((out_shape, vals, idxs, cu, hit))
    }

    /// Runs stable `sort` along `dim` natively on iGPU across all 15 non-complex dtypes,
    /// returning `(sorted_values, i32_indices, compile_us, hit)`.
    pub fn run_sort(
        &self,
        x: TensorView<'_>,
        dim: usize,
        descending: bool,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "sort dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let (_, vals, idxs, cu, hit) = self.run_topk(x, dims[dim], dim, descending, true)?;
        Ok((vals, idxs, cu, hit))
    }

    /// Runs `unique` natively on iGPU across all 15 non-complex dtypes, returning
    /// `(unique_vals, unique_len, optional_i64_inverse, optional_i64_counts, compile_us, hit)`.
    #[allow(clippy::type_complexity)]
    pub fn run_unique(
        &self,
        x: TensorView<'_>,
        sorted: bool,
        return_inverse: bool,
        return_counts: bool,
    ) -> FireResult<(
        IgpuBuffer,
        usize,
        Option<IgpuBuffer>,
        Option<IgpuBuffer>,
        u64,
        bool,
    )> {
        if matches!(x.dtype, DType::Complex64 | DType::Complex128) {
            return Err(FireError::DTypeMismatch(format!(
                "unique does not support complex dtype {}",
                x.dtype
            )));
        }
        let numel = x.shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if numel == 0 {
            let inv = if return_inverse {
                Some(self.pool.alloc_zeroed(0)?)
            } else {
                None
            };
            let cnt = if return_counts {
                Some(self.pool.alloc_zeroed(0)?)
            } else {
                None
            };
            return Ok((self.pool.alloc_zeroed(0)?, 0, inv, cnt, 0, true));
        }

        let (flat_buf, cu0, hit0) = match self.materialize_contiguous(x)? {
            Some(v) => v,
            None => {
                return Err(FireError::BackendError(
                    "Failed to materialize tensor for unique on iGPU".into(),
                ))
            }
        };
        let flat_shape = Shape::new(&[numel]);
        let flat_strides = Strides::contiguous(&flat_shape);
        let flat_storage = crate::StorageBuffer::Igpu(flat_buf);
        let flat_view = TensorView {
            buf: &flat_storage,
            shape: &flat_shape,
            strides: &flat_strides,
            offset: 0,
            dtype: x.dtype,
        };
        let (sorted_vals, sorted_idxs, cu1, hit1) = self.run_sort(flat_view, 0, false)?;

        let uniq_vals_full = self.pool.alloc_uninit(numel * elem_bytes)?;
        let inv_buf = self
            .pool
            .alloc_uninit(if return_inverse { numel * 8 } else { 8 })?;
        let counts_full = self
            .pool
            .alloc_uninit(if return_counts { numel * 8 } else { 8 })?;
        let first_pos_buf = self.pool.alloc_uninit(numel * 4)?;
        let uniq_len_buf = self.pool.alloc_zeroed(4)?;

        let sv_mem = require_raw_mem(&sorted_vals)?;
        let si_mem = require_raw_mem(&sorted_idxs)?;
        let uv_mem = require_raw_mem(&uniq_vals_full)?;
        let inv_mem = require_raw_mem(&inv_buf)?;
        let cnt_mem = require_raw_mem(&counts_full)?;
        let fp_mem = require_raw_mem(&first_pos_buf)?;
        let ul_mem = require_raw_mem(&uniq_len_buf)?;

        let numel_u32 = to_u32(numel, "unique numel")?;
        let eb_u32 = to_u32(elem_bytes, "unique elem_bytes")?;
        let dtype_code = all17_dtype_code(x.dtype);

        let (cu2, hit2) = self.launch_cached_kernel(
            "unique_compact_sorted",
            SORT_TOPK_UNIQUE_SRC,
            &[1],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, sv_mem)?;
                ctx.set_arg_mem(k, 1, si_mem)?;
                ctx.set_arg_mem(k, 2, uv_mem)?;
                ctx.set_arg_mem(k, 3, inv_mem)?;
                ctx.set_arg_mem(k, 4, cnt_mem)?;
                ctx.set_arg_mem(k, 5, fp_mem)?;
                ctx.set_arg_mem(k, 6, ul_mem)?;
                ctx.set_arg_u32(k, 7, numel_u32)?;
                ctx.set_arg_u32(k, 8, eb_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)?;
                ctx.set_arg_u32(k, 10, u32::from(return_inverse))?;
                ctx.set_arg_u32(k, 11, u32::from(return_counts))
            },
        )?;
        let uniq_len = self.pool.read_u32_scalar(&uniq_len_buf)? as usize;

        if sorted || uniq_len <= 1 {
            let out_vals = self.pool.alloc_uninit(uniq_len * elem_bytes)?;
            self.pool
                .copy_buffer_range(&uniq_vals_full, 0, &out_vals, 0, uniq_len * elem_bytes)?;
            let out_counts = if return_counts {
                let c = self.pool.alloc_uninit(uniq_len * 8)?;
                self.pool
                    .copy_buffer_range(&counts_full, 0, &c, 0, uniq_len * 8)?;
                Some(c)
            } else {
                None
            };
            let out_inv = if return_inverse { Some(inv_buf) } else { None };
            return Ok((
                out_vals,
                uniq_len,
                out_inv,
                out_counts,
                cu0 + cu1 + cu2,
                hit0 && hit1 && hit2,
            ));
        }

        // Preserve first-occurrence order when `sorted == false` by sorting `first_pos[0..uniq_len]`.
        let fp_shape = Shape::new(&[uniq_len]);
        let fp_strides = Strides::contiguous(&fp_shape);
        let fp_storage = crate::StorageBuffer::Igpu(first_pos_buf);
        let fp_view = TensorView {
            buf: &fp_storage,
            shape: &fp_shape,
            strides: &fp_strides,
            offset: 0,
            dtype: DType::I32,
        };
        let (_, order_buf, cu3, hit3) = self.run_sort(fp_view, 0, false)?;

        let out_vals = self.pool.alloc_uninit(uniq_len * elem_bytes)?;
        let out_counts_buf =
            self.pool
                .alloc_uninit(if return_counts { uniq_len * 8 } else { 8 })?;
        let old_to_new = self.pool.alloc_uninit(uniq_len * 4)?;
        let ord_mem = require_raw_mem(&order_buf)?;
        let ov_mem = require_raw_mem(&out_vals)?;
        let oc_mem = require_raw_mem(&out_counts_buf)?;
        let otn_mem = require_raw_mem(&old_to_new)?;
        let ul_u32 = to_u32(uniq_len, "unique uniq_len")?;

        let (cu4, hit4) = self.launch_cached_kernel(
            "unique_reorder_unsorted",
            SORT_TOPK_UNIQUE_SRC,
            &[uniq_len],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, uv_mem)?;
                ctx.set_arg_mem(k, 1, cnt_mem)?;
                ctx.set_arg_mem(k, 2, ord_mem)?;
                ctx.set_arg_mem(k, 3, ov_mem)?;
                ctx.set_arg_mem(k, 4, oc_mem)?;
                ctx.set_arg_mem(k, 5, otn_mem)?;
                ctx.set_arg_u32(k, 6, ul_u32)?;
                ctx.set_arg_u32(k, 7, eb_u32)?;
                ctx.set_arg_u32(k, 8, u32::from(return_counts))
            },
        )?;

        let mut total_cu = cu0 + cu1 + cu2 + cu3 + cu4;
        let mut all_hit = hit0 && hit1 && hit2 && hit3 && hit4;
        let out_inv = if return_inverse {
            let (cu5, hit5) = self.launch_cached_kernel(
                "unique_remap_inverse",
                SORT_TOPK_UNIQUE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, inv_mem)?;
                    ctx.set_arg_mem(k, 1, otn_mem)?;
                    ctx.set_arg_u32(k, 2, numel_u32)
                },
            )?;
            total_cu += cu5;
            all_hit &= hit5;
            Some(inv_buf)
        } else {
            None
        };
        let out_counts = if return_counts {
            Some(out_counts_buf)
        } else {
            None
        };
        Ok((out_vals, uniq_len, out_inv, out_counts, total_cu, all_hit))
    }
}
