use crate::igpu::kernels::dtype_conv_header_str;

pub(super) const RMS_NORM_BWD_X_SRC: &str = concat!(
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

pub(super) const RMS_NORM_BWD_W_SRC: &str = concat!(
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

pub(super) const LAYER_NORM_FWD_SRC: &str = concat!(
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

pub(super) const LAYER_NORM_BWD_X_SRC: &str = concat!(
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

pub(super) const LAYER_NORM_BWD_WB_SRC: &str = concat!(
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

pub(super) const EMBEDDING_FWD_SRC: &str = concat!(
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

pub(super) const EMBEDDING_BWD_F32_SRC: &str = concat!(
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

pub(super) const CE_FWD_ROWS_SRC: &str = concat!(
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

pub(super) const CE_REDUCE_LOSS_SRC: &str = concat!(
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

pub(super) const CE_COUNT_VALID_SRC: &str = concat!(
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

pub(super) const CE_BWD_ROWS_SRC: &str = concat!(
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
pub(super) const SDPA_EXT_FWD_SRC: &str = concat!(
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

pub(super) const SDPA_BWD_DELTA_SRC: &str = concat!(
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

pub(super) const SDPA_BWD_DQ_SRC: &str = concat!(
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
pub(super) const SDPA_BWD_DKV_SRC: &str = concat!(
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
