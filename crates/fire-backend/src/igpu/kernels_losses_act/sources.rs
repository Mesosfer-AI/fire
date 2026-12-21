use crate::igpu::kernels::dtype_conv_header_str;

pub(super) const PAD_MODE_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline ulong map_pad_coord_cl(ulong out_coord, ulong in_dim, int pad_left, uint mode_code) {
    long rel = (long)out_coord - (long)pad_left;
    long dim = (long)in_dim;
    if (mode_code == 1u) { // Reflect
        if (rel < 0L) {
            return (ulong)(-rel);
        } else if (rel >= dim) {
            return (ulong)(2L * (dim - 1L) - rel);
        } else {
            return (ulong)rel;
        }
    } else if (mode_code == 2u) { // Replicate
        if (rel < 0L) {
            return 0UL;
        } else if (rel >= dim) {
            return (ulong)(dim - 1L);
        } else {
            return (ulong)rel;
        }
    } else { // Circular (mode_code == 3u)
        long r = rel % dim;
        if (r < 0L) r += dim;
        return (ulong)r;
    }
}

__kernel void pad_mode_fwd(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint out_numel,
    const uint id0,
    const uint id1,
    const uint id2,
    const uint od0,
    const uint od1,
    const uint od2,
    const int pl0,
    const int pl1,
    const int pl2,
    const uint mode_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)out_numel) return;

    ulong tmp = gid;
    ulong ox = tmp % (ulong)od2; tmp /= (ulong)od2;
    ulong oy = tmp % (ulong)od1; tmp /= (ulong)od1;
    ulong oz = tmp % (ulong)od0; tmp /= (ulong)od0;
    ulong o = tmp;

    ulong ix = map_pad_coord_cl(ox, (ulong)id2, pl2, mode_code);
    ulong iy = map_pad_coord_cl(oy, (ulong)id1, pl1, mode_code);
    ulong iz = map_pad_coord_cl(oz, (ulong)id0, pl0, mode_code);

    ulong in_idx = (((o * (ulong)id0 + iz) * (ulong)id1 + iy) * (ulong)id2 + ix);
    float val = load_elem(src, (ulong)src_off + in_idx, dtype_code);
    store_elem(dst, gid, dtype_code, val);
}
"#
);

pub(super) const PAD_MODE_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline ulong map_pad_coord_bwd_cl(ulong out_coord, ulong in_dim, int pad_left, uint mode_code) {
    long rel = (long)out_coord - (long)pad_left;
    long dim = (long)in_dim;
    if (mode_code == 1u) { // Reflect
        if (rel < 0L) {
            return (ulong)(-rel);
        } else if (rel >= dim) {
            return (ulong)(2L * (dim - 1L) - rel);
        } else {
            return (ulong)rel;
        }
    } else if (mode_code == 2u) { // Replicate
        if (rel < 0L) {
            return 0UL;
        } else if (rel >= dim) {
            return (ulong)(dim - 1L);
        } else {
            return (ulong)rel;
        }
    } else { // Circular
        long r = rel % dim;
        if (r < 0L) r += dim;
        return (ulong)r;
    }
}

__kernel void pad_mode_bwd(
    const __global uchar* grad_out,
    volatile __global float* grad_in_f32,
    const uint go_off,
    const uint out_numel,
    const uint id0,
    const uint id1,
    const uint id2,
    const uint od0,
    const uint od1,
    const uint od2,
    const int pl0,
    const int pl1,
    const int pl2,
    const uint mode_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)out_numel) return;

    ulong tmp = gid;
    ulong ox = tmp % (ulong)od2; tmp /= (ulong)od2;
    ulong oy = tmp % (ulong)od1; tmp /= (ulong)od1;
    ulong oz = tmp % (ulong)od0; tmp /= (ulong)od0;
    ulong o = tmp;

    ulong ix = map_pad_coord_bwd_cl(ox, (ulong)id2, pl2, mode_code);
    ulong iy = map_pad_coord_bwd_cl(oy, (ulong)id1, pl1, mode_code);
    ulong iz = map_pad_coord_bwd_cl(oz, (ulong)id0, pl0, mode_code);

    ulong in_idx = (((o * (ulong)id0 + iz) * (ulong)id1 + iy) * (ulong)id2 + ix);
    float gv = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    atomic_add_f32(grad_in_f32 + in_idx, gv);
}
"#
);

pub(super) const EXT_ACT_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline float stable_softplus_f32(float x) {
    if (isnan(x)) return NAN;
    return (x > 0.0f) ? (x + log1p(exp(-x))) : log1p(exp(x));
}

__kernel void ext_act_fwd(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const float p0,
    const float p1,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float xv = load_elem(x, (ulong)x_off + gid, dtype_code);
    float res = 0.0f;
    switch (op_code) {
        case 0u: // LeakyRelu
            res = (xv > 0.0f) ? xv : (xv * p0);
            break;
        case 1u: // Elu
            res = (xv < 0.0f) ? (p0 * expm1(xv)) : xv;
            break;
        case 2u: { // Selu
            const float selu_scale = 1.0507009873554805f;
            const float selu_alpha_scale = 1.7580993408473769f;
            res = (xv < 0.0f) ? (selu_alpha_scale * expm1(xv)) : (selu_scale * xv);
            break;
        }
        case 3u: // Celu
            res = (xv < 0.0f) ? (p0 * expm1(xv / p0)) : xv;
            break;
        case 4u: // Mish
            if (isnan(xv)) {
                res = NAN;
            } else if (isinf(xv)) {
                res = (xv > 0.0f) ? INFINITY : 0.0f;
            } else {
                res = xv * tanh(stable_softplus_f32(xv));
            }
            break;
        case 5u: // Hardswish
            if (xv <= -3.0f) {
                res = 0.0f;
            } else if (xv >= 3.0f) {
                res = xv;
            } else {
                res = xv * (xv + 3.0f) / 6.0f;
            }
            break;
        case 6u: // Hardsigmoid
            if (xv <= -3.0f) {
                res = 0.0f;
            } else if (xv >= 3.0f) {
                res = 1.0f;
            } else {
                res = xv / 6.0f + 0.5f;
            }
            break;
        case 7u: // Hardtanh
            if (isnan(xv)) {
                res = NAN;
            } else if (xv < p0) {
                res = p0;
            } else if (xv > p1) {
                res = p1;
            } else {
                res = xv;
            }
            break;
        case 8u: { // Softplus
            float xb = xv * p0;
            res = (xb > p1) ? xv : (stable_softplus_f32(xb) / p0);
            break;
        }
        case 9u: // Softsign
            res = xv / (1.0f + fabs(xv));
            break;
        case 10u: // LogSigmoid
            if (isnan(xv)) {
                res = NAN;
            } else {
                res = fmin(xv, 0.0f) - log1p(exp(-fabs(xv)));
            }
            break;
        default:
            res = xv;
            break;
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(super) const EXT_ACT_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline float stable_sigmoid_bwd_f32(float x) {
    if (isnan(x)) return NAN;
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    } else {
        float e = exp(x);
        return e / (1.0f + e);
    }
}

static inline float stable_softplus_bwd_f32(float x) {
    if (isnan(x)) return NAN;
    return (x > 0.0f) ? (x + log1p(exp(-x))) : log1p(exp(x));
}

__kernel void ext_act_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* out,
    const uint go_off,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const float p0,
    const float p1,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float gv = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    float xv = load_elem(x, (ulong)x_off + gid, dtype_code);
    float res = 0.0f;
    switch (op_code) {
        case 0u: // LeakyRelu
            res = (xv > 0.0f) ? gv : (gv * p0);
            break;
        case 1u: // Elu
            res = (xv <= 0.0f) ? (gv * p0 * exp(xv)) : gv;
            break;
        case 2u: { // Selu
            const float selu_scale = 1.0507009873554805f;
            const float selu_alpha_scale = 1.7580993408473769f;
            res = (xv <= 0.0f) ? (gv * selu_alpha_scale * exp(xv)) : (gv * selu_scale);
            break;
        }
        case 3u: // Celu
            res = (xv <= 0.0f) ? (gv * exp(xv / p0)) : gv;
            break;
        case 4u: // Mish
            if (isnan(xv)) {
                res = NAN;
            } else if (isinf(xv)) {
                res = (xv > 0.0f) ? gv : 0.0f;
            } else {
                float sp = stable_softplus_bwd_f32(xv);
                float tsp = tanh(sp);
                float sig = stable_sigmoid_bwd_f32(xv);
                res = gv * (tsp + xv * sig * (1.0f - tsp * tsp));
            }
            break;
        case 5u: // Hardswish
            if (xv <= -3.0f) {
                res = 0.0f;
            } else if (xv >= 3.0f) {
                res = gv;
            } else {
                res = gv * (xv / 3.0f + 0.5f);
            }
            break;
        case 6u: // Hardsigmoid
            res = (xv > -3.0f && xv < 3.0f) ? (gv / 6.0f) : 0.0f;
            break;
        case 7u: // Hardtanh
            res = (xv <= p0 || xv >= p1) ? 0.0f : gv;
            break;
        case 8u: { // Softplus
            float xb = xv * p0;
            res = (xb > p1) ? gv : (gv * stable_sigmoid_bwd_f32(xb));
            break;
        }
        case 9u: { // Softsign
            float denom = 1.0f + fabs(xv);
            res = gv / (denom * denom);
            break;
        }
        case 10u: // LogSigmoid
            res = gv * stable_sigmoid_bwd_f32(-xv);
            break;
        default:
            res = gv;
            break;
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(super) const PRELU_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void prelu_fwd(
    const __global uchar* x,
    const __global uchar* w,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint numel,
    const uint channels,
    const uint inner,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong c = (gid / (ulong)inner) % (ulong)channels;
    float xv = load_elem(x, (ulong)x_off + gid, dtype_code);
    float wv = load_elem(w, (ulong)w_off + c, dtype_code);
    float res = (xv > 0.0f) ? xv : (wv * xv);
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(super) const PRELU_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void prelu_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* w,
    __global uchar* grad_x,
    volatile __global float* grad_w_f32,
    const uint go_off,
    const uint x_off,
    const uint w_off,
    const uint numel,
    const uint channels,
    const uint inner,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong c = (gid / (ulong)inner) % (ulong)channels;
    float gv = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    float xv = load_elem(x, (ulong)x_off + gid, dtype_code);
    float wv = load_elem(w, (ulong)w_off + c, dtype_code);
    float gx;
    if (xv > 0.0f) {
        gx = gv;
    } else {
        gx = wv * gv;
        atomic_add_f32(grad_w_f32 + c, xv * gv);
    }
    store_elem(grad_x, gid, dtype_code, gx);
}
"#
);

pub(super) const POINTWISE_LOSS_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void pointwise_loss_fwd(
    const __global uchar* input,
    const __global uchar* target,
    __global uchar* out,
    volatile __global uint* oob_flag,
    const uint x_off,
    const uint t_off,
    const uint numel,
    const uint op_code,
    const float param,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float x = load_elem(input, (ulong)x_off + gid, dtype_code);
    float t = load_elem(target, (ulong)t_off + gid, dtype_code);
    float res = 0.0f;
    if (op_code == 0u) { // SmoothL1 (param = beta > 0)
        float d = fabs(x - t);
        res = (d < param) ? (0.5f * d * d / param) : (d - 0.5f * param);
    } else if (op_code == 1u) { // Huber (param = delta > 0)
        float d = fabs(x - t);
        res = (d < param) ? (0.5f * d * d) : (param * (d - 0.5f * param));
    } else if (op_code == 2u) { // BinaryCrossEntropy
        if (!(x >= 0.0f && x <= 1.0f) || !(t >= 0.0f && t <= 1.0f)) {
            atomic_or(oob_flag, 1u);
            res = NAN;
        } else {
            float log_p = (x <= 0.0f) ? -100.0f : fmax(log(x), -100.0f);
            float log_1mp = (x >= 1.0f) ? -100.0f : fmax(log1p(-x), -100.0f);
            res = (t - 1.0f) * log_1mp - t * log_p;
        }
    } else if (op_code == 3u) { // KlDiv (!log_target)
        if (isnan(x) || isnan(t)) {
            res = NAN;
        } else if (t == 0.0f) {
            res = 0.0f;
        } else {
            res = t * (log(t) - x);
        }
    } else { // KlDivLogTarget (op_code == 4u)
        res = exp(t) * (t - x);
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(super) const POINTWISE_LOSS_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void pointwise_loss_bwd(
    const __global uchar* grad_out,
    const __global uchar* input,
    const __global uchar* target,
    __global uchar* grad_input,
    __global uchar* grad_target,
    const uint g_off,
    const uint x_off,
    const uint t_off,
    const uint numel,
    const uint op_code,
    const float param,
    const uint need_input,
    const uint need_target,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float g = load_elem(grad_out, (ulong)g_off + gid, dtype_code);
    float x = load_elem(input, (ulong)x_off + gid, dtype_code);
    float t = load_elem(target, (ulong)t_off + gid, dtype_code);
    float gx = 0.0f;
    float gt = 0.0f;

    if (op_code == 0u) { // SmoothL1
        float diff = x - t;
        if (diff <= -param) {
            gx = -g;
        } else if (diff >= param) {
            gx = g;
        } else {
            gx = g * diff / param;
        }
        gt = -gx;
    } else if (op_code == 1u) { // Huber
        float diff = x - t;
        if (diff <= -param) {
            gx = -g * param;
        } else if (diff >= param) {
            gx = g * param;
        } else {
            gx = g * diff;
        }
        gt = -gx;
    } else if (op_code == 2u) { // BinaryCrossEntropy
        float denom = fmax((1.0f - x) * x, 1e-12f);
        gx = g * (x - t) / denom;
        if (need_target != 0u) {
            float log_p = (x <= 0.0f) ? -100.0f : fmax(log(x), -100.0f);
            float log_1mp = (x >= 1.0f) ? -100.0f : fmax(log1p(-x), -100.0f);
            gt = g * (log_1mp - log_p);
        }
    } else if (op_code == 3u) { // KlDiv (!log_target)
        if (isnan(x) || isnan(t)) {
            gx = NAN;
            gt = NAN;
        } else if (t == 0.0f) {
            gx = 0.0f;
            gt = 0.0f;
        } else {
            gx = -g * t;
            if (need_target != 0u) {
                gt = g * (log(t) + 1.0f - x);
            }
        }
    } else { // KlDivLogTarget
        float et = exp(t);
        gx = -g * et;
        if (need_target != 0u) {
            gt = g * et * (t - x + 1.0f);
        }
    }

    if (need_input != 0u) {
        store_elem(grad_input, gid, dtype_code, gx);
    }
    if (need_target != 0u) {
        store_elem(grad_target, gid, dtype_code, gt);
    }
}
"#
);

pub(super) const NLL_LOSS_ELEM_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline long load_target_idx(const __global uchar* t, ulong idx, int is_i64) {
    if (is_i64 != 0) {
        return ((const __global long*)t)[idx];
    } else {
        return (long)(((const __global int*)t)[idx]);
    }
}

__kernel void nll_loss_elem_fwd(
    const __global uchar* input,
    const __global uchar* target,
    const __global uchar* weight,
    __global uchar* out_elem,
    __global float* out_loss_f32,
    __global float* out_weight_f32,
    volatile __global uint* oob_flag,
    const uint x_off,
    const uint t_off,
    const uint w_off,
    const uint has_weight,
    const uint write_reduced_f32,
    const uint classes,
    const uint spatial,
    const uint total_pos,
    const long ignore_index,
    const int target_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_pos) return;
    long tgt = load_target_idx(target, (ulong)t_off + gid, target_is_i64);
    float loss_v = 0.0f;
    float w_v = 0.0f;
    if (tgt != ignore_index) {
        if (tgt < 0L || tgt >= (long)classes) {
            atomic_or(oob_flag, 1u);
            loss_v = NAN;
        } else {
            ulong n = gid / (ulong)spatial;
            ulong s = gid % (ulong)spatial;
            ulong in_idx = (n * (ulong)classes + (ulong)tgt) * (ulong)spatial + s;
            float xv = load_elem(input, (ulong)x_off + in_idx, dtype_code);
            w_v = (has_weight != 0u) ? load_elem(weight, (ulong)w_off + (ulong)tgt, dtype_code) : 1.0f;
            loss_v = -xv * w_v;
        }
    }
    if (write_reduced_f32 != 0u) {
        out_loss_f32[gid] = loss_v;
        out_weight_f32[gid] = w_v;
    } else {
        store_elem(out_elem, gid, dtype_code, loss_v);
    }
}
"#
);

pub(super) const NLL_LOSS_REDUCE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void nll_loss_reduce(
    const __global float* losses,
    const __global float* weights,
    __global uchar* out_scalar,
    __global float* total_weight_out,
    const uint total_pos,
    const uint is_mean,
    const int dtype_code
) {
    __local float l_loss[64];
    __local float l_weight[64];
    uint lid = (uint)get_local_id(0);
    uint lsize = (uint)get_local_size(0);

    float sum_l = 0.0f;
    float sum_w = 0.0f;
    for (uint i = lid; i < total_pos; i += lsize) {
        sum_l += losses[i];
        sum_w += weights[i];
    }
    l_loss[lid] = sum_l;
    l_weight[lid] = sum_w;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            l_loss[lid] += l_loss[lid + stride];
            l_weight[lid] += l_weight[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        float tl = l_loss[0];
        float tw = l_weight[0];
        total_weight_out[0] = tw;
        float res = (is_mean != 0u) ? (tl / tw) : tl;
        store_elem(out_scalar, 0UL, dtype_code, res);
    }
}
"#
);

pub(super) const NLL_LOSS_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline long load_target_bwd_idx(const __global uchar* t, ulong idx, int is_i64) {
    if (is_i64 != 0) {
        return ((const __global long*)t)[idx];
    } else {
        return (long)(((const __global int*)t)[idx]);
    }
}

__kernel void nll_loss_bwd(
    const __global uchar* grad_out,
    const __global uchar* target,
    const __global uchar* weight,
    const __global float* total_weight_buf,
    __global uchar* grad_in,
    volatile __global uint* oob_flag,
    const uint go_off,
    const uint t_off,
    const uint w_off,
    const uint tw_off,
    const uint has_weight,
    const uint red_code,
    const uint classes,
    const uint spatial,
    const uint total_pos,
    const long ignore_index,
    const int target_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_pos) return;
    long tgt = load_target_bwd_idx(target, (ulong)t_off + gid, target_is_i64);
    if (tgt == ignore_index) return;
    if (tgt < 0L || tgt >= (long)classes) {
        atomic_or(oob_flag, 1u);
        return;
    }

    float w_v = (has_weight != 0u) ? load_elem(weight, (ulong)w_off + (ulong)tgt, dtype_code) : 1.0f;
    float g_val;
    if (red_code == 0u) { // None
        g_val = -w_v * load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    } else if (red_code == 1u) { // Mean
        float g0 = load_elem(grad_out, (ulong)go_off, dtype_code);
        float tw = total_weight_buf[(ulong)tw_off];
        g_val = -(g0 / tw) * w_v;
    } else { // Sum
        float g0 = load_elem(grad_out, (ulong)go_off, dtype_code);
        g_val = -g0 * w_v;
    }

    ulong n = gid / (ulong)spatial;
    ulong s = gid % (ulong)spatial;
    ulong in_idx = (n * (ulong)classes + (ulong)tgt) * (ulong)spatial + s;
    store_elem(grad_in, in_idx, dtype_code, g_val);
}
"#
);

pub(super) const CTC_LOSS_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline long load_ctc_target(const __global uchar* targets, ulong idx, int is_i64) {
    if (is_i64 != 0) {
        return ((const __global long*)targets)[idx];
    } else {
        return (long)(((const __global int*)targets)[idx]);
    }
}

static inline long ctc_prime(
    const __global uchar* targets,
    uint t_off,
    uint tg_batch_off,
    uint s,
    uint blank,
    int is_i64
) {
    if ((s & 1u) == 0u) {
        return (long)blank;
    }
    return load_ctc_target(targets, (ulong)t_off + (ulong)tg_batch_off + (ulong)(s >> 1u), is_i64);
}

__kernel void ctc_loss_fwd(
    const __global uchar* log_probs,
    const __global uchar* targets,
    const __global uint* input_lengths,
    const __global uint* target_lengths,
    const __global uint* tg_batch_offsets,
    __global uchar* loss_out,
    __global float* raw_nll_out,
    __global float* log_alpha_out,
    volatile __global uint* oob_flag,
    const uint lp_off,
    const uint t_off,
    const uint max_t,
    const uint batch,
    const uint classes,
    const uint s_len,
    const uint blank,
    const uint zero_infinity,
    const int target_is_i64,
    const int dtype_code
) {
    ulong b_ul = (ulong)get_global_id(0);
    if (b_ul >= (ulong)batch) return;
    uint b = (uint)b_ul;
    uint il = input_lengths[b];
    uint tl = target_lengths[b];
    uint tg_off = tg_batch_offsets[b];

    for (uint i = 0u; i < tl; ++i) {
        long lbl = load_ctc_target(targets, (ulong)t_off + (ulong)tg_off + (ulong)i, target_is_i64);
        if (lbl < 0L || lbl >= (long)classes) {
            atomic_or(oob_flag, 1u);
            return;
        }
    }

    ulong a_base = b_ul * (ulong)max_t * (ulong)s_len;
    ulong nc = (ulong)batch * (ulong)classes;
    const float neginf = -INFINITY;

    if (il == 0u) {
        float nll = (tl == 0u) ? 0.0f : INFINITY;
        raw_nll_out[b] = nll;
        float out_v = (zero_infinity != 0u && isinf(nll) && nll > 0.0f) ? 0.0f : nll;
        store_elem(loss_out, b_ul, dtype_code, out_v);
        return;
    }

    uint cur_s_len = 2u * tl + 1u;
    for (uint s = 0u; s < cur_s_len; ++s) {
        log_alpha_out[a_base + (ulong)s] = neginf;
    }
    log_alpha_out[a_base] = load_elem(
        log_probs,
        (ulong)lp_off + b_ul * (ulong)classes + (ulong)blank,
        dtype_code
    );
    if (tl > 0u) {
        ulong c1 = (ulong)ctc_prime(targets, t_off, tg_off, 1u, blank, target_is_i64);
        log_alpha_out[a_base + 1UL] = load_elem(
            log_probs,
            (ulong)lp_off + b_ul * (ulong)classes + c1,
            dtype_code
        );
    }

    for (uint t = 1u; t < il; ++t) {
        ulong prev_row = a_base + (ulong)(t - 1u) * (ulong)s_len;
        ulong curr_row = a_base + (ulong)t * (ulong)s_len;
        ulong lp_row = (ulong)lp_off + (ulong)t * nc + b_ul * (ulong)classes;
        for (uint s = 0u; s < cur_s_len; ++s) {
            long c = ctc_prime(targets, t_off, tg_off, s, blank, target_is_i64);
            float la1 = log_alpha_out[prev_row + (ulong)s];
            float lamax = la1;
            float la2 = neginf;
            float la3 = neginf;
            if (s > 0u) {
                la2 = log_alpha_out[prev_row + (ulong)(s - 1u)];
                if (la2 > lamax) lamax = la2;
            }
            if (s > 1u && ctc_prime(targets, t_off, tg_off, s - 2u, blank, target_is_i64) != c) {
                la3 = log_alpha_out[prev_row + (ulong)(s - 2u)];
                if (la3 > lamax) lamax = la3;
            }
            if (lamax == neginf) lamax = 0.0f;
            float lp = load_elem(log_probs, lp_row + (ulong)c, dtype_code);
            log_alpha_out[curr_row + (ulong)s] =
                log(exp(la1 - lamax) + exp(la2 - lamax) + exp(la3 - lamax)) + lamax + lp;
        }
    }

    ulong last_row = a_base + (ulong)(il - 1u) * (ulong)s_len;
    float nll;
    if (tl == 0u) {
        nll = -log_alpha_out[last_row];
    } else {
        float l1 = log_alpha_out[last_row + (ulong)(2u * tl)];
        float l2 = log_alpha_out[last_row + (ulong)(2u * tl - 1u)];
        float m = fmax(l1, l2);
        if (m == neginf) m = 0.0f;
        nll = -(log(exp(l1 - m) + exp(l2 - m)) + m);
    }
    raw_nll_out[b] = nll;
    float out_v = (zero_infinity != 0u && isinf(nll) && nll > 0.0f) ? 0.0f : nll;
    store_elem(loss_out, b_ul, dtype_code, out_v);
}
"#
);

pub(super) const CTC_LOSS_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline long load_ctc_target_bwd(const __global uchar* targets, ulong idx, int is_i64) {
    if (is_i64 != 0) {
        return ((const __global long*)targets)[idx];
    } else {
        return (long)(((const __global int*)targets)[idx]);
    }
}

static inline long ctc_prime_bwd(
    const __global uchar* targets,
    uint t_off,
    uint tg_batch_off,
    uint s,
    uint blank,
    int is_i64
) {
    if ((s & 1u) == 0u) {
        return (long)blank;
    }
    return load_ctc_target_bwd(targets, (ulong)t_off + (ulong)tg_batch_off + (ulong)(s >> 1u), is_i64);
}

static inline float logaddexp_f32(float a, float b) {
    const float neginf = -INFINITY;
    if (a == neginf) return b;
    if (b == neginf) return a;
    float m = fmax(a, b);
    return log(exp(a - m) + exp(b - m)) + m;
}

__kernel void ctc_loss_bwd(
    const __global uchar* grad_out,
    const __global uchar* log_probs,
    const __global uchar* targets,
    const __global float* raw_nll,
    const __global float* log_alpha,
    const __global uint* input_lengths,
    const __global uint* target_lengths,
    const __global uint* tg_batch_offsets,
    __global float* beta_scratch,
    __global float* grad_acc,
    __global uchar* grad_in,
    volatile __global uint* oob_flag,
    const uint go_off,
    const uint lp_off,
    const uint t_off,
    const uint nll_off,
    const uint alpha_off,
    const uint max_t,
    const uint batch,
    const uint classes,
    const uint s_len,
    const uint blank,
    const uint zero_infinity,
    const int target_is_i64,
    const int dtype_code
) {
    ulong b_ul = (ulong)get_global_id(0);
    if (b_ul >= (ulong)batch) return;
    uint b = (uint)b_ul;
    uint tl = target_lengths[b];
    uint tg_off = tg_batch_offsets[b];

    for (uint i = 0u; i < tl; ++i) {
        long lbl = load_ctc_target_bwd(targets, (ulong)t_off + (ulong)tg_off + (ulong)i, target_is_i64);
        if (lbl < 0L || lbl >= (long)classes) {
            atomic_or(oob_flag, 1u);
            return;
        }
    }

    ulong nc = (ulong)batch * (ulong)classes;
    float nll = raw_nll[(ulong)nll_off + b_ul];
    uint il = input_lengths[b];

    if ((zero_infinity != 0u && isinf(nll) && nll > 0.0f) || il == 0u) {
        for (uint t = 0u; t < max_t; ++t) {
            ulong row = (ulong)t * nc + b_ul * (ulong)classes;
            for (uint c = 0u; c < classes; ++c) {
                store_elem(grad_in, row + (ulong)c, dtype_code, 0.0f);
            }
        }
        return;
    }

    uint cur_s_len = 2u * tl + 1u;
    const float neginf = -INFINITY;

    ulong a_base = (ulong)alpha_off + b_ul * (ulong)max_t * (ulong)s_len;
    ulong ga_base = b_ul * (ulong)max_t * (ulong)classes;
    ulong beta0_off = b_ul * 2UL * (ulong)s_len;
    ulong beta1_off = beta0_off + (ulong)s_len;

    for (uint t = 0u; t < il; ++t) {
        ulong ga_row = ga_base + (ulong)t * (ulong)classes;
        for (uint c = 0u; c < classes; ++c) {
            grad_acc[ga_row + (ulong)c] = neginf;
        }
    }
    for (uint s = 0u; s < cur_s_len; ++s) {
        beta_scratch[beta0_off + (ulong)s] = neginf;
    }

    uint last_t = il - 1u;
    ulong lp_last_row = (ulong)lp_off + (ulong)last_t * nc + b_ul * (ulong)classes;
    ulong ga_last_row = ga_base + (ulong)last_t * (ulong)classes;
    ulong a_last_row = a_base + (ulong)last_t * (ulong)s_len;

    float lb_blank = load_elem(log_probs, lp_last_row + (ulong)blank, dtype_code);
    beta_scratch[beta0_off + (ulong)(2u * tl)] = lb_blank;
    grad_acc[ga_last_row + (ulong)blank] = logaddexp_f32(
        grad_acc[ga_last_row + (ulong)blank],
        log_alpha[a_last_row + (ulong)(2u * tl)] + lb_blank
    );

    if (tl > 0u) {
        ulong c_last = (ulong)ctc_prime_bwd(targets, t_off, tg_off, 2u * tl - 1u, blank, target_is_i64);
        float lb_last = load_elem(log_probs, lp_last_row + c_last, dtype_code);
        beta_scratch[beta0_off + (ulong)(2u * tl - 1u)] = lb_last;
        grad_acc[ga_last_row + c_last] = logaddexp_f32(
            grad_acc[ga_last_row + c_last],
            log_alpha[a_last_row + (ulong)(2u * tl - 1u)] + lb_last
        );
    }

    ulong next_off = beta0_off;
    ulong curr_off = beta1_off;
    for (uint t = il - 1u; t-- > 0u; ) {
        ulong lp_row = (ulong)lp_off + (ulong)t * nc + b_ul * (ulong)classes;
        ulong ga_row = ga_base + (ulong)t * (ulong)classes;
        ulong a_row = a_base + (ulong)t * (ulong)s_len;
        for (uint s = 2u * tl + 1u; s-- > 0u; ) {
            long c = ctc_prime_bwd(targets, t_off, tg_off, s, blank, target_is_i64);
            float lb1 = beta_scratch[next_off + (ulong)s];
            float lbmax = lb1;
            float lb2 = neginf;
            float lb3 = neginf;
            if (s < 2u * tl) {
                lb2 = beta_scratch[next_off + (ulong)(s + 1u)];
                if (lb2 > lbmax) lbmax = lb2;
            }
            if (s + 1u < 2u * tl &&
                ctc_prime_bwd(targets, t_off, tg_off, s + 2u, blank, target_is_i64) != c) {
                lb3 = beta_scratch[next_off + (ulong)(s + 2u)];
                if (lb3 > lbmax) lbmax = lb3;
            }
            if (lbmax == neginf) lbmax = 0.0f;
            float lp = load_elem(log_probs, lp_row + (ulong)c, dtype_code);
            float lb = log(exp(lb1 - lbmax) + exp(lb2 - lbmax) + exp(lb3 - lbmax)) + lbmax + lp;
            beta_scratch[curr_off + (ulong)s] = lb;
            float lab = log_alpha[a_row + (ulong)s] + lb;
            grad_acc[ga_row + (ulong)c] = logaddexp_f32(grad_acc[ga_row + (ulong)c], lab);
        }
        ulong tmp = next_off;
        next_off = curr_off;
        curr_off = tmp;
    }

    float gr = load_elem(grad_out, (ulong)go_off + b_ul, dtype_code);
    for (uint t = 0u; t < il; ++t) {
        ulong lp_row = (ulong)lp_off + (ulong)t * nc + b_ul * (ulong)classes;
        ulong ga_row = ga_base + (ulong)t * (ulong)classes;
        ulong gi_row = (ulong)t * nc + b_ul * (ulong)classes;
        for (uint c = 0u; c < classes; ++c) {
            float res = grad_acc[ga_row + (ulong)c];
            float lp = load_elem(log_probs, lp_row + (ulong)c, dtype_code);
            float g_val = (res == neginf && isfinite(nll))
                ? (exp(lp) * gr)
                : ((exp(lp) - exp(res + nll - lp)) * gr);
            store_elem(grad_in, gi_row + (ulong)c, dtype_code, g_val);
        }
    }
    for (uint t = il; t < max_t; ++t) {
        ulong gi_row = (ulong)t * nc + b_ul * (ulong)classes;
        for (uint c = 0u; c < classes; ++c) {
            store_elem(grad_in, gi_row + (ulong)c, dtype_code, 0.0f);
        }
    }
}
"#
);
