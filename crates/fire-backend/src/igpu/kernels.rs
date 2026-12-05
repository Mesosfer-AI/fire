//! Native OpenCL C kernel sources and dynamic fused pointwise shader codegen.

use std::fmt::Write as _;

use crate::{BinaryOp, FusedStep, UnaryOp};

/// Maps [`UnaryOp`] to the opcode switched in [`UNARY_SRC`].
#[inline]
pub(crate) const fn unary_op_code(op: UnaryOp) -> u32 {
    match op {
        UnaryOp::Neg => 0,
        UnaryOp::Abs => 1,
        UnaryOp::Exp => 2,
        UnaryOp::Log => 3,
        UnaryOp::Sqrt => 4,
        UnaryOp::Rsqrt => 5,
        UnaryOp::Silu => 6,
        UnaryOp::Gelu => 7,
        UnaryOp::Relu => 8,
        UnaryOp::Tanh => 9,
        UnaryOp::Sigmoid => 10,
    }
}

/// Maps [`BinaryOp`] to the opcode switched in [`BINARY_DENSE_SRC`] and [`BINARY_BROADCAST_SRC`].
#[inline]
pub(crate) const fn binary_op_code(op: BinaryOp) -> u32 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Maximum => 4,
        BinaryOp::Minimum => 5,
    }
}

/// OpenCL C kernel that materializes any rank <= 6 strided/broadcast `f32` view into contiguous storage.
pub(crate) const STRIDED_COPY_SRC: &str = r#"
__kernel void strided_copy_f32(
    __global const float* src,
    __global float* dst,
    const uint numel,
    const uint rank,
    const uint src_off,
    const uint d0, const uint d1, const uint d2, const uint d3, const uint d4, const uint d5,
    const uint s0, const uint s1, const uint s2, const uint s3, const uint s4, const uint s5
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    uint dims[6] = {d0, d1, d2, d3, d4, d5};
    uint strides[6] = {s0, s1, s2, s3, s4, s5};
    uint rem = gid;
    uint pos = src_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint dim = dims[i];
        uint coord = rem % dim;
        rem /= dim;
        pos += coord * strides[i];
    }
    dst[gid] = src[pos];
}
"#;

/// OpenCL C kernel implementing all 11 unary ops natively on iGPU.
pub(crate) const UNARY_SRC: &str = r#"
__kernel void unary_f32(
    __global const float* x,
    __global float* out,
    const uint x_off,
    const uint numel,
    const uint op_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float v = x[x_off + gid];
    float res = v;
    switch (op_code) {
        case 0u: res = -v; break;
        case 1u: res = fabs(v); break;
        case 2u: res = exp(v); break;
        case 3u: res = log(v); break;
        case 4u: res = sqrt(v); break;
        case 5u: res = 1.0f / sqrt(v); break;
        case 6u: res = v / (1.0f + exp(-v)); break;
        case 7u: res = 0.5f * v * (1.0f + erf(v * 0.7071067811865475244f)); break;
        case 8u: res = isnan(v) ? v : (v > 0.0f ? v : 0.0f); break;
        case 9u: res = tanh(v); break;
        case 10u: res = 1.0f / (1.0f + exp(-v)); break;
        default: break;
    }
    out[gid] = res;
}
"#;

/// Fast dense contiguous OpenCL C binary kernel (matching shapes, zero stride division).
pub(crate) const BINARY_DENSE_SRC: &str = r#"
__kernel void binary_dense_f32(
    __global const float* a,
    __global const float* b,
    __global float* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const uint op_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float av = a[a_off + gid];
    float bv = b[b_off + gid];
    float res = av;
    switch (op_code) {
        case 0u: res = av + bv; break;
        case 1u: res = av - bv; break;
        case 2u: res = av * bv; break;
        case 3u: res = av / bv; break;
        case 4u: res = (isnan(av) || isnan(bv)) ? NAN : fmax(av, bv); break;
        case 5u: res = (isnan(av) || isnan(bv)) ? NAN : fmin(av, bv); break;
        default: break;
    }
    out[gid] = res;
}
"#;

/// General strided & broadcast OpenCL C binary kernel supporting arbitrary layouts up to rank 6.
pub(crate) const BINARY_BROADCAST_SRC: &str = r#"
__kernel void binary_broadcast_f32(
    __global const float* a,
    __global const float* b,
    __global float* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const uint d0, const uint d1, const uint d2, const uint d3, const uint d4, const uint d5,
    const uint as0, const uint as1, const uint as2, const uint as3, const uint as4, const uint as5,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3, const uint bs4, const uint bs5
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    uint dims[6] = {d0, d1, d2, d3, d4, d5};
    uint a_s[6] = {as0, as1, as2, as3, as4, as5};
    uint b_s[6] = {bs0, bs1, bs2, bs3, bs4, bs5};
    uint rem = gid;
    uint ia = a_off;
    uint ib = b_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint dim = dims[i];
        uint coord = rem % dim;
        rem /= dim;
        ia += coord * a_s[i];
        ib += coord * b_s[i];
    }
    float av = a[ia];
    float bv = b[ib];
    float res = av;
    switch (op_code) {
        case 0u: res = av + bv; break;
        case 1u: res = av - bv; break;
        case 2u: res = av * bv; break;
        case 3u: res = av / bv; break;
        case 4u: res = (isnan(av) || isnan(bv)) ? NAN : fmax(av, bv); break;
        case 5u: res = (isnan(av) || isnan(bv)) ? NAN : fmin(av, bv); break;
        default: break;
    }
    out[gid] = res;
}
"#;

/// Numerically stable OpenCL C `softmax` / `log_softmax` kernel along any axis.
pub(crate) const SOFTMAX_SRC: &str = r#"
__kernel void softmax_f32(
    __global const float* x,
    __global float* out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint is_log
) {
    uint gid = get_global_id(0);
    uint total_slices = outer * inner;
    if (gid >= total_slices) return;
    uint o = gid / inner;
    uint i = gid % inner;
    uint base = o * reduce_len * inner + i;
    float max_v = x[x_off + base];
    for (uint k = 1u; k < reduce_len; ++k) {
        float v = x[x_off + base + k * inner];
        if (v > max_v) max_v = v;
    }
    float sum_exp = 0.0f;
    for (uint k = 0u; k < reduce_len; ++k) {
        sum_exp += exp(x[x_off + base + k * inner] - max_v);
    }
    if (is_log != 0u) {
        float lse = log(sum_exp);
        for (uint k = 0u; k < reduce_len; ++k) {
            out[base + k * inner] = (x[x_off + base + k * inner] - max_v) - lse;
        }
    } else {
        float inv_sum = 1.0f / sum_exp;
        for (uint k = 0u; k < reduce_len; ++k) {
            out[base + k * inner] = exp(x[x_off + base + k * inner] - max_v) * inv_sum;
        }
    }
}
"#;

/// Builds local-memory tiled 2D & 3D batched OpenCL C matmul source for work-group tile size `tile`.
pub(crate) fn matmul_tiled_source(tile: usize) -> String {
    format!(
        r#"
#define TILE {tile}
__kernel void matmul_tiled_f32(
    __global const float* A,
    __global const float* B,
    __global float* C,
    const uint batch,
    const uint M,
    const uint N,
    const uint K,
    const uint a_off, const uint sa_b, const uint sa_r, const uint sa_c,
    const uint b_off, const uint sb_b, const uint sb_r, const uint sb_c
) {{
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint col = get_group_id(0) * (uint)TILE + lx;
    uint row = get_group_id(1) * (uint)TILE + ly;
    uint b_idx = get_group_id(2);
    if (b_idx >= batch) return;

    float acc = 0.0f;
    uint num_tiles = (K + (uint)TILE - 1u) / (uint)TILE;
    for (uint t = 0u; t < num_tiles; ++t) {{
        uint a_col = t * (uint)TILE + lx;
        uint b_row = t * (uint)TILE + ly;
        As[ly][lx] = (row < M && a_col < K)
            ? A[a_off + b_idx * sa_b + row * sa_r + a_col * sa_c]
            : 0.0f;
        Bs[ly][lx] = (b_row < K && col < N)
            ? B[b_off + b_idx * sb_b + b_row * sb_r + col * sb_c]
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < (uint)TILE; ++k) {{
            acc += As[ly][k] * Bs[k][lx];
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    if (row < M && col < N) {{
        C[b_idx * M * N + row * N + col] = acc;
    }}
}}
"#
    )
}

/// Axis reduction kernel (`0=Sum`, `1=Mean`, `2=Welford Var (unbiased=false)`, `3=Max`).
pub(crate) const REDUCE_SRC: &str = r#"
__kernel void reduce_f32(
    __global const float* x,
    __global float* out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint op_code
) {
    uint idx = get_global_id(0);
    uint total = outer * inner;
    if (idx >= total) return;
    uint o = idx / inner;
    uint i = idx % inner;
    uint base = x_off + o * reduce_len * inner + i;
    if (op_code == 0u) {
        float acc = 0.0f;
        for (uint k = 0u; k < reduce_len; ++k) {
            acc += x[base + k * inner];
        }
        out[idx] = acc;
    } else if (op_code == 1u) {
        float acc = 0.0f;
        for (uint k = 0u; k < reduce_len; ++k) {
            acc += x[base + k * inner];
        }
        out[idx] = acc / (float)reduce_len;
    } else if (op_code == 2u) {
        float mean = 0.0f;
        float m2 = 0.0f;
        for (uint k = 0u; k < reduce_len; ++k) {
            float v = x[base + k * inner];
            float delta = v - mean;
            mean += delta / (float)(k + 1u);
            float delta2 = v - mean;
            m2 += delta * delta2;
        }
        out[idx] = m2 / (float)reduce_len;
    } else {
        float best = x[base];
        for (uint k = 1u; k < reduce_len; ++k) {
            float v = x[base + k * inner];
            if (isnan(v) || v > best) {
                best = v;
            }
        }
        out[idx] = best;
    }
}
"#;

/// Axis argmax kernel outputting compact `int32` indices.
pub(crate) const ARGMAX_SRC: &str = r#"
__kernel void argmax_f32(
    __global const float* x,
    __global int* out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner
) {
    uint idx = get_global_id(0);
    uint total = outer * inner;
    if (idx >= total) return;
    uint o = idx / inner;
    uint i = idx % inner;
    uint base = x_off + o * reduce_len * inner + i;
    float best = x[base];
    int best_idx = 0;
    for (uint k = 1u; k < reduce_len; ++k) {
        float v = x[base + k * inner];
        if (v > best) {
            best = v;
            best_idx = (int)k;
        }
    }
    out[idx] = best_idx;
}
"#;

/// Fused OpenCL C `rms_norm` kernel along the last dimension.
pub(crate) const RMS_NORM_SRC: &str = r#"
__kernel void rms_norm_f32(
    __global const float* x,
    __global const float* weight,
    __global float* out,
    const uint x_off,
    const uint w_off,
    const uint rows,
    const uint d,
    const float eps
) {
    uint r = get_global_id(0);
    if (r >= rows) return;
    uint base = r * d;
    float sum_sq = 0.0f;
    for (uint j = 0u; j < d; ++j) {
        float v = x[x_off + base + j];
        sum_sq += v * v;
    }
    float inv_rms = 1.0f / sqrt(sum_sq / (float)d + eps);
    for (uint j = 0u; j < d; ++j) {
        out[base + j] = x[x_off + base + j] * inv_rms * weight[w_off + j];
    }
}
"#;

/// Weight-only symmetric per-channel Int8 linear OpenCL C kernel (`char` is signed 8-bit in OpenCL C).
pub(crate) const INT8_LINEAR_SRC: &str = r#"
__kernel void int8_linear_f32(
    __global const float* x,
    __global const char* w_q,
    __global const float* scales,
    __global const float* bias,
    const uint has_bias,
    __global float* out,
    const uint x_off,
    const uint w_off,
    const uint s_off,
    const uint b_off,
    const uint M,
    const uint N,
    const uint K
) {
    uint col = get_global_id(0);
    uint row = get_global_id(1);
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    uint x_base = x_off + row * K;
    uint w_base = w_off + col * K;
    for (uint k = 0u; k < K; ++k) {
        acc += x[x_base + k] * (float)w_q[w_base + k];
    }
    float val = acc * scales[s_off + col];
    if (has_bias != 0u) {
        val += bias[b_off + col];
    }
    out[row * N + col] = val;
}
"#;

/// Generates a single fused OpenCL C kernel for an arbitrary `&[FusedStep]` pointwise chain.
pub(crate) fn build_fused_opencl_source(steps: &[FusedStep], num_inputs: usize) -> String {
    let mut src = String::with_capacity(512 + steps.len() * 64);
    src.push_str("__kernel void fused_pointwise(\n");
    for i in 0..num_inputs {
        let _ = writeln!(src, "    __global const float* in{i},");
    }
    src.push_str("    __global float* out,\n    const uint numel\n) {\n");
    src.push_str("    uint gid = get_global_id(0);\n");
    src.push_str("    if (gid >= numel) return;\n");
    src.push_str("    float acc = 0.0f;\n");

    for &step in steps {
        match step {
            FusedStep::LoadInput(idx) => {
                let _ = writeln!(src, "    acc = in{idx}[gid];");
            }
            FusedStep::AddConst(c) => {
                let lit = format_cl_f32(c);
                let _ = writeln!(src, "    acc = acc + {lit};");
            }
            FusedStep::MulConst(c) => {
                let lit = format_cl_f32(c);
                let _ = writeln!(src, "    acc = acc * {lit};");
            }
            FusedStep::Unary(op) => {
                src.push_str(match op {
                    UnaryOp::Neg => "    acc = -acc;\n",
                    UnaryOp::Abs => "    acc = fabs(acc);\n",
                    UnaryOp::Exp => "    acc = exp(acc);\n",
                    UnaryOp::Log => "    acc = log(acc);\n",
                    UnaryOp::Sqrt => "    acc = sqrt(acc);\n",
                    UnaryOp::Rsqrt => "    acc = 1.0f / sqrt(acc);\n",
                    UnaryOp::Silu => "    acc = acc / (1.0f + exp(-acc));\n",
                    UnaryOp::Gelu => {
                        "    acc = 0.5f * acc * (1.0f + erf(acc * 0.7071067811865475244f));\n"
                    }
                    UnaryOp::Relu => "    acc = isnan(acc) ? acc : (acc > 0.0f ? acc : 0.0f);\n",
                    UnaryOp::Tanh => "    acc = tanh(acc);\n",
                    UnaryOp::Sigmoid => "    acc = 1.0f / (1.0f + exp(-acc));\n",
                });
            }
            FusedStep::BinaryWithInput(op, idx) => {
                let _ = writeln!(src, "    {{ float rhs = in{idx}[gid];");
                src.push_str(match op {
                    BinaryOp::Add => "      acc = acc + rhs; }\n",
                    BinaryOp::Sub => "      acc = acc - rhs; }\n",
                    BinaryOp::Mul => "      acc = acc * rhs; }\n",
                    BinaryOp::Div => "      acc = acc / rhs; }\n",
                    BinaryOp::Maximum => {
                        "      acc = (isnan(acc) || isnan(rhs)) ? NAN : fmax(acc, rhs); }\n"
                    }
                    BinaryOp::Minimum => {
                        "      acc = (isnan(acc) || isnan(rhs)) ? NAN : fmin(acc, rhs); }\n"
                    }
                });
            }
        }
    }

    src.push_str("    out[gid] = acc;\n}\n");
    src
}

fn format_cl_f32(v: f32) -> String {
    if v.is_finite() {
        format!("({v:.9e}f)")
    } else {
        format!("as_float(0x{:08x}u)", v.to_bits())
    }
}
