//! OpenCL 1.2/3.0 zero-fallback iGPU kernels for INT4/NF4 dequant/linear and fake quantization.
//!
//! All kernels target portable OpenCL 1.2/3.0 (no `cl_khr_fp16`), use 64-bit `ulong` element
//! indexing, and execute natively on `Device::Igpu` for `F32`, `F16`, and `BF16` with
//! `cpu_fallback_ops == 0`.

use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::quant_adv::{
    validate_fake_quantize_per_channel, validate_fake_quantize_per_tensor,
    validate_fake_quantize_per_tensor_zp, validate_int4_weight, validate_linear_backward_x,
    validate_linear_input, validate_nf4_weight,
};
use crate::igpu::kernels::dtype_conv_header_str;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{float_dtype_code, require_raw_mem, to_u32, IgpuContext};
use crate::TensorView;

// ============================================================================
// OpenCL C 1.2 / 3.0 Kernel Sources
// ============================================================================

macro_rules! nf4_helper_str {
    () => {
        r#"
__constant float NF4_CB[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f
};

static inline float nf4_weight_at(
    const __global uchar* w_packed,
    const __global uchar* absmax,
    const __global float* dq_scales,
    ulong w_off,
    ulong abs_off,
    ulong dq_off,
    uint has_dq,
    ulong block_size,
    ulong dq_block_size,
    ulong flat_idx
) {
    uint byte_u = (uint)w_packed[w_off + (flat_idx >> 1UL)];
    uint nibble = ((flat_idx & 1UL) == 0UL) ? (byte_u & 0x0Fu) : ((byte_u >> 4u) & 0x0Fu);
    ulong blk = flat_idx / block_size;
    float s;
    if (has_dq != 0u) {
        float q_abs = (float)absmax[abs_off + blk];
        float s2 = dq_scales[dq_off + (blk / dq_block_size)];
        s = q_abs * s2;
    } else {
        s = ((const __global float*)absmax)[abs_off + blk];
    }
    return NF4_CB[nibble] * s;
}
"#
    };
}

macro_rules! zp_loader_str {
    () => {
        r#"
static inline long load_zp_long(const __global uchar* buf, ulong idx, int zp_code) {
    if (zp_code == 3) {
        return (long)(((const __global int*)buf)[idx]);
    } else {
        return ((const __global long*)buf)[idx];
    }
}
"#
    };
}

const INT4_DEQUANT_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void int4_dequant(
    const __global uchar* w_packed,
    const __global float* scales,
    const __global uchar* zeros,
    __global uchar* out,
    const uint w_off,
    const uint s_off,
    const uint z_off,
    const uint has_zeros,
    const uint out_features,
    const uint in_features,
    const uint packed_cols,
    const uint group_size,
    const uint num_groups,
    const int out_dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)out_features * (ulong)in_features;
    if (gid >= total) return;

    ulong o = gid / (ulong)in_features;
    ulong k = gid % (ulong)in_features;
    ulong byte_idx = (ulong)w_off + o * (ulong)packed_cols + (k >> 1UL);
    uint byte_u = (uint)w_packed[byte_idx];
    uint nibble = ((k & 1UL) == 0UL) ? (byte_u & 0x0Fu) : ((byte_u >> 4u) & 0x0Fu);

    ulong g_idx = o * (ulong)num_groups + (k / (ulong)group_size);
    float s = scales[(ulong)s_off + g_idx];
    float zp = (has_zeros != 0u) ? (float)zeros[(ulong)z_off + g_idx] : 8.0f;
    float w_hat = ((float)nibble - zp) * s;
    store_elem(out, gid, out_dtype_code, w_hat);
}
"#
);

const INT4_LINEAR_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void int4_linear(
    const __global uchar* x,
    const __global uchar* w_packed,
    const __global float* scales,
    const __global uchar* zeros,
    const __global uchar* bias,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint s_off,
    const uint z_off,
    const uint b_off,
    const uint has_zeros,
    const uint has_bias,
    const uint M,
    const uint out_features,
    const uint in_features,
    const uint packed_cols,
    const uint group_size,
    const uint num_groups,
    const int dtype_code
) {
    ulong o = (ulong)get_global_id(0);
    ulong m = (ulong)get_global_id(1);
    if (m >= (ulong)M || o >= (ulong)out_features) return;

    ulong x_base = (ulong)x_off + m * (ulong)in_features;
    ulong w_row_base = (ulong)w_off + o * (ulong)packed_cols;
    ulong sg_row_base = o * (ulong)num_groups;

    float acc = 0.0f;
    for (ulong k = 0UL; k < (ulong)in_features; ++k) {
        float xv = load_elem(x, x_base + k, dtype_code);
        uint byte_u = (uint)w_packed[w_row_base + (k >> 1UL)];
        uint nibble = ((k & 1UL) == 0UL) ? (byte_u & 0x0Fu) : ((byte_u >> 4u) & 0x0Fu);
        ulong g = k / (ulong)group_size;
        float s = scales[(ulong)s_off + sg_row_base + g];
        float zp = (has_zeros != 0u) ? (float)zeros[(ulong)z_off + sg_row_base + g] : 8.0f;
        float w_hat = ((float)nibble - zp) * s;
        acc += xv * w_hat;
    }
    if (has_bias != 0u) {
        acc += load_elem(bias, (ulong)b_off + o, dtype_code);
    }
    store_elem(out, m * (ulong)out_features + o, dtype_code, acc);
}
"#
);

const INT4_LINEAR_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void int4_linear_bwd_x(
    const __global uchar* grad_out,
    const __global uchar* w_packed,
    const __global float* scales,
    const __global uchar* zeros,
    __global uchar* grad_x,
    const uint go_off,
    const uint w_off,
    const uint s_off,
    const uint z_off,
    const uint has_zeros,
    const uint M,
    const uint out_features,
    const uint in_features,
    const uint packed_cols,
    const uint group_size,
    const uint num_groups,
    const int dtype_code
) {
    ulong k = (ulong)get_global_id(0);
    ulong m = (ulong)get_global_id(1);
    if (m >= (ulong)M || k >= (ulong)in_features) return;

    ulong go_base = (ulong)go_off + m * (ulong)out_features;
    ulong byte_col = k >> 1UL;
    uint is_odd = (uint)(k & 1UL);
    ulong g = k / (ulong)group_size;

    float acc = 0.0f;
    for (ulong o = 0UL; o < (ulong)out_features; ++o) {
        float gv = load_elem(grad_out, go_base + o, dtype_code);
        uint byte_u = (uint)w_packed[(ulong)w_off + o * (ulong)packed_cols + byte_col];
        uint nibble = (is_odd == 0u) ? (byte_u & 0x0Fu) : ((byte_u >> 4u) & 0x0Fu);
        ulong g_idx = o * (ulong)num_groups + g;
        float s = scales[(ulong)s_off + g_idx];
        float zp = (has_zeros != 0u) ? (float)zeros[(ulong)z_off + g_idx] : 8.0f;
        float w_hat = ((float)nibble - zp) * s;
        acc += gv * w_hat;
    }
    store_elem(grad_x, m * (ulong)in_features + k, dtype_code, acc);
}
"#
);

const NF4_DEQUANT_SRC: &str = concat!(
    dtype_conv_header_str!(),
    nf4_helper_str!(),
    r#"
__kernel void nf4_dequant(
    const __global uchar* w_packed,
    const __global uchar* absmax,
    const __global float* dq_scales,
    __global uchar* out,
    const uint w_off,
    const uint abs_off,
    const uint dq_off,
    const uint has_dq,
    const uint total,
    const uint block_size,
    const uint dq_block_size,
    const int out_dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total) return;
    float w_hat = nf4_weight_at(
        w_packed,
        absmax,
        dq_scales,
        (ulong)w_off,
        (ulong)abs_off,
        (ulong)dq_off,
        has_dq,
        (ulong)block_size,
        (ulong)dq_block_size,
        gid
    );
    store_elem(out, gid, out_dtype_code, w_hat);
}
"#
);

const NF4_LINEAR_SRC: &str = concat!(
    dtype_conv_header_str!(),
    nf4_helper_str!(),
    r#"
__kernel void nf4_linear(
    const __global uchar* x,
    const __global uchar* w_packed,
    const __global uchar* absmax,
    const __global float* dq_scales,
    const __global uchar* bias,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint abs_off,
    const uint dq_off,
    const uint b_off,
    const uint has_dq,
    const uint has_bias,
    const uint M,
    const uint out_features,
    const uint in_features,
    const uint block_size,
    const uint dq_block_size,
    const int dtype_code
) {
    ulong o = (ulong)get_global_id(0);
    ulong m = (ulong)get_global_id(1);
    if (m >= (ulong)M || o >= (ulong)out_features) return;

    ulong x_base = (ulong)x_off + m * (ulong)in_features;
    ulong w_row_flat = o * (ulong)in_features;
    float acc = 0.0f;
    for (ulong k = 0UL; k < (ulong)in_features; ++k) {
        float xv = load_elem(x, x_base + k, dtype_code);
        float w_hat = nf4_weight_at(
            w_packed,
            absmax,
            dq_scales,
            (ulong)w_off,
            (ulong)abs_off,
            (ulong)dq_off,
            has_dq,
            (ulong)block_size,
            (ulong)dq_block_size,
            w_row_flat + k
        );
        acc += xv * w_hat;
    }
    if (has_bias != 0u) {
        acc += load_elem(bias, (ulong)b_off + o, dtype_code);
    }
    store_elem(out, m * (ulong)out_features + o, dtype_code, acc);
}
"#
);

const NF4_LINEAR_BWD_X_SRC: &str = concat!(
    dtype_conv_header_str!(),
    nf4_helper_str!(),
    r#"
__kernel void nf4_linear_bwd_x(
    const __global uchar* grad_out,
    const __global uchar* w_packed,
    const __global uchar* absmax,
    const __global float* dq_scales,
    __global uchar* grad_x,
    const uint go_off,
    const uint w_off,
    const uint abs_off,
    const uint dq_off,
    const uint has_dq,
    const uint M,
    const uint out_features,
    const uint in_features,
    const uint block_size,
    const uint dq_block_size,
    const int dtype_code
) {
    ulong k = (ulong)get_global_id(0);
    ulong m = (ulong)get_global_id(1);
    if (m >= (ulong)M || k >= (ulong)in_features) return;

    ulong go_base = (ulong)go_off + m * (ulong)out_features;
    float acc = 0.0f;
    for (ulong o = 0UL; o < (ulong)out_features; ++o) {
        float gv = load_elem(grad_out, go_base + o, dtype_code);
        float w_hat = nf4_weight_at(
            w_packed,
            absmax,
            dq_scales,
            (ulong)w_off,
            (ulong)abs_off,
            (ulong)dq_off,
            has_dq,
            (ulong)block_size,
            (ulong)dq_block_size,
            o * (ulong)in_features + k
        );
        acc += gv * w_hat;
    }
    store_elem(grad_x, m * (ulong)in_features + k, dtype_code, acc);
}
"#
);

const FAKE_QUANT_PER_TENSOR_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void fake_quant_per_tensor_fwd(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const float scale,
    const int zero_point,
    const int quant_min,
    const int quant_max,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float xv = load_elem(x, (ulong)x_off + gid, dtype_code);
    float zp_f = (float)zero_point;
    float q_unclamped = rint(xv / scale) + zp_f;
    float q = isnan(q_unclamped)
        ? NAN
        : fmin(fmax(q_unclamped, (float)quant_min), (float)quant_max);
    float y = (q - zp_f) * scale;
    store_elem(out, gid, dtype_code, y);
}
"#
);

const FAKE_QUANT_PER_TENSOR_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void fake_quant_per_tensor_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* grad_x,
    const uint go_off,
    const uint x_off,
    const uint numel,
    const float scale,
    const int zero_point,
    const int quant_min,
    const int quant_max,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float gv = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    float xv = load_elem(x, (ulong)x_off + gid, dtype_code);
    float q_unclamped = rint(xv / scale) + (float)zero_point;
    float res = (q_unclamped >= (float)quant_min && q_unclamped <= (float)quant_max)
        ? gv
        : 0.0f;
    store_elem(grad_x, gid, dtype_code, res);
}
"#
);

const FAKE_QUANT_PER_CHANNEL_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    zp_loader_str!(),
    r#"
__kernel void fake_quant_per_channel_fwd(
    const __global uchar* x,
    const __global uchar* scale,
    const __global uchar* zero_point,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint x_off,
    const uint s_off,
    const uint z_off,
    const uint numel,
    const uint channels,
    const uint inner,
    const int quant_min,
    const int quant_max,
    const int x_dtype_code,
    const int s_dtype_code,
    const int zp_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (numel == 0u) {
        if (gid < (ulong)channels) {
            float s = load_elem(scale, (ulong)s_off + gid, s_dtype_code);
            if (!(s > 0.0f) || isinf(s)) {
                atomic_or(err_flag, 1u);
            }
            if (zp_code >= 3) {
                long zp_i = load_zp_long(zero_point, (ulong)z_off + gid, zp_code);
                if (zp_i < (long)quant_min || zp_i > (long)quant_max) {
                    atomic_or(err_flag, 2u);
                }
            }
        }
        return;
    }
    if (gid >= (ulong)numel) return;

    ulong ch = (gid / (ulong)inner) % (ulong)channels;
    float s = load_elem(scale, (ulong)s_off + ch, s_dtype_code);
    if (!(s > 0.0f) || isinf(s)) {
        atomic_or(err_flag, 1u);
        store_elem(out, gid, x_dtype_code, NAN);
        return;
    }
    float zp;
    if (zp_code >= 3) {
        long zp_i = load_zp_long(zero_point, (ulong)z_off + ch, zp_code);
        if (zp_i < (long)quant_min || zp_i > (long)quant_max) {
            atomic_or(err_flag, 2u);
            store_elem(out, gid, x_dtype_code, NAN);
            return;
        }
        zp = (float)zp_i;
    } else {
        zp = load_elem(zero_point, (ulong)z_off + ch, zp_code);
    }
    float xv = load_elem(x, (ulong)x_off + gid, x_dtype_code);
    float q_unclamped = (zp_code < 3) ? rint(xv / s + zp) : (rint(xv / s) + zp);
    float q = isnan(q_unclamped)
        ? NAN
        : fmin(fmax(q_unclamped, (float)quant_min), (float)quant_max);
    float y = (q - zp) * s;
    store_elem(out, gid, x_dtype_code, y);
}
"#
);

const FAKE_QUANT_PER_CHANNEL_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    zp_loader_str!(),
    r#"
__kernel void fake_quant_per_channel_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* scale,
    const __global uchar* zero_point,
    __global uchar* grad_x,
    volatile __global uint* err_flag,
    const uint go_off,
    const uint x_off,
    const uint s_off,
    const uint z_off,
    const uint numel,
    const uint channels,
    const uint inner,
    const int quant_min,
    const int quant_max,
    const int x_dtype_code,
    const int s_dtype_code,
    const int zp_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (numel == 0u) {
        if (gid < (ulong)channels) {
            float s = load_elem(scale, (ulong)s_off + gid, s_dtype_code);
            if (!(s > 0.0f) || isinf(s)) {
                atomic_or(err_flag, 1u);
            }
            if (zp_code >= 3) {
                long zp_i = load_zp_long(zero_point, (ulong)z_off + gid, zp_code);
                if (zp_i < (long)quant_min || zp_i > (long)quant_max) {
                    atomic_or(err_flag, 2u);
                }
            }
        }
        return;
    }
    if (gid >= (ulong)numel) return;

    ulong ch = (gid / (ulong)inner) % (ulong)channels;
    float s = load_elem(scale, (ulong)s_off + ch, s_dtype_code);
    if (!(s > 0.0f) || isinf(s)) {
        atomic_or(err_flag, 1u);
        store_elem(grad_x, gid, x_dtype_code, NAN);
        return;
    }
    float zp;
    if (zp_code >= 3) {
        long zp_i = load_zp_long(zero_point, (ulong)z_off + ch, zp_code);
        if (zp_i < (long)quant_min || zp_i > (long)quant_max) {
            atomic_or(err_flag, 2u);
            store_elem(grad_x, gid, x_dtype_code, NAN);
            return;
        }
        zp = (float)zp_i;
    } else {
        zp = load_elem(zero_point, (ulong)z_off + ch, zp_code);
    }
    float gv = load_elem(grad_out, (ulong)go_off + gid, x_dtype_code);
    float xv = load_elem(x, (ulong)x_off + gid, x_dtype_code);
    float q_unclamped = (zp_code < 3) ? rint(xv / s + zp) : (rint(xv / s) + zp);
    float res = (q_unclamped >= (float)quant_min && q_unclamped <= (float)quant_max)
        ? gv
        : 0.0f;
    store_elem(grad_x, gid, x_dtype_code, res);
}
"#
);

// ============================================================================
// Small Safe Helpers
// ============================================================================

#[inline]
fn zp_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::I32 => Ok(3),
        DType::I64 => Ok(4),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU zero_point kernel requires I32, I64, F32, F16, or BF16, got {other}"
        ))),
    }
}

fn read_u32_flag(buf: &IgpuBuffer) -> FireResult<u32> {
    let bytes = buf.read_to_host_bytes()?;
    if bytes.len() < 4 {
        return Err(FireError::InvalidArgument(
            "OpenCL flag buffer shorter than 4 bytes".into(),
        ));
    }
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn check_per_channel_err_flag(
    buf: &IgpuBuffer,
    quant_min: i32,
    quant_max: i32,
    op: &str,
) -> FireResult<()> {
    let flag = read_u32_flag(buf)?;
    if (flag & 1) != 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: all scale elements must be finite and > 0.0"
        )));
    }
    if (flag & 2) != 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: all integer zero_point elements must be within [quant_min={quant_min}, quant_max={quant_max}]"
        )));
    }
    Ok(())
}

impl IgpuContext {
    /// Dequantizes packed INT4 weights natively on OpenCL iGPU (`F32`/`F16`/`BF16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_int4_dequant(
        &self,
        w_packed: TensorView<'_>,
        scales: TensorView<'_>,
        zeros: Option<TensorView<'_>>,
        out_features: usize,
        in_features: usize,
        group_size: usize,
        out_dtype: DType,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let out_dtype_code = float_dtype_code(out_dtype)?;
        let layout = validate_int4_weight(
            &w_packed,
            &scales,
            zeros.as_ref(),
            out_features,
            in_features,
            group_size,
            "int4_dequant",
        )?;

        let (w_mem, w_off, _w_tmp) = self.ensure_contiguous_igpu(w_packed)?;
        let (s_mem, s_off, _s_tmp) = self.ensure_contiguous_igpu(scales)?;
        let (z_mem, z_off, has_zeros, _z_tmp) = match zeros {
            Some(z) => {
                let (zm, zo, zt) = self.ensure_contiguous_igpu(z)?;
                (zm, zo, 1u32, zt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let total = layout.out_features * layout.in_features;
        let out_shape = Shape::new(&[layout.out_features, layout.in_features]);
        let out_bytes = total.checked_mul(out_dtype.byte_size()).ok_or_else(|| {
            FireError::InvalidArgument("int4_dequant: output byte overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let out_f_u32 = to_u32(layout.out_features, "int4_dequant out_features")?;
        let in_f_u32 = to_u32(layout.in_features, "int4_dequant in_features")?;
        let packed_u32 = to_u32(layout.packed_cols, "int4_dequant packed_cols")?;
        let grp_u32 = to_u32(layout.group_size, "int4_dequant group_size")?;
        let ngrp_u32 = to_u32(layout.num_groups, "int4_dequant num_groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "int4_dequant",
            INT4_DEQUANT_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, w_mem)?;
                ctx.set_arg_mem(k, 1, s_mem)?;
                ctx.set_arg_mem(k, 2, z_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, s_off)?;
                ctx.set_arg_u32(k, 6, z_off)?;
                ctx.set_arg_u32(k, 7, has_zeros)?;
                ctx.set_arg_u32(k, 8, out_f_u32)?;
                ctx.set_arg_u32(k, 9, in_f_u32)?;
                ctx.set_arg_u32(k, 10, packed_u32)?;
                ctx.set_arg_u32(k, 11, grp_u32)?;
                ctx.set_arg_u32(k, 12, ngrp_u32)?;
                ctx.set_arg_i32(k, 13, out_dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs fused packed INT4 weight-only linear natively on OpenCL iGPU (`F32`/`F16`/`BF16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_int4_linear(
        &self,
        x: TensorView<'_>,
        w_packed: TensorView<'_>,
        scales: TensorView<'_>,
        zeros: Option<TensorView<'_>>,
        bias: Option<TensorView<'_>>,
        out_features: usize,
        in_features: usize,
        group_size: usize,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let layout = validate_int4_weight(
            &w_packed,
            &scales,
            zeros.as_ref(),
            out_features,
            in_features,
            group_size,
            "int4_linear",
        )?;
        let (m, out_shape) = validate_linear_input(
            &x,
            bias.as_ref(),
            layout.out_features,
            layout.in_features,
            "int4_linear",
        )?;
        if m == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _w_tmp) = self.ensure_contiguous_igpu(w_packed)?;
        let (s_mem, s_off, _s_tmp) = self.ensure_contiguous_igpu(scales)?;
        let (z_mem, z_off, has_zeros, _z_tmp) = match zeros {
            Some(z) => {
                let (zm, zo, zt) = self.ensure_contiguous_igpu(z)?;
                (zm, zo, 1u32, zt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };
        let (b_mem, b_off, has_bias, _b_tmp) = match bias {
            Some(b) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(b)?;
                (bm, bo, 1u32, bt)
            }
            None => (x_mem, 0u32, 0u32, None),
        };

        let out_bytes = out_shape
            .numel()
            .checked_mul(x.dtype.byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument("int4_linear: output byte overflow".into())
            })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let m_u32 = to_u32(m, "int4_linear M")?;
        let out_f_u32 = to_u32(layout.out_features, "int4_linear out_features")?;
        let in_f_u32 = to_u32(layout.in_features, "int4_linear in_features")?;
        let packed_u32 = to_u32(layout.packed_cols, "int4_linear packed_cols")?;
        let grp_u32 = to_u32(layout.group_size, "int4_linear group_size")?;
        let ngrp_u32 = to_u32(layout.num_groups, "int4_linear num_groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "int4_linear",
            INT4_LINEAR_SRC,
            &[layout.out_features, m],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, s_mem)?;
                ctx.set_arg_mem(k, 3, z_mem)?;
                ctx.set_arg_mem(k, 4, b_mem)?;
                ctx.set_arg_mem(k, 5, out_mem)?;
                ctx.set_arg_u32(k, 6, x_off)?;
                ctx.set_arg_u32(k, 7, w_off)?;
                ctx.set_arg_u32(k, 8, s_off)?;
                ctx.set_arg_u32(k, 9, z_off)?;
                ctx.set_arg_u32(k, 10, b_off)?;
                ctx.set_arg_u32(k, 11, has_zeros)?;
                ctx.set_arg_u32(k, 12, has_bias)?;
                ctx.set_arg_u32(k, 13, m_u32)?;
                ctx.set_arg_u32(k, 14, out_f_u32)?;
                ctx.set_arg_u32(k, 15, in_f_u32)?;
                ctx.set_arg_u32(k, 16, packed_u32)?;
                ctx.set_arg_u32(k, 17, grp_u32)?;
                ctx.set_arg_u32(k, 18, ngrp_u32)?;
                ctx.set_arg_i32(k, 19, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs packed INT4 linear backward (`grad_x`) natively on OpenCL iGPU (`F32`/`F16`/`BF16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_int4_linear_backward_x(
        &self,
        grad_out: TensorView<'_>,
        w_packed: TensorView<'_>,
        scales: TensorView<'_>,
        zeros: Option<TensorView<'_>>,
        out_features: usize,
        in_features: usize,
        group_size: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let layout = validate_int4_weight(
            &w_packed,
            &scales,
            zeros.as_ref(),
            out_features,
            in_features,
            group_size,
            "int4_linear_backward_x",
        )?;
        let (m, gx_shape) = validate_linear_backward_x(
            &grad_out,
            layout.out_features,
            layout.in_features,
            "int4_linear_backward_x",
        )?;
        if m == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (go_mem, go_off, _go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (w_mem, w_off, _w_tmp) = self.ensure_contiguous_igpu(w_packed)?;
        let (s_mem, s_off, _s_tmp) = self.ensure_contiguous_igpu(scales)?;
        let (z_mem, z_off, has_zeros, _z_tmp) = match zeros {
            Some(z) => {
                let (zm, zo, zt) = self.ensure_contiguous_igpu(z)?;
                (zm, zo, 1u32, zt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let gx_bytes = gx_shape
            .numel()
            .checked_mul(grad_out.dtype.byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument("int4_linear_backward_x: grad_x byte overflow".into())
            })?;
        let grad_x = self.pool.alloc_uninit(gx_bytes)?;
        let gx_mem = require_raw_mem(&grad_x)?;

        let m_u32 = to_u32(m, "int4_linear_bwd_x M")?;
        let out_f_u32 = to_u32(layout.out_features, "int4_linear_bwd_x out_features")?;
        let in_f_u32 = to_u32(layout.in_features, "int4_linear_bwd_x in_features")?;
        let packed_u32 = to_u32(layout.packed_cols, "int4_linear_bwd_x packed_cols")?;
        let grp_u32 = to_u32(layout.group_size, "int4_linear_bwd_x group_size")?;
        let ngrp_u32 = to_u32(layout.num_groups, "int4_linear_bwd_x num_groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "int4_linear_bwd_x",
            INT4_LINEAR_BWD_X_SRC,
            &[layout.in_features, m],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, s_mem)?;
                ctx.set_arg_mem(k, 3, z_mem)?;
                ctx.set_arg_mem(k, 4, gx_mem)?;
                ctx.set_arg_u32(k, 5, go_off)?;
                ctx.set_arg_u32(k, 6, w_off)?;
                ctx.set_arg_u32(k, 7, s_off)?;
                ctx.set_arg_u32(k, 8, z_off)?;
                ctx.set_arg_u32(k, 9, has_zeros)?;
                ctx.set_arg_u32(k, 10, m_u32)?;
                ctx.set_arg_u32(k, 11, out_f_u32)?;
                ctx.set_arg_u32(k, 12, in_f_u32)?;
                ctx.set_arg_u32(k, 13, packed_u32)?;
                ctx.set_arg_u32(k, 14, grp_u32)?;
                ctx.set_arg_u32(k, 15, ngrp_u32)?;
                ctx.set_arg_i32(k, 16, dtype_code)
            },
        )?;
        Ok((grad_x, cu, hit))
    }

    /// Dequantizes packed QLoRA NF4 weights (single or double quantization) natively on OpenCL iGPU.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_nf4_dequant(
        &self,
        w_packed: TensorView<'_>,
        absmax: TensorView<'_>,
        dq_scales: Option<TensorView<'_>>,
        out_features: usize,
        in_features: usize,
        block_size: usize,
        dq_block_size: usize,
        out_dtype: DType,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let out_dtype_code = float_dtype_code(out_dtype)?;
        let layout = validate_nf4_weight(
            &w_packed,
            &absmax,
            dq_scales.as_ref(),
            out_features,
            in_features,
            block_size,
            dq_block_size,
            "nf4_dequant",
        )?;

        let (w_mem, w_off, _w_tmp) = self.ensure_contiguous_igpu(w_packed)?;
        let (abs_mem, abs_off, _abs_tmp) = self.ensure_contiguous_igpu(absmax)?;
        let (dq_mem, dq_off, has_dq, dq_blk_safe, _dq_tmp) = match dq_scales {
            Some(s2) => {
                let (dm, doff, dt) = self.ensure_contiguous_igpu(s2)?;
                (dm, doff, 1u32, layout.dq_block_size, dt)
            }
            None => (abs_mem, 0u32, 0u32, 1usize, None),
        };

        let out_shape = Shape::new(&[layout.out_features, layout.in_features]);
        let out_bytes = layout
            .total
            .checked_mul(out_dtype.byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument("nf4_dequant: output byte overflow".into())
            })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let total_u32 = to_u32(layout.total, "nf4_dequant total")?;
        let blk_u32 = to_u32(layout.block_size, "nf4_dequant block_size")?;
        let dq_blk_u32 = to_u32(dq_blk_safe, "nf4_dequant dq_block_size")?;

        let (cu, hit) = self.launch_cached_kernel(
            "nf4_dequant",
            NF4_DEQUANT_SRC,
            &[layout.total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, w_mem)?;
                ctx.set_arg_mem(k, 1, abs_mem)?;
                ctx.set_arg_mem(k, 2, dq_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, abs_off)?;
                ctx.set_arg_u32(k, 6, dq_off)?;
                ctx.set_arg_u32(k, 7, has_dq)?;
                ctx.set_arg_u32(k, 8, total_u32)?;
                ctx.set_arg_u32(k, 9, blk_u32)?;
                ctx.set_arg_u32(k, 10, dq_blk_u32)?;
                ctx.set_arg_i32(k, 11, out_dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs fused packed QLoRA NF4 linear natively on OpenCL iGPU (`F32`/`F16`/`BF16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_nf4_linear(
        &self,
        x: TensorView<'_>,
        w_packed: TensorView<'_>,
        absmax: TensorView<'_>,
        dq_scales: Option<TensorView<'_>>,
        bias: Option<TensorView<'_>>,
        out_features: usize,
        in_features: usize,
        block_size: usize,
        dq_block_size: usize,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let layout = validate_nf4_weight(
            &w_packed,
            &absmax,
            dq_scales.as_ref(),
            out_features,
            in_features,
            block_size,
            dq_block_size,
            "nf4_linear",
        )?;
        let (m, out_shape) = validate_linear_input(
            &x,
            bias.as_ref(),
            layout.out_features,
            layout.in_features,
            "nf4_linear",
        )?;
        if m == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _w_tmp) = self.ensure_contiguous_igpu(w_packed)?;
        let (abs_mem, abs_off, _abs_tmp) = self.ensure_contiguous_igpu(absmax)?;
        let (dq_mem, dq_off, has_dq, dq_blk_safe, _dq_tmp) = match dq_scales {
            Some(s2) => {
                let (dm, doff, dt) = self.ensure_contiguous_igpu(s2)?;
                (dm, doff, 1u32, layout.dq_block_size, dt)
            }
            None => (abs_mem, 0u32, 0u32, 1usize, None),
        };
        let (b_mem, b_off, has_bias, _b_tmp) = match bias {
            Some(b) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(b)?;
                (bm, bo, 1u32, bt)
            }
            None => (x_mem, 0u32, 0u32, None),
        };

        let out_bytes = out_shape
            .numel()
            .checked_mul(x.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("nf4_linear: output byte overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let m_u32 = to_u32(m, "nf4_linear M")?;
        let out_f_u32 = to_u32(layout.out_features, "nf4_linear out_features")?;
        let in_f_u32 = to_u32(layout.in_features, "nf4_linear in_features")?;
        let blk_u32 = to_u32(layout.block_size, "nf4_linear block_size")?;
        let dq_blk_u32 = to_u32(dq_blk_safe, "nf4_linear dq_block_size")?;

        let (cu, hit) = self.launch_cached_kernel(
            "nf4_linear",
            NF4_LINEAR_SRC,
            &[layout.out_features, m],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, abs_mem)?;
                ctx.set_arg_mem(k, 3, dq_mem)?;
                ctx.set_arg_mem(k, 4, b_mem)?;
                ctx.set_arg_mem(k, 5, out_mem)?;
                ctx.set_arg_u32(k, 6, x_off)?;
                ctx.set_arg_u32(k, 7, w_off)?;
                ctx.set_arg_u32(k, 8, abs_off)?;
                ctx.set_arg_u32(k, 9, dq_off)?;
                ctx.set_arg_u32(k, 10, b_off)?;
                ctx.set_arg_u32(k, 11, has_dq)?;
                ctx.set_arg_u32(k, 12, has_bias)?;
                ctx.set_arg_u32(k, 13, m_u32)?;
                ctx.set_arg_u32(k, 14, out_f_u32)?;
                ctx.set_arg_u32(k, 15, in_f_u32)?;
                ctx.set_arg_u32(k, 16, blk_u32)?;
                ctx.set_arg_u32(k, 17, dq_blk_u32)?;
                ctx.set_arg_i32(k, 18, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs packed QLoRA NF4 linear backward (`grad_x`) natively on OpenCL iGPU (`F32`/`F16`/`BF16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_nf4_linear_backward_x(
        &self,
        grad_out: TensorView<'_>,
        w_packed: TensorView<'_>,
        absmax: TensorView<'_>,
        dq_scales: Option<TensorView<'_>>,
        out_features: usize,
        in_features: usize,
        block_size: usize,
        dq_block_size: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let layout = validate_nf4_weight(
            &w_packed,
            &absmax,
            dq_scales.as_ref(),
            out_features,
            in_features,
            block_size,
            dq_block_size,
            "nf4_linear_backward_x",
        )?;
        let (m, gx_shape) = validate_linear_backward_x(
            &grad_out,
            layout.out_features,
            layout.in_features,
            "nf4_linear_backward_x",
        )?;
        if m == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (go_mem, go_off, _go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (w_mem, w_off, _w_tmp) = self.ensure_contiguous_igpu(w_packed)?;
        let (abs_mem, abs_off, _abs_tmp) = self.ensure_contiguous_igpu(absmax)?;
        let (dq_mem, dq_off, has_dq, dq_blk_safe, _dq_tmp) = match dq_scales {
            Some(s2) => {
                let (dm, doff, dt) = self.ensure_contiguous_igpu(s2)?;
                (dm, doff, 1u32, layout.dq_block_size, dt)
            }
            None => (abs_mem, 0u32, 0u32, 1usize, None),
        };

        let gx_bytes = gx_shape
            .numel()
            .checked_mul(grad_out.dtype.byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument("nf4_linear_backward_x: grad_x byte overflow".into())
            })?;
        let grad_x = self.pool.alloc_uninit(gx_bytes)?;
        let gx_mem = require_raw_mem(&grad_x)?;

        let m_u32 = to_u32(m, "nf4_linear_bwd_x M")?;
        let out_f_u32 = to_u32(layout.out_features, "nf4_linear_bwd_x out_features")?;
        let in_f_u32 = to_u32(layout.in_features, "nf4_linear_bwd_x in_features")?;
        let blk_u32 = to_u32(layout.block_size, "nf4_linear_bwd_x block_size")?;
        let dq_blk_u32 = to_u32(dq_blk_safe, "nf4_linear_bwd_x dq_block_size")?;

        let (cu, hit) = self.launch_cached_kernel(
            "nf4_linear_bwd_x",
            NF4_LINEAR_BWD_X_SRC,
            &[layout.in_features, m],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, abs_mem)?;
                ctx.set_arg_mem(k, 3, dq_mem)?;
                ctx.set_arg_mem(k, 4, gx_mem)?;
                ctx.set_arg_u32(k, 5, go_off)?;
                ctx.set_arg_u32(k, 6, w_off)?;
                ctx.set_arg_u32(k, 7, abs_off)?;
                ctx.set_arg_u32(k, 8, dq_off)?;
                ctx.set_arg_u32(k, 9, has_dq)?;
                ctx.set_arg_u32(k, 10, m_u32)?;
                ctx.set_arg_u32(k, 11, out_f_u32)?;
                ctx.set_arg_u32(k, 12, in_f_u32)?;
                ctx.set_arg_u32(k, 13, blk_u32)?;
                ctx.set_arg_u32(k, 14, dq_blk_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;
        Ok((grad_x, cu, hit))
    }

    /// Runs per-tensor fake quantization forward natively on OpenCL iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_fake_quantize_per_tensor(
        &self,
        x: TensorView<'_>,
        scale: f64,
        zero_point: i32,
        quant_min: i32,
        quant_max: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        validate_fake_quantize_per_tensor(
            &x,
            scale,
            quant_min,
            quant_max,
            "fake_quantize_per_tensor",
        )?;
        validate_fake_quantize_per_tensor_zp(
            zero_point,
            quant_min,
            quant_max,
            "fake_quantize_per_tensor",
        )?;
        let numel = x.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
            FireError::InvalidArgument("fake_quantize_per_tensor: output byte overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "fake_quant_per_tensor numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "fake_quant_per_tensor_fwd",
            FAKE_QUANT_PER_TENSOR_FWD_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_f32(k, 4, scale as f32)?;
                ctx.set_arg_i32(k, 5, zero_point)?;
                ctx.set_arg_i32(k, 6, quant_min)?;
                ctx.set_arg_i32(k, 7, quant_max)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs per-tensor fake quantization STE backward natively on OpenCL iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_fake_quantize_per_tensor_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        scale: f64,
        zero_point: i32,
        quant_min: i32,
        quant_max: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        validate_fake_quantize_per_tensor(
            &x,
            scale,
            quant_min,
            quant_max,
            "fake_quantize_per_tensor_backward",
        )?;
        validate_fake_quantize_per_tensor_zp(
            zero_point,
            quant_min,
            quant_max,
            "fake_quantize_per_tensor_backward",
        )?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "fake_quantize_per_tensor_backward: grad_out dtype {} != x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "fake_quantize_per_tensor_backward: grad_out shape {} != x shape {}",
                grad_out.shape, x.shape
            )));
        }
        let numel = x.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (go_mem, go_off, _go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
            FireError::InvalidArgument(
                "fake_quantize_per_tensor_backward: output byte overflow".into(),
            )
        })?;
        let grad_x = self.pool.alloc_uninit(out_bytes)?;
        let gx_mem = require_raw_mem(&grad_x)?;
        let n_u32 = to_u32(numel, "fake_quant_per_tensor_bwd numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "fake_quant_per_tensor_bwd",
            FAKE_QUANT_PER_TENSOR_BWD_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_f32(k, 6, scale as f32)?;
                ctx.set_arg_i32(k, 7, zero_point)?;
                ctx.set_arg_i32(k, 8, quant_min)?;
                ctx.set_arg_i32(k, 9, quant_max)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((grad_x, cu, hit))
    }

    /// Runs per-channel fake quantization forward natively on OpenCL iGPU (`F32`/`F16`/`BF16`),
    /// validating all channel scales and integer zero points on device via a 4-byte atomic error
    /// flag (`cpu_fallback_ops == 0`).
    pub(crate) fn run_fake_quantize_per_channel(
        &self,
        x: TensorView<'_>,
        scale: TensorView<'_>,
        zero_point: TensorView<'_>,
        axis: usize,
        quant_min: i32,
        quant_max: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let x_dtype_code = float_dtype_code(x.dtype)?;
        let s_dtype_code = float_dtype_code(scale.dtype)?;
        let zp_code = zp_dtype_code(zero_point.dtype)?;
        let layout = validate_fake_quantize_per_channel(
            &x,
            &scale,
            &zero_point,
            axis,
            quant_min,
            quant_max,
            "fake_quantize_per_channel",
        )?;

        if layout.numel == 0 && layout.channels == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (s_mem, s_off, _s_tmp) = self.ensure_contiguous_igpu(scale)?;
        let (z_mem, z_off, _z_tmp) = self.ensure_contiguous_igpu(zero_point)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let c_u32 = to_u32(layout.channels, "fake_quant_per_channel channels")?;
        let inner_u32 = to_u32(layout.inner, "fake_quant_per_channel inner")?;

        if layout.numel == 0 {
            let (cu, hit) = self.launch_cached_kernel(
                "fake_quant_per_channel_fwd",
                FAKE_QUANT_PER_CHANNEL_FWD_SRC,
                &[layout.channels],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, s_mem)?;
                    ctx.set_arg_mem(k, 1, s_mem)?;
                    ctx.set_arg_mem(k, 2, z_mem)?;
                    ctx.set_arg_mem(k, 3, err_mem)?;
                    ctx.set_arg_mem(k, 4, err_mem)?;
                    ctx.set_arg_u32(k, 5, 0)?;
                    ctx.set_arg_u32(k, 6, s_off)?;
                    ctx.set_arg_u32(k, 7, z_off)?;
                    ctx.set_arg_u32(k, 8, 0)?;
                    ctx.set_arg_u32(k, 9, c_u32)?;
                    ctx.set_arg_u32(k, 10, inner_u32)?;
                    ctx.set_arg_i32(k, 11, quant_min)?;
                    ctx.set_arg_i32(k, 12, quant_max)?;
                    ctx.set_arg_i32(k, 13, x_dtype_code)?;
                    ctx.set_arg_i32(k, 14, s_dtype_code)?;
                    ctx.set_arg_i32(k, 15, zp_code)
                },
            )?;
            check_per_channel_err_flag(
                &err_buf,
                quant_min,
                quant_max,
                "fake_quantize_per_channel",
            )?;
            return Ok((self.pool.alloc_zeroed(0)?, cu, hit));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = layout
            .numel
            .checked_mul(x.dtype.byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument("fake_quantize_per_channel: output byte overflow".into())
            })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(layout.numel, "fake_quant_per_channel numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "fake_quant_per_channel_fwd",
            FAKE_QUANT_PER_CHANNEL_FWD_SRC,
            &[layout.numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, s_mem)?;
                ctx.set_arg_mem(k, 2, z_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_mem(k, 4, err_mem)?;
                ctx.set_arg_u32(k, 5, x_off)?;
                ctx.set_arg_u32(k, 6, s_off)?;
                ctx.set_arg_u32(k, 7, z_off)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, c_u32)?;
                ctx.set_arg_u32(k, 10, inner_u32)?;
                ctx.set_arg_i32(k, 11, quant_min)?;
                ctx.set_arg_i32(k, 12, quant_max)?;
                ctx.set_arg_i32(k, 13, x_dtype_code)?;
                ctx.set_arg_i32(k, 14, s_dtype_code)?;
                ctx.set_arg_i32(k, 15, zp_code)
            },
        )?;
        check_per_channel_err_flag(&err_buf, quant_min, quant_max, "fake_quantize_per_channel")?;
        Ok((out, cu, hit))
    }

    /// Runs per-channel fake quantization STE backward natively on OpenCL iGPU (`F32`/`F16`/`BF16`),
    /// validating all channel scales and integer zero points on device via a 4-byte atomic error
    /// flag (`cpu_fallback_ops == 0`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_fake_quantize_per_channel_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        scale: TensorView<'_>,
        zero_point: TensorView<'_>,
        axis: usize,
        quant_min: i32,
        quant_max: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let x_dtype_code = float_dtype_code(x.dtype)?;
        let s_dtype_code = float_dtype_code(scale.dtype)?;
        let zp_code = zp_dtype_code(zero_point.dtype)?;
        let layout = validate_fake_quantize_per_channel(
            &x,
            &scale,
            &zero_point,
            axis,
            quant_min,
            quant_max,
            "fake_quantize_per_channel_backward",
        )?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "fake_quantize_per_channel_backward: grad_out dtype {} != x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "fake_quantize_per_channel_backward: grad_out shape {} != x shape {}",
                grad_out.shape, x.shape
            )));
        }

        if layout.numel == 0 && layout.channels == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (s_mem, s_off, _s_tmp) = self.ensure_contiguous_igpu(scale)?;
        let (z_mem, z_off, _z_tmp) = self.ensure_contiguous_igpu(zero_point)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let c_u32 = to_u32(layout.channels, "fake_quant_per_channel_bwd channels")?;
        let inner_u32 = to_u32(layout.inner, "fake_quant_per_channel_bwd inner")?;

        if layout.numel == 0 {
            let (cu, hit) = self.launch_cached_kernel(
                "fake_quant_per_channel_bwd",
                FAKE_QUANT_PER_CHANNEL_BWD_SRC,
                &[layout.channels],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, s_mem)?;
                    ctx.set_arg_mem(k, 1, s_mem)?;
                    ctx.set_arg_mem(k, 2, s_mem)?;
                    ctx.set_arg_mem(k, 3, z_mem)?;
                    ctx.set_arg_mem(k, 4, err_mem)?;
                    ctx.set_arg_mem(k, 5, err_mem)?;
                    ctx.set_arg_u32(k, 6, 0)?;
                    ctx.set_arg_u32(k, 7, 0)?;
                    ctx.set_arg_u32(k, 8, s_off)?;
                    ctx.set_arg_u32(k, 9, z_off)?;
                    ctx.set_arg_u32(k, 10, 0)?;
                    ctx.set_arg_u32(k, 11, c_u32)?;
                    ctx.set_arg_u32(k, 12, inner_u32)?;
                    ctx.set_arg_i32(k, 13, quant_min)?;
                    ctx.set_arg_i32(k, 14, quant_max)?;
                    ctx.set_arg_i32(k, 15, x_dtype_code)?;
                    ctx.set_arg_i32(k, 16, s_dtype_code)?;
                    ctx.set_arg_i32(k, 17, zp_code)
                },
            )?;
            check_per_channel_err_flag(
                &err_buf,
                quant_min,
                quant_max,
                "fake_quantize_per_channel_backward",
            )?;
            return Ok((self.pool.alloc_zeroed(0)?, cu, hit));
        }

        let (go_mem, go_off, _go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = layout
            .numel
            .checked_mul(x.dtype.byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument(
                    "fake_quantize_per_channel_backward: output byte overflow".into(),
                )
            })?;
        let grad_x = self.pool.alloc_uninit(out_bytes)?;
        let gx_mem = require_raw_mem(&grad_x)?;
        let n_u32 = to_u32(layout.numel, "fake_quant_per_channel_bwd numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "fake_quant_per_channel_bwd",
            FAKE_QUANT_PER_CHANNEL_BWD_SRC,
            &[layout.numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, s_mem)?;
                ctx.set_arg_mem(k, 3, z_mem)?;
                ctx.set_arg_mem(k, 4, gx_mem)?;
                ctx.set_arg_mem(k, 5, err_mem)?;
                ctx.set_arg_u32(k, 6, go_off)?;
                ctx.set_arg_u32(k, 7, x_off)?;
                ctx.set_arg_u32(k, 8, s_off)?;
                ctx.set_arg_u32(k, 9, z_off)?;
                ctx.set_arg_u32(k, 10, n_u32)?;
                ctx.set_arg_u32(k, 11, c_u32)?;
                ctx.set_arg_u32(k, 12, inner_u32)?;
                ctx.set_arg_i32(k, 13, quant_min)?;
                ctx.set_arg_i32(k, 14, quant_max)?;
                ctx.set_arg_i32(k, 15, x_dtype_code)?;
                ctx.set_arg_i32(k, 16, s_dtype_code)?;
                ctx.set_arg_i32(k, 17, zp_code)
            },
        )?;
        check_per_channel_err_flag(
            &err_buf,
            quant_min,
            quant_max,
            "fake_quantize_per_channel_backward",
        )?;
        Ok((grad_x, cu, hit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{require_igpu, StorageBuffer};
    use fire_types::Strides;

    #[test]
    fn test_minor4_igpu_fake_quant_backward_defensive_grad_out_checks() {
        if !crate::igpu_is_available() {
            return;
        }
        let ctx = require_igpu().expect("igpu ctx");
        let s_x = Shape::new(&[2, 2]);
        let st_x = Strides::contiguous(&s_x);
        let s_bad = Shape::new(&[2, 3]);
        let st_bad = Strides::contiguous(&s_bad);
        let s_c = Shape::new(&[2]);
        let st_c = Strides::contiguous(&s_c);

        let x_buf = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(16).unwrap());
        let go_bad_shape = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(24).unwrap());
        let go_bad_dtype = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(8).unwrap());
        let sc_buf = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(8).unwrap());
        let zp_buf = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(8).unwrap());

        let vx = TensorView {
            buf: &x_buf,
            shape: &s_x,
            strides: &st_x,
            offset: 0,
            dtype: DType::F32,
        };
        let vgo_shape = TensorView {
            buf: &go_bad_shape,
            shape: &s_bad,
            strides: &st_bad,
            offset: 0,
            dtype: DType::F32,
        };
        let vgo_dtype = TensorView {
            buf: &go_bad_dtype,
            shape: &s_x,
            strides: &st_x,
            offset: 0,
            dtype: DType::F16,
        };
        let vsc = TensorView {
            buf: &sc_buf,
            shape: &s_c,
            strides: &st_c,
            offset: 0,
            dtype: DType::F32,
        };
        let vzp = TensorView {
            buf: &zp_buf,
            shape: &s_c,
            strides: &st_c,
            offset: 0,
            dtype: DType::I32,
        };

        assert!(matches!(
            ctx.run_fake_quantize_per_tensor_backward(vgo_shape, vx, 0.5, 0, -8, 7),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_fake_quantize_per_tensor_backward(vgo_dtype, vx, 0.5, 0, -8, 7),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_fake_quantize_per_channel_backward(vgo_shape, vx, vsc, vzp, 1, -8, 7),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_fake_quantize_per_channel_backward(vgo_dtype, vx, vsc, vzp, 1, -8, 7),
            Err(FireError::DTypeMismatch(_))
        ));
    }
}
