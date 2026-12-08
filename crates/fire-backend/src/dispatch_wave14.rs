#![forbid(unsafe_code)]
//! Wave 14 Group 35B unified backend dispatchers across `Device::Cpu`, native OpenCL 3.0
//! `Device::Igpu`, `Device::Cuda`, `Device::Rocm`, and zero-byte `Device::Meta`:
//! - `FlexAttention` forward & backward (`FlexScoreModKind`, GQA, block/dense masks, bias grad)
//! - `channels_last_permute` & `as_strided_scatter`
//! - `conv_tbc` forward & backward
//! - `fractional_max_pool2d` & `fractional_max_pool3d` forward & backward
//! - `threshold` & `rrelu` forward & backward
//! - `bsr_spmm`, `sampled_addmm_csr`, & `semi_structured_2_4_mm`
//!
//! Zero `unsafe` code and zero panics in production paths.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::cpu::wave14_ops as cpu_ops;
use crate::dispatch_cuda_rocm::run_discrete_gpu_host_fallback;
use crate::dispatch_cuda_rocm_wave14;
use crate::dispatch_surface::checked_out_bytes;
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

/// Built-in score modification modes supported natively by Wave 14 `FlexAttention` kernels
/// across CPU, OpenCL iGPU, CUDA, ROCm, and Meta backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlexScoreModKind {
    Noop = 0,
    Causal = 1,
    SlidingWindow = 2,
    Alibi = 3,
    Softcap = 4,
    SoftcapCausal = 5,
    DocumentMask = 6,
    BiasTensor = 7,
}

impl FlexScoreModKind {
    /// Returns the compact ABI discriminant (`0..=7`) shared across CPU, OpenCL, CUDA, and ROCm kernels.
    #[inline]
    pub const fn as_code(self) -> u8 {
        self as u8
    }

    /// Decodes a numeric ABI code (`0..=7`) into a [`FlexScoreModKind`].
    pub fn from_code(code: u8) -> FireResult<Self> {
        match code {
            0 => Ok(Self::Noop),
            1 => Ok(Self::Causal),
            2 => Ok(Self::SlidingWindow),
            3 => Ok(Self::Alibi),
            4 => Ok(Self::Softcap),
            5 => Ok(Self::SoftcapCausal),
            6 => Ok(Self::DocumentMask),
            7 => Ok(Self::BiasTensor),
            _ => Err(FireError::InvalidArgument(format!(
                "FlexScoreModKind: unknown score_mod code {code} (expected 0..=7)"
            ))),
        }
    }
}

/// Computes the validated `conv_tbc` output shape `[T_out, B, C_out]` from `[T, B, C_in]` and `[K, C_in, C_out]`.
pub fn conv_tbc_output_shape(
    input_shape: &Shape,
    weight_shape: &Shape,
    pad: usize,
) -> FireResult<Shape> {
    if input_shape.rank() != 3 || weight_shape.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc expects 3D input [T, B, Cin] and 3D weight [K, Cin, Cout], got {input_shape} and {weight_shape}"
        )));
    }
    let (ilen, batch, c_in) = (
        input_shape.dims()[0],
        input_shape.dims()[1],
        input_shape.dims()[2],
    );
    let (kw, w_cin, c_out) = (
        weight_shape.dims()[0],
        weight_shape.dims()[1],
        weight_shape.dims()[2],
    );
    if kw == 0 {
        return Err(FireError::InvalidArgument(
            "conv_tbc: kernel width K must be > 0".into(),
        ));
    }
    if c_in != w_cin {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc: input channels ({c_in}) != weight dim 1 ({w_cin})"
        )));
    }
    let padded_plus_one = pad
        .checked_mul(2)
        .and_then(|p2| ilen.checked_add(p2))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::OutOfBounds("conv_tbc: output length overflow".into()))?;
    if padded_plus_one < kw {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc: padded length {} < kernel width {kw}",
            padded_plus_one - 1
        )));
    }
    Shape::try_new(&[padded_plus_one - kw, batch, c_out])
}

#[inline]
fn prepend_unit_dim_shape(shape: &Shape) -> Shape {
    let mut dims = Vec::with_capacity(shape.rank() + 1);
    dims.push(1);
    dims.extend_from_slice(shape.dims());
    Shape::from(dims)
}

#[inline]
fn prepend_unit_dim_strides(strides: &Strides) -> Strides {
    let mut st = Vec::with_capacity(strides.as_slice().len() + 1);
    st.push(0);
    st.extend_from_slice(strides.as_slice());
    Strides::new(&st)
}

// ============================================================================
// 1. FlexAttention Forward & Backward
// ============================================================================

/// Dispatches `FlexAttention` forward pass returning `(out [B, Hq, Tq, Dv], lse [B, Hq, Tq])`.
#[allow(clippy::too_many_arguments)]
pub fn run_flex_attention_fwd(
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    block_mask: Option<TensorView<'_>>,
    doc_ids: Option<TensorView<'_>>,
    slopes: Option<TensorView<'_>>,
    score_mod: FlexScoreModKind,
    scale: f32,
    softcap: f32,
    window: i32,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let op = "flex_attention_fwd";
    let dev = q.device();
    ensure_same_device(dev, k.device(), op)?;
    ensure_same_device(dev, v.device(), op)?;
    if let Some(bv) = bias {
        ensure_same_device(dev, bv.device(), op)?;
    }
    if let Some(mv) = block_mask {
        ensure_same_device(dev, mv.device(), op)?;
    }
    if let Some(dv) = doc_ids {
        ensure_same_device(dev, dv.device(), op)?;
    }
    if let Some(sv) = slopes {
        ensure_same_device(dev, sv.device(), op)?;
    }
    let code = score_mod.as_code();
    let layout = cpu_ops::validate_flex_attention_fwd(
        &q,
        &k,
        &v,
        bias.as_ref(),
        block_mask.as_ref(),
        doc_ids.as_ref(),
        slopes.as_ref(),
        code,
        scale,
        softcap,
        window,
    )?;

    match dev {
        Device::Cpu => {
            let (out, lse) = cpu_ops::run_flex_attention_fwd(
                cpu_pool(),
                q,
                k,
                v,
                bias,
                block_mask,
                doc_ids,
                slopes,
                code,
                scale,
                softcap,
                window,
            )?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(out), StorageBuffer::Cpu(lse)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, lse, cu, hit) = ctx.run_flex_attention_fwd(
                q, k, v, bias, block_mask, doc_ids, slopes, code, scale, softcap, window,
            )?;
            record_igpu_op(cu, hit);
            Ok((StorageBuffer::Igpu(out), StorageBuffer::Igpu(lse)))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_flex_attention_fwd(
                q, k, v, bias, block_mask, doc_ids, slopes, code, scale, softcap, window,
            )
        }
        Device::Meta => {
            let out_numel = Shape::try_new(&[layout.batch, layout.hq, layout.tq, layout.dv])?
                .checked_numel()?;
            let lse_numel =
                Shape::try_new(&[layout.batch, layout.hq, layout.tq])?.checked_numel()?;
            let out_bytes = checked_out_bytes(out_numel, q.dtype, op)?;
            let lse_bytes = checked_out_bytes(lse_numel, layout.lse_dtype, op)?;
            record_meta_op();
            Ok((meta::alloc_zeroed(out_bytes), meta::alloc_zeroed(lse_bytes)))
        }
    }
}

/// Dispatches `FlexAttention` backward pass returning `(dq, dk, dv, dbias)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_flex_attention_bwd(
    grad_out: TensorView<'_>,
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    out: TensorView<'_>,
    lse: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    block_mask: Option<TensorView<'_>>,
    doc_ids: Option<TensorView<'_>>,
    slopes: Option<TensorView<'_>>,
    score_mod: FlexScoreModKind,
    scale: f32,
    softcap: f32,
    window: i32,
) -> FireResult<(
    StorageBuffer,
    StorageBuffer,
    StorageBuffer,
    Option<StorageBuffer>,
)> {
    run_flex_attention_bwd_with_options(
        grad_out,
        q,
        k,
        v,
        out,
        lse,
        bias,
        block_mask,
        doc_ids,
        slopes,
        score_mod,
        scale,
        softcap,
        window,
        bias.is_some(),
    )
}

/// Dispatches `FlexAttention` backward pass with explicit `need_dbias` control, enabling
/// atomic-free FlashAttention-2 backward fast paths when `bias` does not require gradients.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_flex_attention_bwd_with_options(
    grad_out: TensorView<'_>,
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    out: TensorView<'_>,
    lse: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    block_mask: Option<TensorView<'_>>,
    doc_ids: Option<TensorView<'_>>,
    slopes: Option<TensorView<'_>>,
    score_mod: FlexScoreModKind,
    scale: f32,
    softcap: f32,
    window: i32,
    need_dbias: bool,
) -> FireResult<(
    StorageBuffer,
    StorageBuffer,
    StorageBuffer,
    Option<StorageBuffer>,
)> {
    let op = "flex_attention_bwd";
    let dev = q.device();
    ensure_same_device(dev, grad_out.device(), op)?;
    ensure_same_device(dev, k.device(), op)?;
    ensure_same_device(dev, v.device(), op)?;
    ensure_same_device(dev, out.device(), op)?;
    ensure_same_device(dev, lse.device(), op)?;
    if let Some(bv) = bias {
        ensure_same_device(dev, bv.device(), op)?;
    }
    if let Some(mv) = block_mask {
        ensure_same_device(dev, mv.device(), op)?;
    }
    if let Some(dv) = doc_ids {
        ensure_same_device(dev, dv.device(), op)?;
    }
    if let Some(sv) = slopes {
        ensure_same_device(dev, sv.device(), op)?;
    }
    let code = score_mod.as_code();
    let _ = cpu_ops::validate_flex_attention_bwd(
        &grad_out,
        &q,
        &k,
        &v,
        &out,
        &lse,
        bias.as_ref(),
        block_mask.as_ref(),
        doc_ids.as_ref(),
        slopes.as_ref(),
        code,
        scale,
        softcap,
        window,
    )?;

    match dev {
        Device::Cpu => {
            let (dq, dk, dv, db) = cpu_ops::run_flex_attention_bwd(
                cpu_pool(),
                grad_out,
                q,
                k,
                v,
                out,
                lse,
                bias,
                block_mask,
                doc_ids,
                slopes,
                code,
                scale,
                softcap,
                window,
            )?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(dq),
                StorageBuffer::Cpu(dk),
                StorageBuffer::Cpu(dv),
                db.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (dq, dk, dv, db, cu, hit) = ctx.run_flex_attention_bwd(
                grad_out, q, k, v, out, lse, bias, block_mask, doc_ids, slopes, code, scale,
                softcap, window,
            )?;
            record_igpu_op(cu, hit);
            Ok((
                StorageBuffer::Igpu(dq),
                StorageBuffer::Igpu(dk),
                StorageBuffer::Igpu(dv),
                db.map(StorageBuffer::Igpu),
            ))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_flex_attention_bwd(
                grad_out, q, k, v, out, lse, bias, block_mask, doc_ids, slopes, code, scale,
                softcap, window, need_dbias,
            )
        }
        Device::Meta => {
            let dq_b = checked_out_bytes(q.shape.checked_numel()?, q.dtype, op)?;
            let dk_b = checked_out_bytes(k.shape.checked_numel()?, k.dtype, op)?;
            let dv_b = checked_out_bytes(v.shape.checked_numel()?, v.dtype, op)?;
            let db = match bias {
                Some(bv) => Some(meta::alloc_zeroed(checked_out_bytes(
                    bv.shape.checked_numel()?,
                    bv.dtype,
                    op,
                )?)),
                None => None,
            };
            record_meta_op();
            Ok((
                meta::alloc_zeroed(dq_b),
                meta::alloc_zeroed(dk_b),
                meta::alloc_zeroed(dv_b),
                db,
            ))
        }
    }
}

// ============================================================================
// 2. Channels-Last Permute & As-Strided Scatter
// ============================================================================

/// Dispatches `channels_last_permute` copying `x` into a buffer with target `dst_strides`.
pub fn run_channels_last_permute(
    x: TensorView<'_>,
    dst_strides: &[usize],
    out_numel: usize,
) -> FireResult<StorageBuffer> {
    let op = "channels_last_permute";
    cpu_ops::validate_channels_last_permute(&x, dst_strides, out_numel)?;

    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_channels_last_permute(cpu_pool(), x, dst_strides, out_numel)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_channels_last_permute(x, dst_strides, out_numel)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_channels_last_permute(x, dst_strides, out_numel)
        }
        Device::Meta => {
            let bytes = checked_out_bytes(out_numel, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

/// Dispatches out-of-place `as_strided_scatter(base, src, view_shape, view_strides, view_offset)`.
pub fn run_as_strided_scatter(
    base: TensorView<'_>,
    src: TensorView<'_>,
    view_shape: &[usize],
    view_strides: &[usize],
    view_offset: usize,
) -> FireResult<StorageBuffer> {
    let op = "as_strided_scatter";
    let dev = base.device();
    ensure_same_device(dev, src.device(), op)?;
    cpu_ops::validate_as_strided_scatter(&base, &src, view_shape, view_strides, view_offset)?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_as_strided_scatter(
                cpu_pool(),
                base,
                src,
                view_shape,
                view_strides,
                view_offset,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) =
                ctx.run_as_strided_scatter(base, src, view_shape, view_strides, view_offset)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_as_strided_scatter(
                base,
                src,
                view_shape,
                view_strides,
                view_offset,
            )
        }
        Device::Meta => {
            let bytes = checked_out_bytes(base.shape.checked_numel()?, base.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

// ============================================================================
// 3. Conv TBC Forward & Backward
// ============================================================================

/// Dispatches `conv_tbc` forward (`[T, B, C_in]`, `[K, C_in, C_out]`, `[C_out]`, `pad`).
pub fn run_conv_tbc_fwd(
    input: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    pad: usize,
) -> FireResult<StorageBuffer> {
    let op = "conv_tbc_fwd";
    let dev = input.device();
    ensure_same_device(dev, weight.device(), op)?;
    ensure_same_device(dev, bias.device(), op)?;
    let out_shape = cpu_ops::validate_conv_tbc_fwd(&input, &weight, &bias, pad)?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_conv_tbc_fwd(cpu_pool(), input, weight, bias, pad)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_conv_tbc_fwd(input, weight, bias, pad)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_conv_tbc_fwd(input, weight, bias, pad)
        }
        Device::Meta => {
            let bytes = checked_out_bytes(out_shape.checked_numel()?, input.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

/// Dispatches `conv_tbc` backward returning `(d_input, d_weight, d_bias)`.
pub fn run_conv_tbc_bwd(
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    weight: TensorView<'_>,
    pad: usize,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    let op = "conv_tbc_bwd";
    let dev = input.device();
    ensure_same_device(dev, grad_out.device(), op)?;
    ensure_same_device(dev, weight.device(), op)?;
    let _ = cpu_ops::validate_conv_tbc_bwd(&grad_out, &input, &weight, pad)?;

    match dev {
        Device::Cpu => {
            let (di, dw, db) = cpu_ops::run_conv_tbc_bwd(cpu_pool(), grad_out, input, weight, pad)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(di),
                StorageBuffer::Cpu(dw),
                StorageBuffer::Cpu(db),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (di, dw, db, cu, hit) = ctx.run_conv_tbc_bwd(grad_out, input, weight, pad)?;
            record_igpu_op(cu, hit);
            Ok((
                StorageBuffer::Igpu(di),
                StorageBuffer::Igpu(dw),
                StorageBuffer::Igpu(db),
            ))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_conv_tbc_bwd(grad_out, input, weight, pad)
        }
        Device::Meta => {
            let di_b = checked_out_bytes(input.shape.checked_numel()?, input.dtype, op)?;
            let dw_b = checked_out_bytes(weight.shape.checked_numel()?, weight.dtype, op)?;
            let db_b = checked_out_bytes(weight.shape.dims()[2], input.dtype, op)?;
            record_meta_op();
            Ok((
                meta::alloc_zeroed(di_b),
                meta::alloc_zeroed(dw_b),
                meta::alloc_zeroed(db_b),
            ))
        }
    }
}

// ============================================================================
// 4. Fractional Max Pool 2D & 3D Forward / Backward
// ============================================================================

/// Dispatches `fractional_max_pool2d` forward returning `(output, indices [I64])`.
pub fn run_fractional_max_pool2d_fwd(
    input: TensorView<'_>,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: TensorView<'_>,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let op = "fractional_max_pool2d_fwd";
    let dev = input.device();
    ensure_same_device(dev, random_samples.device(), op)?;
    let layout = cpu_ops::validate_fractional_max_pool2d_fwd(
        &input,
        kernel_size,
        output_size,
        &random_samples,
    )?;

    match dev {
        Device::Cpu => {
            let (out, idx) = cpu_ops::run_fractional_max_pool2d_fwd(
                cpu_pool(),
                input,
                kernel_size,
                output_size,
                random_samples,
            )?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(out), StorageBuffer::Cpu(idx)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, idx, cu, hit) = if layout.unbatched {
                let in_s4 = prepend_unit_dim_shape(input.shape);
                let in_st4 = prepend_unit_dim_strides(input.strides);
                let in_v4 = TensorView {
                    buf: input.buf,
                    shape: &in_s4,
                    strides: &in_st4,
                    offset: input.offset,
                    dtype: input.dtype,
                };
                if random_samples.shape.rank() == 2 {
                    let rs_s3 = prepend_unit_dim_shape(random_samples.shape);
                    let rs_st3 = prepend_unit_dim_strides(random_samples.strides);
                    let rs_v3 = TensorView {
                        buf: random_samples.buf,
                        shape: &rs_s3,
                        strides: &rs_st3,
                        offset: random_samples.offset,
                        dtype: random_samples.dtype,
                    };
                    ctx.run_fractional_max_pool2d_fwd(in_v4, kernel_size, output_size, rs_v3)?
                } else {
                    ctx.run_fractional_max_pool2d_fwd(
                        in_v4,
                        kernel_size,
                        output_size,
                        random_samples,
                    )?
                }
            } else {
                ctx.run_fractional_max_pool2d_fwd(input, kernel_size, output_size, random_samples)?
            };
            record_igpu_op(cu, hit);
            Ok((StorageBuffer::Igpu(out), StorageBuffer::Igpu(idx)))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            if layout.unbatched {
                let in_s4 = prepend_unit_dim_shape(input.shape);
                let in_st4 = prepend_unit_dim_strides(input.strides);
                let in_v4 = TensorView {
                    buf: input.buf,
                    shape: &in_s4,
                    strides: &in_st4,
                    offset: input.offset,
                    dtype: input.dtype,
                };
                if random_samples.shape.rank() == 2 {
                    let rs_s3 = prepend_unit_dim_shape(random_samples.shape);
                    let rs_st3 = prepend_unit_dim_strides(random_samples.strides);
                    let rs_v3 = TensorView {
                        buf: random_samples.buf,
                        shape: &rs_s3,
                        strides: &rs_st3,
                        offset: random_samples.offset,
                        dtype: random_samples.dtype,
                    };
                    dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool2d_fwd(
                        in_v4,
                        kernel_size,
                        output_size,
                        rs_v3,
                    )
                } else {
                    dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool2d_fwd(
                        in_v4,
                        kernel_size,
                        output_size,
                        random_samples,
                    )
                }
            } else {
                dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool2d_fwd(
                    input,
                    kernel_size,
                    output_size,
                    random_samples,
                )
            }
        }
        Device::Meta => {
            let numel = layout.out_shape.checked_numel()?;
            let out_b = checked_out_bytes(numel, input.dtype, op)?;
            let idx_b = checked_out_bytes(numel, DType::I64, op)?;
            record_meta_op();
            Ok((meta::alloc_zeroed(out_b), meta::alloc_zeroed(idx_b)))
        }
    }
}

/// Dispatches `fractional_max_pool2d` backward scatter-add.
pub fn run_fractional_max_pool2d_bwd(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: [usize; 4],
) -> FireResult<StorageBuffer> {
    let op = "fractional_max_pool2d_bwd";
    let dev = grad_out.device();
    ensure_same_device(dev, indices.device(), op)?;
    let _ = cpu_ops::validate_fractional_max_pool2d_bwd(&grad_out, &indices, in_shape)?;

    match dev {
        Device::Cpu => {
            let out =
                cpu_ops::run_fractional_max_pool2d_bwd(cpu_pool(), grad_out, indices, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = if grad_out.shape.rank() == 3 {
                let go_s4 = prepend_unit_dim_shape(grad_out.shape);
                let go_st4 = prepend_unit_dim_strides(grad_out.strides);
                let idx_s4 = prepend_unit_dim_shape(indices.shape);
                let idx_st4 = prepend_unit_dim_strides(indices.strides);
                let go_v4 = TensorView {
                    buf: grad_out.buf,
                    shape: &go_s4,
                    strides: &go_st4,
                    offset: grad_out.offset,
                    dtype: grad_out.dtype,
                };
                let idx_v4 = TensorView {
                    buf: indices.buf,
                    shape: &idx_s4,
                    strides: &idx_st4,
                    offset: indices.offset,
                    dtype: indices.dtype,
                };
                ctx.run_fractional_max_pool2d_bwd(go_v4, idx_v4, in_shape)?
            } else {
                ctx.run_fractional_max_pool2d_bwd(grad_out, indices, in_shape)?
            };
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            if grad_out.shape.rank() == 3 {
                let go_s4 = prepend_unit_dim_shape(grad_out.shape);
                let go_st4 = prepend_unit_dim_strides(grad_out.strides);
                let idx_s4 = prepend_unit_dim_shape(indices.shape);
                let idx_st4 = prepend_unit_dim_strides(indices.strides);
                let go_v4 = TensorView {
                    buf: grad_out.buf,
                    shape: &go_s4,
                    strides: &go_st4,
                    offset: grad_out.offset,
                    dtype: grad_out.dtype,
                };
                let idx_v4 = TensorView {
                    buf: indices.buf,
                    shape: &idx_s4,
                    strides: &idx_st4,
                    offset: indices.offset,
                    dtype: indices.dtype,
                };
                dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool2d_bwd(
                    go_v4, idx_v4, in_shape,
                )
            } else {
                dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool2d_bwd(
                    grad_out, indices, in_shape,
                )
            }
        }
        Device::Meta => {
            let numel = Shape::try_new(&in_shape)?.checked_numel()?;
            let bytes = checked_out_bytes(numel, grad_out.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

/// Dispatches `fractional_max_pool3d` forward returning `(output, indices [I64])`.
pub fn run_fractional_max_pool3d_fwd(
    input: TensorView<'_>,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: TensorView<'_>,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let op = "fractional_max_pool3d_fwd";
    let dev = input.device();
    ensure_same_device(dev, random_samples.device(), op)?;
    let layout = cpu_ops::validate_fractional_max_pool3d_fwd(
        &input,
        kernel_size,
        output_size,
        &random_samples,
    )?;

    match dev {
        Device::Cpu => {
            let (out, idx) = cpu_ops::run_fractional_max_pool3d_fwd(
                cpu_pool(),
                input,
                kernel_size,
                output_size,
                random_samples,
            )?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(out), StorageBuffer::Cpu(idx)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, idx, cu, hit) = if layout.unbatched {
                let in_s5 = prepend_unit_dim_shape(input.shape);
                let in_st5 = prepend_unit_dim_strides(input.strides);
                let in_v5 = TensorView {
                    buf: input.buf,
                    shape: &in_s5,
                    strides: &in_st5,
                    offset: input.offset,
                    dtype: input.dtype,
                };
                if random_samples.shape.rank() == 2 {
                    let rs_s3 = prepend_unit_dim_shape(random_samples.shape);
                    let rs_st3 = prepend_unit_dim_strides(random_samples.strides);
                    let rs_v3 = TensorView {
                        buf: random_samples.buf,
                        shape: &rs_s3,
                        strides: &rs_st3,
                        offset: random_samples.offset,
                        dtype: random_samples.dtype,
                    };
                    ctx.run_fractional_max_pool3d_fwd(in_v5, kernel_size, output_size, rs_v3)?
                } else {
                    ctx.run_fractional_max_pool3d_fwd(
                        in_v5,
                        kernel_size,
                        output_size,
                        random_samples,
                    )?
                }
            } else {
                ctx.run_fractional_max_pool3d_fwd(input, kernel_size, output_size, random_samples)?
            };
            record_igpu_op(cu, hit);
            Ok((StorageBuffer::Igpu(out), StorageBuffer::Igpu(idx)))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            if layout.unbatched {
                let in_s5 = prepend_unit_dim_shape(input.shape);
                let in_st5 = prepend_unit_dim_strides(input.strides);
                let in_v5 = TensorView {
                    buf: input.buf,
                    shape: &in_s5,
                    strides: &in_st5,
                    offset: input.offset,
                    dtype: input.dtype,
                };
                if random_samples.shape.rank() == 2 {
                    let rs_s3 = prepend_unit_dim_shape(random_samples.shape);
                    let rs_st3 = prepend_unit_dim_strides(random_samples.strides);
                    let rs_v3 = TensorView {
                        buf: random_samples.buf,
                        shape: &rs_s3,
                        strides: &rs_st3,
                        offset: random_samples.offset,
                        dtype: random_samples.dtype,
                    };
                    dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool3d_fwd(
                        in_v5,
                        kernel_size,
                        output_size,
                        rs_v3,
                    )
                } else {
                    dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool3d_fwd(
                        in_v5,
                        kernel_size,
                        output_size,
                        random_samples,
                    )
                }
            } else {
                dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool3d_fwd(
                    input,
                    kernel_size,
                    output_size,
                    random_samples,
                )
            }
        }
        Device::Meta => {
            let numel = layout.out_shape.checked_numel()?;
            let out_b = checked_out_bytes(numel, input.dtype, op)?;
            let idx_b = checked_out_bytes(numel, DType::I64, op)?;
            record_meta_op();
            Ok((meta::alloc_zeroed(out_b), meta::alloc_zeroed(idx_b)))
        }
    }
}

/// Dispatches `fractional_max_pool3d` backward scatter-add.
pub fn run_fractional_max_pool3d_bwd(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: [usize; 5],
) -> FireResult<StorageBuffer> {
    let op = "fractional_max_pool3d_bwd";
    let dev = grad_out.device();
    ensure_same_device(dev, indices.device(), op)?;
    let _ = cpu_ops::validate_fractional_max_pool3d_bwd(&grad_out, &indices, in_shape)?;

    match dev {
        Device::Cpu => {
            let out =
                cpu_ops::run_fractional_max_pool3d_bwd(cpu_pool(), grad_out, indices, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = if grad_out.shape.rank() == 4 {
                let go_s5 = prepend_unit_dim_shape(grad_out.shape);
                let go_st5 = prepend_unit_dim_strides(grad_out.strides);
                let idx_s5 = prepend_unit_dim_shape(indices.shape);
                let idx_st5 = prepend_unit_dim_strides(indices.strides);
                let go_v5 = TensorView {
                    buf: grad_out.buf,
                    shape: &go_s5,
                    strides: &go_st5,
                    offset: grad_out.offset,
                    dtype: grad_out.dtype,
                };
                let idx_v5 = TensorView {
                    buf: indices.buf,
                    shape: &idx_s5,
                    strides: &idx_st5,
                    offset: indices.offset,
                    dtype: indices.dtype,
                };
                ctx.run_fractional_max_pool3d_bwd(go_v5, idx_v5, in_shape)?
            } else {
                ctx.run_fractional_max_pool3d_bwd(grad_out, indices, in_shape)?
            };
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            if grad_out.shape.rank() == 4 {
                let go_s5 = prepend_unit_dim_shape(grad_out.shape);
                let go_st5 = prepend_unit_dim_strides(grad_out.strides);
                let idx_s5 = prepend_unit_dim_shape(indices.shape);
                let idx_st5 = prepend_unit_dim_strides(indices.strides);
                let go_v5 = TensorView {
                    buf: grad_out.buf,
                    shape: &go_s5,
                    strides: &go_st5,
                    offset: grad_out.offset,
                    dtype: grad_out.dtype,
                };
                let idx_v5 = TensorView {
                    buf: indices.buf,
                    shape: &idx_s5,
                    strides: &idx_st5,
                    offset: indices.offset,
                    dtype: indices.dtype,
                };
                dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool3d_bwd(
                    go_v5, idx_v5, in_shape,
                )
            } else {
                dispatch_cuda_rocm_wave14::cuda_rocm_fractional_max_pool3d_bwd(
                    grad_out, indices, in_shape,
                )
            }
        }
        Device::Meta => {
            let numel = Shape::try_new(&in_shape)?.checked_numel()?;
            let bytes = checked_out_bytes(numel, grad_out.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

// ============================================================================
// 5. Threshold & RReLU Forward / Backward
// ============================================================================

/// Dispatches elementwise `threshold(x, threshold, value)` (`x <= threshold ? value : x`).
pub fn run_threshold_fwd(
    x: TensorView<'_>,
    threshold: f64,
    value: f64,
) -> FireResult<StorageBuffer> {
    let op = "threshold_fwd";
    cpu_ops::validate_threshold_fwd(&x, threshold, value)?;

    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_threshold_fwd(cpu_pool(), x, threshold, value)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_threshold_fwd(x, threshold, value)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_threshold_fwd(x, threshold as f32, value as f32)
        }
        Device::Meta => {
            let bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

/// Dispatches elementwise `threshold` backward (`x <= threshold ? 0 : grad_out`).
pub fn run_threshold_bwd(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    threshold: f64,
) -> FireResult<StorageBuffer> {
    let op = "threshold_bwd";
    let dev = x.device();
    ensure_same_device(dev, grad_out.device(), op)?;
    cpu_ops::validate_threshold_bwd(&grad_out, &x, threshold)?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_threshold_bwd(cpu_pool(), grad_out, x, threshold)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_threshold_bwd(grad_out, x, threshold)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_threshold_bwd(grad_out, x, threshold as f32)
        }
        Device::Meta => {
            let bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

/// Dispatches elementwise `rrelu(x, noise)` (`x <= 0 ? x * noise : x`).
pub fn run_rrelu_fwd(x: TensorView<'_>, noise: TensorView<'_>) -> FireResult<StorageBuffer> {
    let op = "rrelu_fwd";
    let dev = x.device();
    ensure_same_device(dev, noise.device(), op)?;
    cpu_ops::validate_rrelu_fwd(&x, &noise)?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_rrelu_fwd(cpu_pool(), x, noise)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_rrelu_fwd(x, noise)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_rrelu_fwd(x, noise)
        }
        Device::Meta => {
            let bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

/// Dispatches elementwise `rrelu` backward (`x > 0 ? grad_out : grad_out * noise`).
pub fn run_rrelu_bwd(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    noise: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    let op = "rrelu_bwd";
    let dev = x.device();
    ensure_same_device(dev, grad_out.device(), op)?;
    ensure_same_device(dev, noise.device(), op)?;
    cpu_ops::validate_rrelu_bwd(&grad_out, &x, &noise)?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_rrelu_bwd(cpu_pool(), grad_out, x, noise)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_rrelu_bwd(grad_out, x, noise)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_rrelu_bwd(grad_out, x, noise)
        }
        Device::Meta => {
            let bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

// ============================================================================
// 6. BSR SpMM & Sampled AddMM (CSR)
// ============================================================================

/// Dispatches Block Sparse Row SpMM (`BSR @ dense`).
#[allow(clippy::too_many_arguments)]
pub fn run_bsr_spmm(
    crow: TensorView<'_>,
    col: TensorView<'_>,
    vals: TensorView<'_>,
    dense: TensorView<'_>,
    m_blocks: usize,
    block_r: usize,
    block_c: usize,
    n_cols: usize,
) -> FireResult<StorageBuffer> {
    let op = "bsr_spmm";
    let dev = vals.device();
    ensure_same_device(dev, crow.device(), op)?;
    ensure_same_device(dev, col.device(), op)?;
    ensure_same_device(dev, dense.device(), op)?;
    let out_shape = cpu_ops::validate_bsr_spmm(
        &crow, &col, &vals, &dense, m_blocks, block_r, block_c, n_cols,
    )?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_bsr_spmm(
                cpu_pool(),
                crow,
                col,
                vals,
                dense,
                m_blocks,
                block_r,
                block_c,
                n_cols,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) =
                ctx.run_bsr_spmm(crow, col, vals, dense, m_blocks, block_r, block_c, n_cols)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => dispatch_cuda_rocm_wave14::cuda_rocm_bsr_spmm(
            crow, col, vals, dense, m_blocks, block_r, block_c, n_cols,
        ),
        Device::Meta => {
            let bytes = checked_out_bytes(out_shape.checked_numel()?, vals.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

/// Dispatches CSR `sampled_addmm` (`beta * vals + alpha * (mat1 @ mat2)[spy]`).
#[allow(clippy::too_many_arguments)]
pub fn run_sampled_addmm_csr(
    crow: TensorView<'_>,
    col: TensorView<'_>,
    vals: TensorView<'_>,
    mat1: TensorView<'_>,
    mat2: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
    beta: f32,
    alpha: f32,
) -> FireResult<StorageBuffer> {
    let op = "sampled_addmm_csr";
    let dev = vals.device();
    ensure_same_device(dev, crow.device(), op)?;
    ensure_same_device(dev, col.device(), op)?;
    ensure_same_device(dev, mat1.device(), op)?;
    ensure_same_device(dev, mat2.device(), op)?;
    let out_shape = cpu_ops::validate_sampled_addmm_csr(
        &crow, &col, &vals, &mat1, &mat2, m, k, n, beta, alpha,
    )?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_sampled_addmm_csr(
                cpu_pool(),
                crow,
                col,
                vals,
                mat1,
                mat2,
                m,
                k,
                n,
                beta,
                alpha,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) =
                ctx.run_sampled_addmm_csr(crow, col, vals, mat1, mat2, m, k, n, beta, alpha)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm_wave14::cuda_rocm_sampled_addmm_csr(
                crow, col, vals, mat1, mat2, m, k, n, beta, alpha,
            )
        }
        Device::Meta => {
            let bytes = checked_out_bytes(out_shape.checked_numel()?, vals.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}

/// Dispatches `2:4` semi-structured sparse-dense matrix multiplication:
/// `compressed_values [M, K/2]` + `metadata [M, K/4] (U8)` @ `rhs [K, N]` -> `[M, N]`.
///
/// Runs natively on `Device::Cpu` and OpenCL `Device::Igpu` (`cpu_fallback_ops == 0`).
pub fn run_semi_structured_2_4_mm(
    compressed_values: TensorView<'_>,
    metadata: TensorView<'_>,
    rhs: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<StorageBuffer> {
    let op = "semi_structured_2_4_mm";
    let dev = compressed_values.device();
    ensure_same_device(dev, metadata.device(), op)?;
    ensure_same_device(dev, rhs.device(), op)?;
    let out_shape =
        cpu_ops::validate_semi_structured_2_4_mm(&compressed_values, &metadata, &rhs, m, k, n)?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_semi_structured_2_4_mm(
                cpu_pool(),
                compressed_values,
                metadata,
                rhs,
                m,
                k,
                n,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) =
                ctx.run_semi_structured_2_4_mm(compressed_values, metadata, rhs, m, k, n)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_discrete_gpu_host_fallback(dev, || {
            let hc = host_copy_buffer(compressed_values)?;
            let hm = host_copy_buffer(metadata)?;
            let hr = host_copy_buffer(rhs)?;
            cpu_ops::run_semi_structured_2_4_mm(
                cpu_pool(),
                rebind_view(compressed_values, &hc),
                rebind_view(metadata, &hm),
                rebind_view(rhs, &hr),
                m,
                k,
                n,
            )
        }),
        Device::Meta => {
            let bytes = checked_out_bytes(out_shape.checked_numel()?, compressed_values.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(bytes))
        }
    }
}
