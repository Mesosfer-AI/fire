#![forbid(unsafe_code)]
//! Wave 14 unified native discrete-GPU (`Device::Cuda` and `Device::Rocm`) dispatch wrappers.
//!
//! Implements the 16 `pub(crate)` discrete-GPU entry points called by [`crate::dispatch_wave14`]:
//! - FlexAttention forward & backward (`cuda_rocm_flex_attention_fwd`, `cuda_rocm_flex_attention_bwd`)
//! - Memory-format permutation & strided scatter (`cuda_rocm_channels_last_permute`,
//!   `cuda_rocm_as_strided_scatter`)
//! - Temporal-batch-channel convolution (`cuda_rocm_conv_tbc_fwd`, `cuda_rocm_conv_tbc_bwd`)
//! - Fractional max pooling 2D & 3D (`cuda_rocm_fractional_max_pool2d_fwd`,
//!   `cuda_rocm_fractional_max_pool2d_bwd`, `cuda_rocm_fractional_max_pool3d_fwd`,
//!   `cuda_rocm_fractional_max_pool3d_bwd`)
//! - Threshold & RReLU activations (`cuda_rocm_threshold_fwd`, `cuda_rocm_threshold_bwd`,
//!   `cuda_rocm_rrelu_fwd`, `cuda_rocm_rrelu_bwd`)
//! - Sparse BSR SpMM & CSR SDDMM (`cuda_rocm_bsr_spmm`, `cuda_rocm_sampled_addmm_csr`).
//!
//! Every function executes natively on `CudaContext` (`record_cuda_op`) or `RocmContext`
//! (`record_rocm_op`) with `cpu_fallback_ops == 0` (never calling `record_fallback_op()`).
//! Non-`F32` float inputs (`F16` / `BF16` / `F64`) and `I32` index views are cast purely
//! on-device via native `run_cast_dtype` kernels so discrete-GPU paths stay zero-fallback.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::cuda::kernels_wave14::CudaFlexScoreMod;
use crate::cuda::ops_dispatch_wave14::FlexAttentionCudaParams;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::rocm::kernels_wave14::RocmFlexScoreMod;
use crate::rocm::ops_dispatch::rocm_dispatch_context;
use crate::rocm::ops_dispatch_wave14::FlexAttentionRocmParams;
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{
    cuda, record_cuda_op, record_rocm_op, unsupported_device_err, StorageBuffer, TensorView,
};

// ============================================================================
// Context Dispatch & On-Device Cast / View Adaptation Helpers
// ============================================================================

#[inline]
fn run_cuda_wave14<T>(ord: usize, f: impl FnOnce(&CudaContext) -> FireResult<T>) -> FireResult<T> {
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    let out = f(&ctx)?;
    record_cuda_op(ord);
    Ok(out)
}

#[inline]
fn run_rocm_wave14<T>(ord: usize, f: impl FnOnce(&RocmContext) -> FireResult<T>) -> FireResult<T> {
    let ctx = rocm_dispatch_context(ord)?;
    let out = f(&ctx)?;
    record_rocm_op(ord);
    Ok(out)
}

struct OwnedDeviceView {
    buf: StorageBuffer,
    shape: Shape,
    strides: Strides,
    dtype: DType,
}

impl OwnedDeviceView {
    #[inline]
    fn view(&self) -> TensorView<'_> {
        TensorView {
            buf: &self.buf,
            shape: &self.shape,
            strides: &self.strides,
            offset: 0,
            dtype: self.dtype,
        }
    }
}

fn maybe_cast_cuda(
    ctx: &CudaContext,
    view: TensorView<'_>,
    target_dtype: DType,
) -> FireResult<Option<OwnedDeviceView>> {
    if view.dtype == target_dtype {
        return Ok(None);
    }
    let buf = ctx.run_cast_dtype(view, target_dtype)?;
    let shape = view.shape.clone();
    let strides = Strides::contiguous(&shape);
    Ok(Some(OwnedDeviceView {
        buf: StorageBuffer::Cuda(buf),
        shape,
        strides,
        dtype: target_dtype,
    }))
}

fn maybe_cast_rocm(
    ctx: &RocmContext,
    view: TensorView<'_>,
    target_dtype: DType,
) -> FireResult<Option<OwnedDeviceView>> {
    if view.dtype == target_dtype {
        return Ok(None);
    }
    let buf = ctx.run_cast_dtype(view, target_dtype)?;
    let shape = view.shape.clone();
    let strides = Strides::contiguous(&shape);
    Ok(Some(OwnedDeviceView {
        buf: StorageBuffer::Rocm(buf),
        shape,
        strides,
        dtype: target_dtype,
    }))
}

fn cast_cuda_out(
    ctx: &CudaContext,
    buf: CudaBuffer,
    shape: &Shape,
    dst_dtype: DType,
) -> FireResult<StorageBuffer> {
    if dst_dtype == DType::F32 {
        return Ok(StorageBuffer::Cuda(buf));
    }
    let strides = Strides::contiguous(shape);
    let src = StorageBuffer::Cuda(buf);
    let tv = TensorView {
        buf: &src,
        shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };
    Ok(StorageBuffer::Cuda(ctx.run_cast_dtype(tv, dst_dtype)?))
}

fn cast_rocm_out(
    ctx: &RocmContext,
    buf: RocmBuffer,
    shape: &Shape,
    dst_dtype: DType,
) -> FireResult<StorageBuffer> {
    if dst_dtype == DType::F32 {
        return Ok(StorageBuffer::Rocm(buf));
    }
    let strides = Strides::contiguous(shape);
    let src = StorageBuffer::Rocm(buf);
    let tv = TensorView {
        buf: &src,
        shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };
    Ok(StorageBuffer::Rocm(ctx.run_cast_dtype(tv, dst_dtype)?))
}

#[inline]
fn cuda_score_mod_from_wave14_code(code: u8) -> FireResult<CudaFlexScoreMod> {
    match code {
        0 => Ok(CudaFlexScoreMod::Noop),
        1 => Ok(CudaFlexScoreMod::Causal),
        2 => Ok(CudaFlexScoreMod::SlidingWindow),
        3 => Ok(CudaFlexScoreMod::Alibi),
        4 => Ok(CudaFlexScoreMod::Softcap),
        5 => Ok(CudaFlexScoreMod::SoftcapCausal),
        6 => Ok(CudaFlexScoreMod::DocumentMask),
        7 => Ok(CudaFlexScoreMod::BiasTensor),
        _ => Err(FireError::InvalidArgument(format!(
            "flex_attention: unknown score_mod_code {code} (expected 0..=7)"
        ))),
    }
}

#[inline]
fn rocm_score_mod_from_wave14_code(code: u8) -> FireResult<RocmFlexScoreMod> {
    match code {
        0 => Ok(RocmFlexScoreMod::Identity),
        1 => Ok(RocmFlexScoreMod::Causal),
        2 => Ok(RocmFlexScoreMod::SlidingWindow),
        3 => Ok(RocmFlexScoreMod::Alibi),
        4 => Ok(RocmFlexScoreMod::Softcap),
        5 => Ok(RocmFlexScoreMod::CausalSoftcap),
        6 => Ok(RocmFlexScoreMod::DocumentMask),
        // In `dispatch_wave14::FlexScoreModKind`, code 7 is `BiasTensor` (unmasked additive bias).
        7 => Ok(RocmFlexScoreMod::Identity),
        _ => Err(FireError::InvalidArgument(format!(
            "flex_attention: unknown score_mod_code {code} (expected 0..=7)"
        ))),
    }
}

#[inline]
fn infer_block_mask_sizes(
    block_mask: Option<TensorView<'_>>,
    seq_q: usize,
    seq_k: usize,
) -> (usize, usize) {
    let Some(bm) = block_mask else {
        return (0, 0);
    };
    let dims = bm.shape.dims();
    if dims.len() < 2 {
        return (1, 1);
    }
    let qm = dims[dims.len() - 2];
    let km = dims[dims.len() - 1];
    let bq = if qm == 0 || qm == seq_q {
        1
    } else {
        seq_q.div_ceil(qm)
    };
    let bk = if km == 0 || km == seq_k {
        1
    } else {
        seq_k.div_ceil(km)
    };
    (bq, bk)
}

#[inline]
fn strides_match_for_dims(dims: &[usize], actual: &[usize], expected: &[usize]) -> bool {
    dims.len() == actual.len()
        && dims.len() == expected.len()
        && dims
            .iter()
            .zip(actual.iter().zip(expected.iter()))
            .all(|(&d, (&a, &e))| d <= 1 || a == e)
}

#[inline]
fn channels_last_2d_strides(dims: &[usize]) -> [usize; 4] {
    let (_n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
    let wc = w.saturating_mul(c);
    let hwc = h.saturating_mul(wc);
    [hwc, 1, wc, c]
}

#[inline]
fn channels_last_3d_strides(dims: &[usize]) -> [usize; 5] {
    let (_n, c, d, h, w) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
    let wc = w.saturating_mul(c);
    let hwc = h.saturating_mul(wc);
    let dhwc = d.saturating_mul(hwc);
    [dhwc, 1, hwc, wc, c]
}

// ============================================================================
// 1. FlexAttention Forward & Backward
// ============================================================================

const P3_CUBLAS_ATTN_MAX_SCORES: usize = 16_777_216;

#[inline]
fn is_p3_cublas_attn_eligible(
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    block_mask: Option<&TensorView<'_>>,
    doc_ids: Option<&TensorView<'_>>,
    score_mod_code: u8,
) -> bool {
    if !matches!(q.dtype, DType::F32 | DType::F16 | DType::BF16)
        || k.dtype != q.dtype
        || v.dtype != q.dtype
    {
        return false;
    }
    if !matches!(score_mod_code, 0 | 1 | 2 | 7) || block_mask.is_some() || doc_ids.is_some() {
        return false;
    }
    let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
    if qd.len() != 4 || kd.len() != 4 || vd.len() != 4 {
        return false;
    }
    let (batch, hq, seq_q, hd) = (qd[0], qd[1], qd[2], qd[3]);
    let (hkv, seq_k, hdv) = (kd[1], kd[2], vd[3]);
    if kd[0] != batch
        || vd != kd
        || hd == 0
        || hdv != hd
        || hq == 0
        || hkv == 0
        || !hq.is_multiple_of(hkv)
    {
        return false;
    }
    let scores_ok = batch
        .checked_mul(hq)
        .and_then(|x| x.checked_mul(seq_q))
        .and_then(|x| x.checked_mul(seq_k))
        .is_some_and(|n| n > 0 && n <= P3_CUBLAS_ATTN_MAX_SCORES);
    if !scores_ok {
        return false;
    }
    if let Some(bv) = bias {
        if !matches!(bv.dtype, DType::F32 | DType::F16 | DType::BF16) || bv.shape.rank() > 4 {
            return false;
        }
    }
    true
}

#[inline]
fn is_p2_flash_attn_eligible(
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    block_mask: Option<&TensorView<'_>>,
    doc_ids: Option<&TensorView<'_>>,
    score_mod_code: u8,
) -> bool {
    if !matches!(q.dtype, DType::F32 | DType::F16 | DType::BF16)
        || k.dtype != q.dtype
        || v.dtype != q.dtype
    {
        return false;
    }
    if !matches!(score_mod_code, 0 | 1 | 2 | 7) || block_mask.is_some() || doc_ids.is_some() {
        return false;
    }
    let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
    if qd.len() != 4 || kd.len() != 4 || vd.len() != 4 {
        return false;
    }
    let (batch, hq, seq_q, hd) = (qd[0], qd[1], qd[2], qd[3]);
    let (hkv, seq_k, hdv) = (kd[1], kd[2], vd[3]);
    if batch == 0
        || batch > 65_535
        || seq_q == 0
        || seq_k == 0
        || hd == 0
        || hd > 128
        || hdv != hd
        || hq == 0
        || hq > 65_535
        || hkv == 0
        || !hq.is_multiple_of(hkv)
    {
        return false;
    }
    if let Some(bv) = bias {
        if !matches!(bv.dtype, DType::F32 | DType::F16 | DType::BF16) || bv.shape.rank() > 4 {
            return false;
        }
    }
    true
}

/// Native CUDA/ROCm FlexAttention forward dispatcher (`cpu_fallback_ops == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cuda_rocm_flex_attention_fwd(
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    block_mask: Option<TensorView<'_>>,
    doc_ids: Option<TensorView<'_>>,
    slopes: Option<TensorView<'_>>,
    score_mod_code: u8,
    scale: f32,
    softcap: f32,
    window: i32,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let orig_dtype = q.dtype;
    let lse_dtype = if orig_dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let qd = q.shape.dims();
    let kd = k.shape.dims();
    let vd = v.shape.dims();
    if qd.len() != 4 || kd.len() != 4 || vd.len() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention_fwd: expected 4D q/k/v, got {}, {}, {}",
            q.shape, k.shape, v.shape
        )));
    }
    let (batch, hq, seq_q) = (qd[0], qd[1], qd[2]);
    let seq_k = kd[2];
    let out_shape = Shape::try_new(&[batch, hq, seq_q, vd[3]])?;
    let lse_shape = Shape::try_new(&[batch, hq, seq_q])?;
    let (block_size_q, block_size_k) = infer_block_mask_sizes(block_mask, seq_q, seq_k);
    let window_size = if window > 0 { window as usize } else { 0 };

    match q.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            if ctx.has_cublas()
                && is_p3_cublas_attn_eligible(
                    &q,
                    &k,
                    &v,
                    bias.as_ref(),
                    block_mask.as_ref(),
                    doc_ids.as_ref(),
                    score_mod_code,
                )
            {
                let (out_buf, lse_buf) = ctx.run_cublas_flash_attn_fwd_p3(
                    q,
                    k,
                    v,
                    bias,
                    u32::from(score_mod_code),
                    scale,
                    window_size,
                )?;
                return Ok((StorageBuffer::Cuda(out_buf), StorageBuffer::Cuda(lse_buf)));
            }
            if is_p2_flash_attn_eligible(
                &q,
                &k,
                &v,
                bias.as_ref(),
                block_mask.as_ref(),
                doc_ids.as_ref(),
                score_mod_code,
            ) {
                let (out_buf, lse_buf) = ctx.run_flash_attn_fwd_p2(
                    q,
                    k,
                    v,
                    bias,
                    u32::from(score_mod_code),
                    scale,
                    window_size,
                )?;
                return Ok((StorageBuffer::Cuda(out_buf), StorageBuffer::Cuda(lse_buf)));
            }
            let params = FlexAttentionCudaParams {
                score_mod: cuda_score_mod_from_wave14_code(score_mod_code)?,
                scale: Some(scale),
                window_size,
                softcap,
                block_size_q,
                block_size_k,
            };
            let q_cast = maybe_cast_cuda(ctx, q, DType::F32)?;
            let k_cast = maybe_cast_cuda(ctx, k, DType::F32)?;
            let v_cast = maybe_cast_cuda(ctx, v, DType::F32)?;
            let b_cast = match bias {
                Some(bv) => maybe_cast_cuda(ctx, bv, DType::F32)?,
                None => None,
            };
            let slopes_cast = match slopes {
                Some(sv) => maybe_cast_cuda(ctx, sv, DType::F32)?,
                None => None,
            };

            let q_v = q_cast.as_ref().map_or(q, OwnedDeviceView::view);
            let k_v = k_cast.as_ref().map_or(k, OwnedDeviceView::view);
            let v_v = v_cast.as_ref().map_or(v, OwnedDeviceView::view);
            let b_v = bias.map(|orig| b_cast.as_ref().map_or(orig, OwnedDeviceView::view));
            let slopes_v =
                slopes.map(|orig| slopes_cast.as_ref().map_or(orig, OwnedDeviceView::view));

            let (out_f32, lse_f32) = ctx.run_flex_attention_fwd_cuda(
                q_v, k_v, v_v, b_v, block_mask, doc_ids, slopes_v, params,
            )?;
            let out_sb = cast_cuda_out(ctx, out_f32, &out_shape, orig_dtype)?;
            let lse_sb = cast_cuda_out(ctx, lse_f32, &lse_shape, lse_dtype)?;
            Ok((out_sb, lse_sb))
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let params = FlexAttentionRocmParams {
                score_mod: rocm_score_mod_from_wave14_code(score_mod_code)?,
                scale: Some(scale),
                window_size,
                softcap,
                prefix_len: 0,
                block_size_q,
                block_size_k,
            };
            let q_cast = maybe_cast_rocm(ctx, q, DType::F32)?;
            let k_cast = maybe_cast_rocm(ctx, k, DType::F32)?;
            let v_cast = maybe_cast_rocm(ctx, v, DType::F32)?;
            let b_cast = match bias {
                Some(bv) => maybe_cast_rocm(ctx, bv, DType::F32)?,
                None => None,
            };
            let slopes_cast = match slopes {
                Some(sv) => maybe_cast_rocm(ctx, sv, DType::F32)?,
                None => None,
            };

            let q_v = q_cast.as_ref().map_or(q, OwnedDeviceView::view);
            let k_v = k_cast.as_ref().map_or(k, OwnedDeviceView::view);
            let v_v = v_cast.as_ref().map_or(v, OwnedDeviceView::view);
            let b_v = bias.map(|orig| b_cast.as_ref().map_or(orig, OwnedDeviceView::view));
            let slopes_v =
                slopes.map(|orig| slopes_cast.as_ref().map_or(orig, OwnedDeviceView::view));

            let (out_f32, lse_f32) = ctx.run_flex_attention_fwd_rocm(
                q_v, k_v, v_v, b_v, block_mask, doc_ids, slopes_v, params,
            )?;
            let out_sb = cast_rocm_out(ctx, out_f32, &out_shape, orig_dtype)?;
            let lse_sb = cast_rocm_out(ctx, lse_f32, &lse_shape, lse_dtype)?;
            Ok((out_sb, lse_sb))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm FlexAttention analytical backward dispatcher (`cpu_fallback_ops == 0`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn cuda_rocm_flex_attention_bwd(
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
    score_mod_code: u8,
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
    let orig_dtype = q.dtype;
    let qd = q.shape.dims();
    let kd = k.shape.dims();
    if qd.len() != 4 || kd.len() != 4 || v.shape.dims().len() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention_bwd: expected 4D q/k/v, got {}, {}, {}",
            q.shape, k.shape, v.shape
        )));
    }
    let seq_q = qd[2];
    let seq_k = kd[2];
    let (block_size_q, block_size_k) = infer_block_mask_sizes(block_mask, seq_q, seq_k);
    let window_size = if window > 0 { window as usize } else { 0 };
    let need_dbias = bias.is_some() && need_dbias;

    match q.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            if !need_dbias
                && grad_out.dtype == orig_dtype
                && out.dtype == orig_dtype
                && ctx.has_cublas()
                && is_p3_cublas_attn_eligible(
                    &q,
                    &k,
                    &v,
                    bias.as_ref(),
                    block_mask.as_ref(),
                    doc_ids.as_ref(),
                    score_mod_code,
                )
            {
                let (dq, dk, dv) = ctx.run_cublas_flash_attn_bwd_p3(
                    grad_out,
                    q,
                    k,
                    v,
                    out,
                    lse,
                    bias,
                    u32::from(score_mod_code),
                    scale,
                    window_size,
                )?;
                return Ok((
                    StorageBuffer::Cuda(dq),
                    StorageBuffer::Cuda(dk),
                    StorageBuffer::Cuda(dv),
                    None,
                ));
            }
            if !need_dbias
                && grad_out.dtype == orig_dtype
                && out.dtype == orig_dtype
                && is_p2_flash_attn_eligible(
                    &q,
                    &k,
                    &v,
                    bias.as_ref(),
                    block_mask.as_ref(),
                    doc_ids.as_ref(),
                    score_mod_code,
                )
            {
                let (dq, dk, dv) = ctx.run_flash_attn_bwd_p2(
                    grad_out,
                    q,
                    k,
                    v,
                    out,
                    lse,
                    bias,
                    u32::from(score_mod_code),
                    scale,
                    window_size,
                )?;
                return Ok((
                    StorageBuffer::Cuda(dq),
                    StorageBuffer::Cuda(dk),
                    StorageBuffer::Cuda(dv),
                    None,
                ));
            }
            let params = FlexAttentionCudaParams {
                score_mod: cuda_score_mod_from_wave14_code(score_mod_code)?,
                scale: Some(scale),
                window_size,
                softcap,
                block_size_q,
                block_size_k,
            };
            let go_cast = maybe_cast_cuda(ctx, grad_out, DType::F32)?;
            let q_cast = maybe_cast_cuda(ctx, q, DType::F32)?;
            let k_cast = maybe_cast_cuda(ctx, k, DType::F32)?;
            let v_cast = maybe_cast_cuda(ctx, v, DType::F32)?;
            let o_cast = maybe_cast_cuda(ctx, out, DType::F32)?;
            let lse_cast = maybe_cast_cuda(ctx, lse, DType::F32)?;
            let b_cast = match bias {
                Some(bv) => maybe_cast_cuda(ctx, bv, DType::F32)?,
                None => None,
            };
            let slopes_cast = match slopes {
                Some(sv) => maybe_cast_cuda(ctx, sv, DType::F32)?,
                None => None,
            };

            let go_v = go_cast.as_ref().map_or(grad_out, OwnedDeviceView::view);
            let q_v = q_cast.as_ref().map_or(q, OwnedDeviceView::view);
            let k_v = k_cast.as_ref().map_or(k, OwnedDeviceView::view);
            let v_v = v_cast.as_ref().map_or(v, OwnedDeviceView::view);
            let o_v = o_cast.as_ref().map_or(out, OwnedDeviceView::view);
            let lse_v = lse_cast.as_ref().map_or(lse, OwnedDeviceView::view);
            let b_v = bias.map(|orig| b_cast.as_ref().map_or(orig, OwnedDeviceView::view));
            let slopes_v =
                slopes.map(|orig| slopes_cast.as_ref().map_or(orig, OwnedDeviceView::view));

            let (dq_f32, dk_f32, dv_f32, db_f32) = ctx.run_flex_attention_bwd_cuda(
                go_v, q_v, k_v, v_v, o_v, lse_v, b_v, block_mask, doc_ids, slopes_v, need_dbias,
                params,
            )?;
            let dq_sb = cast_cuda_out(ctx, dq_f32, q.shape, orig_dtype)?;
            let dk_sb = cast_cuda_out(ctx, dk_f32, k.shape, orig_dtype)?;
            let dv_sb = cast_cuda_out(ctx, dv_f32, v.shape, orig_dtype)?;
            let db_sb = match (db_f32, bias) {
                (Some(buf), Some(bv)) => Some(cast_cuda_out(ctx, buf, bv.shape, bv.dtype)?),
                _ => None,
            };
            Ok((dq_sb, dk_sb, dv_sb, db_sb))
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let params = FlexAttentionRocmParams {
                score_mod: rocm_score_mod_from_wave14_code(score_mod_code)?,
                scale: Some(scale),
                window_size,
                softcap,
                prefix_len: 0,
                block_size_q,
                block_size_k,
            };
            let go_cast = maybe_cast_rocm(ctx, grad_out, DType::F32)?;
            let q_cast = maybe_cast_rocm(ctx, q, DType::F32)?;
            let k_cast = maybe_cast_rocm(ctx, k, DType::F32)?;
            let v_cast = maybe_cast_rocm(ctx, v, DType::F32)?;
            let o_cast = maybe_cast_rocm(ctx, out, DType::F32)?;
            let lse_cast = maybe_cast_rocm(ctx, lse, DType::F32)?;
            let b_cast = match bias {
                Some(bv) => maybe_cast_rocm(ctx, bv, DType::F32)?,
                None => None,
            };
            let slopes_cast = match slopes {
                Some(sv) => maybe_cast_rocm(ctx, sv, DType::F32)?,
                None => None,
            };

            let go_v = go_cast.as_ref().map_or(grad_out, OwnedDeviceView::view);
            let q_v = q_cast.as_ref().map_or(q, OwnedDeviceView::view);
            let k_v = k_cast.as_ref().map_or(k, OwnedDeviceView::view);
            let v_v = v_cast.as_ref().map_or(v, OwnedDeviceView::view);
            let o_v = o_cast.as_ref().map_or(out, OwnedDeviceView::view);
            let lse_v = lse_cast.as_ref().map_or(lse, OwnedDeviceView::view);
            let b_v = bias.map(|orig| b_cast.as_ref().map_or(orig, OwnedDeviceView::view));
            let slopes_v =
                slopes.map(|orig| slopes_cast.as_ref().map_or(orig, OwnedDeviceView::view));

            let (dq_f32, dk_f32, dv_f32, db_f32) = ctx.run_flex_attention_bwd_rocm(
                go_v, q_v, k_v, v_v, o_v, lse_v, b_v, block_mask, doc_ids, slopes_v, need_dbias,
                params,
            )?;
            let dq_sb = cast_rocm_out(ctx, dq_f32, q.shape, orig_dtype)?;
            let dk_sb = cast_rocm_out(ctx, dk_f32, k.shape, orig_dtype)?;
            let dv_sb = cast_rocm_out(ctx, dv_f32, v.shape, orig_dtype)?;
            let db_sb = match (db_f32, bias) {
                (Some(buf), Some(bv)) => Some(cast_rocm_out(ctx, buf, bv.shape, bv.dtype)?),
                _ => None,
            };
            Ok((dq_sb, dk_sb, dv_sb, db_sb))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

// ============================================================================
// 2. Channels-Last Permute & As-Strided Scatter
// ============================================================================

/// Native CUDA/ROCm channels-last / strided memory-format permutation (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_channels_last_permute(
    x: TensorView<'_>,
    dst_strides: &[usize],
    out_numel: usize,
) -> FireResult<StorageBuffer> {
    let dims = x.shape.dims();
    let rank = dims.len();
    let numel = x.shape.checked_numel()?;
    let contig = Strides::contiguous(x.shape);
    let out_bytes = out_numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::OutOfBounds("channels_last_permute: byte size overflow".into())
    })?;

    match x.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            if out_numel == 0 || numel == 0 {
                return Ok(StorageBuffer::Cuda(ctx.alloc_zeroed(out_bytes)?));
            }
            if out_numel == numel && rank == 4 {
                let cl_st = channels_last_2d_strides(dims);
                if strides_match_for_dims(dims, dst_strides, &cl_st) {
                    let (_, buf) = ctx.run_channels_last_permute_cuda(x, true)?;
                    return Ok(StorageBuffer::Cuda(buf));
                }
                if strides_match_for_dims(dims, dst_strides, contig.as_slice())
                    && strides_match_for_dims(dims, x.strides.as_slice(), &cl_st)
                {
                    let nhwc_shape = Shape::try_new(&[dims[0], dims[2], dims[3], dims[1]])?;
                    let nhwc_strides = Strides::contiguous(&nhwc_shape);
                    let nhwc_view = TensorView {
                        buf: x.buf,
                        shape: &nhwc_shape,
                        strides: &nhwc_strides,
                        offset: x.offset,
                        dtype: x.dtype,
                    };
                    let (_, buf) = ctx.run_channels_last_permute_cuda(nhwc_view, false)?;
                    return Ok(StorageBuffer::Cuda(buf));
                }
            }
            if out_numel == numel && rank == 5 {
                let cl_st = channels_last_3d_strides(dims);
                if strides_match_for_dims(dims, dst_strides, &cl_st) {
                    let (_, buf) = ctx.run_channels_last_permute_cuda(x, true)?;
                    return Ok(StorageBuffer::Cuda(buf));
                }
                if strides_match_for_dims(dims, dst_strides, contig.as_slice())
                    && strides_match_for_dims(dims, x.strides.as_slice(), &cl_st)
                {
                    let ndhwc_shape =
                        Shape::try_new(&[dims[0], dims[2], dims[3], dims[4], dims[1]])?;
                    let ndhwc_strides = Strides::contiguous(&ndhwc_shape);
                    let ndhwc_view = TensorView {
                        buf: x.buf,
                        shape: &ndhwc_shape,
                        strides: &ndhwc_strides,
                        offset: x.offset,
                        dtype: x.dtype,
                    };
                    let (_, buf) = ctx.run_channels_last_permute_cuda(ndhwc_view, false)?;
                    return Ok(StorageBuffer::Cuda(buf));
                }
            }
            if out_numel == numel && strides_match_for_dims(dims, dst_strides, contig.as_slice()) {
                return Ok(StorageBuffer::Cuda(ctx.run_contiguous_copy(x)?));
            }
            let base_shape = Shape::try_new(&[out_numel])?;
            let base_strides = Strides::contiguous(&base_shape);
            let base_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(out_bytes)?);
            let base_view = TensorView {
                buf: &base_buf,
                shape: &base_shape,
                strides: &base_strides,
                offset: 0,
                dtype: x.dtype,
            };
            let out = ctx.run_as_strided_scatter_cuda(base_view, x, dims, dst_strides, 0)?;
            Ok(StorageBuffer::Cuda(out))
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            if out_numel == 0 || numel == 0 {
                return Ok(StorageBuffer::Rocm(ctx.alloc_zeroed(out_bytes)?));
            }
            if out_numel == numel && rank == 4 {
                let cl_st = channels_last_2d_strides(dims);
                if strides_match_for_dims(dims, dst_strides, &cl_st) {
                    let (_, buf) = ctx.run_channels_last_permute_rocm(x, true)?;
                    return Ok(StorageBuffer::Rocm(buf));
                }
                if strides_match_for_dims(dims, dst_strides, contig.as_slice())
                    && strides_match_for_dims(dims, x.strides.as_slice(), &cl_st)
                {
                    let nhwc_shape = Shape::try_new(&[dims[0], dims[2], dims[3], dims[1]])?;
                    let nhwc_strides = Strides::contiguous(&nhwc_shape);
                    let nhwc_view = TensorView {
                        buf: x.buf,
                        shape: &nhwc_shape,
                        strides: &nhwc_strides,
                        offset: x.offset,
                        dtype: x.dtype,
                    };
                    let (_, buf) = ctx.run_channels_last_permute_rocm(nhwc_view, false)?;
                    return Ok(StorageBuffer::Rocm(buf));
                }
            }
            if out_numel == numel && rank == 5 {
                let cl_st = channels_last_3d_strides(dims);
                if strides_match_for_dims(dims, dst_strides, &cl_st) {
                    let (_, buf) = ctx.run_channels_last_permute_rocm(x, true)?;
                    return Ok(StorageBuffer::Rocm(buf));
                }
                if strides_match_for_dims(dims, dst_strides, contig.as_slice())
                    && strides_match_for_dims(dims, x.strides.as_slice(), &cl_st)
                {
                    let ndhwc_shape =
                        Shape::try_new(&[dims[0], dims[2], dims[3], dims[4], dims[1]])?;
                    let ndhwc_strides = Strides::contiguous(&ndhwc_shape);
                    let ndhwc_view = TensorView {
                        buf: x.buf,
                        shape: &ndhwc_shape,
                        strides: &ndhwc_strides,
                        offset: x.offset,
                        dtype: x.dtype,
                    };
                    let (_, buf) = ctx.run_channels_last_permute_rocm(ndhwc_view, false)?;
                    return Ok(StorageBuffer::Rocm(buf));
                }
            }
            if out_numel == numel && strides_match_for_dims(dims, dst_strides, contig.as_slice()) {
                return Ok(StorageBuffer::Rocm(ctx.run_contiguous_copy(x)?));
            }
            let base_shape = Shape::try_new(&[out_numel])?;
            let base_strides = Strides::contiguous(&base_shape);
            let base_buf = StorageBuffer::Rocm(ctx.alloc_zeroed(out_bytes)?);
            let base_view = TensorView {
                buf: &base_buf,
                shape: &base_shape,
                strides: &base_strides,
                offset: 0,
                dtype: x.dtype,
            };
            let out = ctx.run_as_strided_scatter_rocm(base_view, x, dims, dst_strides, 0)?;
            Ok(StorageBuffer::Rocm(out))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm `as_strided_scatter` dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_as_strided_scatter(
    base: TensorView<'_>,
    src: TensorView<'_>,
    view_shape: &[usize],
    view_strides: &[usize],
    view_offset: usize,
) -> FireResult<StorageBuffer> {
    match base.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let out =
                ctx.run_as_strided_scatter_cuda(base, src, view_shape, view_strides, view_offset)?;
            Ok(StorageBuffer::Cuda(out))
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let out =
                ctx.run_as_strided_scatter_rocm(base, src, view_shape, view_strides, view_offset)?;
            Ok(StorageBuffer::Rocm(out))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

// ============================================================================
// 3. Conv TBC Forward & Backward
// ============================================================================

/// Native CUDA/ROCm `conv_tbc` forward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_conv_tbc_fwd(
    input: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    pad: usize,
) -> FireResult<StorageBuffer> {
    let orig_dtype = input.dtype;
    match input.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let in_c = maybe_cast_cuda(ctx, input, DType::F32)?;
            let w_c = maybe_cast_cuda(ctx, weight, DType::F32)?;
            let b_c = maybe_cast_cuda(ctx, bias, DType::F32)?;
            let (out_shape, out_f32) = ctx.run_conv_tbc_fwd_cuda(
                in_c.as_ref().map_or(input, OwnedDeviceView::view),
                w_c.as_ref().map_or(weight, OwnedDeviceView::view),
                Some(b_c.as_ref().map_or(bias, OwnedDeviceView::view)),
                pad,
            )?;
            cast_cuda_out(ctx, out_f32, &out_shape, orig_dtype)
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let in_c = maybe_cast_rocm(ctx, input, DType::F32)?;
            let w_c = maybe_cast_rocm(ctx, weight, DType::F32)?;
            let b_c = maybe_cast_rocm(ctx, bias, DType::F32)?;
            let (out_shape, out_f32) = ctx.run_conv_tbc_fwd_rocm(
                in_c.as_ref().map_or(input, OwnedDeviceView::view),
                w_c.as_ref().map_or(weight, OwnedDeviceView::view),
                Some(b_c.as_ref().map_or(bias, OwnedDeviceView::view)),
                pad,
            )?;
            cast_rocm_out(ctx, out_f32, &out_shape, orig_dtype)
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm `conv_tbc` backward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_conv_tbc_bwd(
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    weight: TensorView<'_>,
    pad: usize,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    let orig_dtype = input.dtype;
    let c_out = *weight.shape.dims().get(2).ok_or_else(|| {
        FireError::ShapeMismatch(format!(
            "conv_tbc_bwd: expected 3D weight [K, Cin, Cout], got {}",
            weight.shape
        ))
    })?;
    let bias_shape = Shape::try_new(&[c_out])?;

    match input.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let go_c = maybe_cast_cuda(ctx, grad_out, DType::F32)?;
            let in_c = maybe_cast_cuda(ctx, input, DType::F32)?;
            let w_c = maybe_cast_cuda(ctx, weight, DType::F32)?;
            let (gx_f32, gw_f32, gb_opt) = ctx.run_conv_tbc_bwd_cuda(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                in_c.as_ref().map_or(input, OwnedDeviceView::view),
                w_c.as_ref().map_or(weight, OwnedDeviceView::view),
                true,
                pad,
            )?;
            let gb_f32 = gb_opt.ok_or_else(|| {
                FireError::BackendError("conv_tbc_bwd(cuda): missing grad_bias buffer".into())
            })?;
            Ok((
                cast_cuda_out(ctx, gx_f32, input.shape, orig_dtype)?,
                cast_cuda_out(ctx, gw_f32, weight.shape, orig_dtype)?,
                cast_cuda_out(ctx, gb_f32, &bias_shape, orig_dtype)?,
            ))
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let go_c = maybe_cast_rocm(ctx, grad_out, DType::F32)?;
            let in_c = maybe_cast_rocm(ctx, input, DType::F32)?;
            let w_c = maybe_cast_rocm(ctx, weight, DType::F32)?;
            let (gx_f32, gw_f32, gb_opt) = ctx.run_conv_tbc_bwd_rocm(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                in_c.as_ref().map_or(input, OwnedDeviceView::view),
                w_c.as_ref().map_or(weight, OwnedDeviceView::view),
                true,
                pad,
            )?;
            let gb_f32 = gb_opt.ok_or_else(|| {
                FireError::BackendError("conv_tbc_bwd(rocm): missing grad_bias buffer".into())
            })?;
            Ok((
                cast_rocm_out(ctx, gx_f32, input.shape, orig_dtype)?,
                cast_rocm_out(ctx, gw_f32, weight.shape, orig_dtype)?,
                cast_rocm_out(ctx, gb_f32, &bias_shape, orig_dtype)?,
            ))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

// ============================================================================
// 4. Fractional Max Pool 2D & 3D Forward / Backward
// ============================================================================

/// Native CUDA/ROCm `fractional_max_pool2d` forward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_fractional_max_pool2d_fwd(
    input: TensorView<'_>,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: TensorView<'_>,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let orig_dtype = input.dtype;
    match input.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let in_c = maybe_cast_cuda(ctx, input, DType::F32)?;
            let rs_c = maybe_cast_cuda(ctx, random_samples, DType::F32)?;
            let (out_shape, out_f32, idx_buf) = ctx.run_fractional_max_pool2d_fwd_cuda(
                in_c.as_ref().map_or(input, OwnedDeviceView::view),
                kernel_size,
                output_size,
                rs_c.as_ref().map_or(random_samples, OwnedDeviceView::view),
            )?;
            let out_sb = cast_cuda_out(ctx, out_f32, &out_shape, orig_dtype)?;
            Ok((out_sb, StorageBuffer::Cuda(idx_buf)))
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let in_c = maybe_cast_rocm(ctx, input, DType::F32)?;
            let rs_c = maybe_cast_rocm(ctx, random_samples, DType::F32)?;
            let (out_shape, out_f32, idx_buf) = ctx.run_fractional_max_pool2d_fwd_rocm(
                in_c.as_ref().map_or(input, OwnedDeviceView::view),
                kernel_size,
                output_size,
                rs_c.as_ref().map_or(random_samples, OwnedDeviceView::view),
            )?;
            let out_sb = cast_rocm_out(ctx, out_f32, &out_shape, orig_dtype)?;
            Ok((out_sb, StorageBuffer::Rocm(idx_buf)))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm `fractional_max_pool2d` backward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_fractional_max_pool2d_bwd(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: [usize; 4],
) -> FireResult<StorageBuffer> {
    let orig_dtype = grad_out.dtype;
    let in_sh = Shape::try_new(&in_shape)?;
    match grad_out.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let go_c = maybe_cast_cuda(ctx, grad_out, DType::F32)?;
            let idx_c = maybe_cast_cuda(ctx, indices, DType::I64)?;
            let gi_f32 = ctx.run_fractional_max_pool2d_bwd_cuda(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                idx_c.as_ref().map_or(indices, OwnedDeviceView::view),
                &in_sh,
            )?;
            cast_cuda_out(ctx, gi_f32, &in_sh, orig_dtype)
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let go_c = maybe_cast_rocm(ctx, grad_out, DType::F32)?;
            let idx_c = maybe_cast_rocm(ctx, indices, DType::I64)?;
            let gi_f32 = ctx.run_fractional_max_pool2d_bwd_rocm(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                idx_c.as_ref().map_or(indices, OwnedDeviceView::view),
                &in_sh,
            )?;
            cast_rocm_out(ctx, gi_f32, &in_sh, orig_dtype)
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm `fractional_max_pool3d` forward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_fractional_max_pool3d_fwd(
    input: TensorView<'_>,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: TensorView<'_>,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let orig_dtype = input.dtype;
    match input.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let in_c = maybe_cast_cuda(ctx, input, DType::F32)?;
            let rs_c = maybe_cast_cuda(ctx, random_samples, DType::F32)?;
            let (out_shape, out_f32, idx_buf) = ctx.run_fractional_max_pool3d_fwd_cuda(
                in_c.as_ref().map_or(input, OwnedDeviceView::view),
                kernel_size,
                output_size,
                rs_c.as_ref().map_or(random_samples, OwnedDeviceView::view),
            )?;
            let out_sb = cast_cuda_out(ctx, out_f32, &out_shape, orig_dtype)?;
            Ok((out_sb, StorageBuffer::Cuda(idx_buf)))
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let in_c = maybe_cast_rocm(ctx, input, DType::F32)?;
            let rs_c = maybe_cast_rocm(ctx, random_samples, DType::F32)?;
            let (out_shape, out_f32, idx_buf) = ctx.run_fractional_max_pool3d_fwd_rocm(
                in_c.as_ref().map_or(input, OwnedDeviceView::view),
                kernel_size,
                output_size,
                rs_c.as_ref().map_or(random_samples, OwnedDeviceView::view),
            )?;
            let out_sb = cast_rocm_out(ctx, out_f32, &out_shape, orig_dtype)?;
            Ok((out_sb, StorageBuffer::Rocm(idx_buf)))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm `fractional_max_pool3d` backward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_fractional_max_pool3d_bwd(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: [usize; 5],
) -> FireResult<StorageBuffer> {
    let orig_dtype = grad_out.dtype;
    let in_sh = Shape::try_new(&in_shape)?;
    match grad_out.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let go_c = maybe_cast_cuda(ctx, grad_out, DType::F32)?;
            let idx_c = maybe_cast_cuda(ctx, indices, DType::I64)?;
            let gi_f32 = ctx.run_fractional_max_pool3d_bwd_cuda(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                idx_c.as_ref().map_or(indices, OwnedDeviceView::view),
                &in_sh,
            )?;
            cast_cuda_out(ctx, gi_f32, &in_sh, orig_dtype)
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let go_c = maybe_cast_rocm(ctx, grad_out, DType::F32)?;
            let idx_c = maybe_cast_rocm(ctx, indices, DType::I64)?;
            let gi_f32 = ctx.run_fractional_max_pool3d_bwd_rocm(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                idx_c.as_ref().map_or(indices, OwnedDeviceView::view),
                &in_sh,
            )?;
            cast_rocm_out(ctx, gi_f32, &in_sh, orig_dtype)
        }),
        other => Err(unsupported_device_err(other)),
    }
}

// ============================================================================
// 5. Threshold & RReLU Forward / Backward
// ============================================================================

/// Native CUDA/ROCm `threshold` forward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_threshold_fwd(
    x: TensorView<'_>,
    threshold: f32,
    value: f32,
) -> FireResult<StorageBuffer> {
    let orig_dtype = x.dtype;
    match x.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let x_c = maybe_cast_cuda(ctx, x, DType::F32)?;
            let out_f32 = ctx.run_threshold_fwd_cuda(
                x_c.as_ref().map_or(x, OwnedDeviceView::view),
                threshold,
                value,
            )?;
            cast_cuda_out(ctx, out_f32, x.shape, orig_dtype)
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let x_c = maybe_cast_rocm(ctx, x, DType::F32)?;
            let out_f32 = ctx.run_threshold_fwd_rocm(
                x_c.as_ref().map_or(x, OwnedDeviceView::view),
                threshold,
                value,
            )?;
            cast_rocm_out(ctx, out_f32, x.shape, orig_dtype)
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm `threshold` backward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_threshold_bwd(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    threshold: f32,
) -> FireResult<StorageBuffer> {
    let orig_dtype = x.dtype;
    match x.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let go_c = maybe_cast_cuda(ctx, grad_out, DType::F32)?;
            let x_c = maybe_cast_cuda(ctx, x, DType::F32)?;
            let gi_f32 = ctx.run_threshold_bwd_cuda(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                x_c.as_ref().map_or(x, OwnedDeviceView::view),
                threshold,
            )?;
            cast_cuda_out(ctx, gi_f32, x.shape, orig_dtype)
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let go_c = maybe_cast_rocm(ctx, grad_out, DType::F32)?;
            let x_c = maybe_cast_rocm(ctx, x, DType::F32)?;
            let gi_f32 = ctx.run_threshold_bwd_rocm(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                x_c.as_ref().map_or(x, OwnedDeviceView::view),
                threshold,
            )?;
            cast_rocm_out(ctx, gi_f32, x.shape, orig_dtype)
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm `rrelu` forward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_rrelu_fwd(
    x: TensorView<'_>,
    noise: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    let orig_dtype = x.dtype;
    match x.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let x_c = maybe_cast_cuda(ctx, x, DType::F32)?;
            let n_c = maybe_cast_cuda(ctx, noise, DType::F32)?;
            // Pass `training = true` and `lower < upper` with `provided_noise = Some(noise)` so
            // the kernel always uses `noise[i]` for `x[i] <= 0.0` (matching `rrelu(x, noise)`).
            let (out_f32, _noise_out) = ctx.run_rrelu_fwd_cuda(
                x_c.as_ref().map_or(x, OwnedDeviceView::view),
                0.0,
                1.0,
                true,
                0,
                Some(n_c.as_ref().map_or(noise, OwnedDeviceView::view)),
            )?;
            cast_cuda_out(ctx, out_f32, x.shape, orig_dtype)
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let x_c = maybe_cast_rocm(ctx, x, DType::F32)?;
            let n_c = maybe_cast_rocm(ctx, noise, DType::F32)?;
            let (out_f32, _noise_out) = ctx.run_rrelu_fwd_rocm(
                x_c.as_ref().map_or(x, OwnedDeviceView::view),
                0.0,
                1.0,
                true,
                0,
                Some(n_c.as_ref().map_or(noise, OwnedDeviceView::view)),
            )?;
            cast_rocm_out(ctx, out_f32, x.shape, orig_dtype)
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm `rrelu` backward dispatcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_rocm_rrelu_bwd(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    noise: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    let orig_dtype = x.dtype;
    match x.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let go_c = maybe_cast_cuda(ctx, grad_out, DType::F32)?;
            let x_c = maybe_cast_cuda(ctx, x, DType::F32)?;
            let n_c = maybe_cast_cuda(ctx, noise, DType::F32)?;
            let gi_f32 = ctx.run_rrelu_bwd_cuda(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                x_c.as_ref().map_or(x, OwnedDeviceView::view),
                Some(n_c.as_ref().map_or(noise, OwnedDeviceView::view)),
                0.0,
                1.0,
            )?;
            cast_cuda_out(ctx, gi_f32, x.shape, orig_dtype)
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let go_c = maybe_cast_rocm(ctx, grad_out, DType::F32)?;
            let x_c = maybe_cast_rocm(ctx, x, DType::F32)?;
            let n_c = maybe_cast_rocm(ctx, noise, DType::F32)?;
            let gi_f32 = ctx.run_rrelu_bwd_rocm(
                go_c.as_ref().map_or(grad_out, OwnedDeviceView::view),
                x_c.as_ref().map_or(x, OwnedDeviceView::view),
                Some(n_c.as_ref().map_or(noise, OwnedDeviceView::view)),
                0.0,
                1.0,
            )?;
            cast_rocm_out(ctx, gi_f32, x.shape, orig_dtype)
        }),
        other => Err(unsupported_device_err(other)),
    }
}

// ============================================================================
// 6. BSR SpMM & Sampled AddMM (CSR)
// ============================================================================

/// Native CUDA/ROCm Block Sparse Row SpMM dispatcher (`cpu_fallback_ops == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cuda_rocm_bsr_spmm(
    crow: TensorView<'_>,
    col: TensorView<'_>,
    vals: TensorView<'_>,
    dense: TensorView<'_>,
    m_blocks: usize,
    block_r: usize,
    _block_c: usize,
    _n_cols: usize,
) -> FireResult<StorageBuffer> {
    let orig_dtype = vals.dtype;
    let m = m_blocks
        .checked_mul(block_r)
        .ok_or_else(|| FireError::OutOfBounds("bsr_spmm: m_blocks * block_r overflow".into()))?;
    let k = *dense.shape.dims().first().ok_or_else(|| {
        FireError::ShapeMismatch(format!(
            "bsr_spmm: expected 2D dense [K, N], got {}",
            dense.shape
        ))
    })?;
    let idx_dtype = if crow.dtype == col.dtype {
        crow.dtype
    } else {
        DType::I64
    };

    match vals.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let crow_c = maybe_cast_cuda(ctx, crow, idx_dtype)?;
            let col_c = maybe_cast_cuda(ctx, col, idx_dtype)?;
            let val_c = maybe_cast_cuda(ctx, vals, DType::F32)?;
            let d_c = maybe_cast_cuda(ctx, dense, DType::F32)?;
            let (out_shape, out_f32) = ctx.run_bsr_spmm_cuda(
                crow_c.as_ref().map_or(crow, OwnedDeviceView::view),
                col_c.as_ref().map_or(col, OwnedDeviceView::view),
                val_c.as_ref().map_or(vals, OwnedDeviceView::view),
                d_c.as_ref().map_or(dense, OwnedDeviceView::view),
                m,
                k,
            )?;
            cast_cuda_out(ctx, out_f32, &out_shape, orig_dtype)
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let crow_c = maybe_cast_rocm(ctx, crow, idx_dtype)?;
            let col_c = maybe_cast_rocm(ctx, col, idx_dtype)?;
            let val_c = maybe_cast_rocm(ctx, vals, DType::F32)?;
            let d_c = maybe_cast_rocm(ctx, dense, DType::F32)?;
            let (out_shape, out_f32) = ctx.run_bsr_spmm_rocm(
                crow_c.as_ref().map_or(crow, OwnedDeviceView::view),
                col_c.as_ref().map_or(col, OwnedDeviceView::view),
                val_c.as_ref().map_or(vals, OwnedDeviceView::view),
                d_c.as_ref().map_or(dense, OwnedDeviceView::view),
                m,
                k,
            )?;
            cast_rocm_out(ctx, out_f32, &out_shape, orig_dtype)
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Native CUDA/ROCm CSR `sampled_addmm` (`beta * vals + alpha * (mat1 @ mat2)[csr]`) dispatcher
/// (`cpu_fallback_ops == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cuda_rocm_sampled_addmm_csr(
    crow: TensorView<'_>,
    col: TensorView<'_>,
    vals: TensorView<'_>,
    mat1: TensorView<'_>,
    mat2: TensorView<'_>,
    _m: usize,
    _k: usize,
    _n: usize,
    beta: f32,
    alpha: f32,
) -> FireResult<StorageBuffer> {
    let orig_dtype = vals.dtype;
    let idx_dtype = if crow.dtype == col.dtype {
        crow.dtype
    } else {
        DType::I64
    };

    match vals.device() {
        Device::Cuda(ord) => run_cuda_wave14(ord, |ctx| {
            let crow_c = maybe_cast_cuda(ctx, crow, idx_dtype)?;
            let col_c = maybe_cast_cuda(ctx, col, idx_dtype)?;
            let val_c = maybe_cast_cuda(ctx, vals, DType::F32)?;
            let m1_c = maybe_cast_cuda(ctx, mat1, DType::F32)?;
            let m2_c = maybe_cast_cuda(ctx, mat2, DType::F32)?;
            // Note: `run_sampled_addmm_csr_cuda` takes `(alpha, beta)` while `dispatch_wave14`
            // passes `(beta, alpha)` (PyTorch `torch.sparse.sampled_addmm` order).
            let out_f32 = ctx.run_sampled_addmm_csr_cuda(
                crow_c.as_ref().map_or(crow, OwnedDeviceView::view),
                col_c.as_ref().map_or(col, OwnedDeviceView::view),
                val_c.as_ref().map_or(vals, OwnedDeviceView::view),
                m1_c.as_ref().map_or(mat1, OwnedDeviceView::view),
                m2_c.as_ref().map_or(mat2, OwnedDeviceView::view),
                alpha,
                beta,
            )?;
            cast_cuda_out(ctx, out_f32, vals.shape, orig_dtype)
        }),
        Device::Rocm(ord) => run_rocm_wave14(ord, |ctx| {
            let crow_c = maybe_cast_rocm(ctx, crow, idx_dtype)?;
            let col_c = maybe_cast_rocm(ctx, col, idx_dtype)?;
            let val_c = maybe_cast_rocm(ctx, vals, DType::F32)?;
            let m1_c = maybe_cast_rocm(ctx, mat1, DType::F32)?;
            let m2_c = maybe_cast_rocm(ctx, mat2, DType::F32)?;
            let out_f32 = ctx.run_sampled_addmm_csr_rocm(
                crow_c.as_ref().map_or(crow, OwnedDeviceView::view),
                col_c.as_ref().map_or(col, OwnedDeviceView::view),
                val_c.as_ref().map_or(vals, OwnedDeviceView::view),
                m1_c.as_ref().map_or(mat1, OwnedDeviceView::view),
                m2_c.as_ref().map_or(mat2, OwnedDeviceView::view),
                alpha,
                beta,
            )?;
            cast_rocm_out(ctx, out_f32, vals.shape, orig_dtype)
        }),
        other => Err(unsupported_device_err(other)),
    }
}
