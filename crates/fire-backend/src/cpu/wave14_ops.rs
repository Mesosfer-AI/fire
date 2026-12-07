#![forbid(unsafe_code)]
//! Wave 14 Group 35B CPU compute kernels:
//! - `FlexAttention` forward & backward (all 8 `FlexScoreModKind` variants, GQA, optional block/dense mask,
//!   exact softcap `sech^2` derivative, broadcast bias gradient reduction, NaN-free all-masked rows)
//! - `channels_last_permute` and `as_strided_scatter`
//! - `conv_tbc` forward & backward (PyTorch 2.14.1 `ConvolutionTBC.cpp` semantics)
//! - `fractional_max_pool2d` & `fractional_max_pool3d` forward & backward (exact PyTorch `generate_intervals`)
//! - `threshold` & `rrelu` forward & backward
//! - `bsr_spmm`, `sampled_addmm_csr`, & `semi_structured_2_4_mm`
//!
//! Supports `F32`, `F64`, `F16`, `BF16` (plus arbitrary dtypes for structural byte-copy ops),
//! non-contiguous strided views, unaligned external buffers, and zero `unsafe` code.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{
    ensure_float_dtype, read_f64_at, read_i32_at, require_cpu_buf, try_as_f32_slice, write_f64_at,
};
use crate::TensorView;

// ============================================================================
// Score-Mod Code Constants (matching `dispatch_wave14::FlexScoreModKind`)
// ============================================================================

#[allow(dead_code)]
pub(crate) const SCORE_MOD_NOOP: u8 = 0;
pub(crate) const SCORE_MOD_CAUSAL: u8 = 1;
pub(crate) const SCORE_MOD_SLIDING_WINDOW: u8 = 2;
pub(crate) const SCORE_MOD_ALIBI: u8 = 3;
pub(crate) const SCORE_MOD_SOFTCAP: u8 = 4;
pub(crate) const SCORE_MOD_SOFTCAP_CAUSAL: u8 = 5;
pub(crate) const SCORE_MOD_DOCUMENT_MASK: u8 = 6;
pub(crate) const SCORE_MOD_BIAS_TENSOR: u8 = 7;

// ============================================================================
// Low-Level Safe Typed Element Readers / Writers
// ============================================================================

#[inline]
fn validate_view_strides(view: &TensorView<'_>, op: &str) -> FireResult<()> {
    if view.strides.as_slice().len() != view.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: stride rank {} does not match shape rank {}",
            view.strides.as_slice().len(),
            view.shape.rank()
        )));
    }
    Ok(())
}

#[inline]
fn checked_mul_all(dims: &[usize], label: &str) -> FireResult<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| FireError::OutOfBounds(format!("{label}: size overflow for dims {dims:?}")))
}

#[inline]
fn checked_byte_len(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))
}

#[inline]
fn read_indexed_f64(
    f32_slice: Option<&[f32]>,
    bytes: &[u8],
    dtype: DType,
    idx: usize,
) -> FireResult<f64> {
    if let Some(s) = f32_slice {
        s.get(idx).copied().map(f64::from).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "wave14 index {idx} out of bounds for length {}",
                s.len()
            ))
        })
    } else {
        read_f64_at(bytes, dtype, idx)
    }
}

#[inline]
fn read_view_flat_f64(
    view: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    flat: usize,
) -> FireResult<f64> {
    let idx = if view.is_contiguous() {
        view.offset + flat
    } else {
        view.strides.offset_for_flat(view.shape, view.offset, flat)
    };
    read_indexed_f64(f32_slice, bytes, view.dtype, idx)
}

#[inline]
fn read_i64_at(bytes: &[u8], elem_idx: usize) -> FireResult<i64> {
    let start = elem_idx
        .checked_mul(8)
        .ok_or_else(|| FireError::OutOfBounds(format!("i64 index {elem_idx} overflows offset")))?;
    let end = start
        .checked_add(8)
        .ok_or_else(|| FireError::OutOfBounds(format!("i64 index {elem_idx} overflows end")))?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "i64 element index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    Ok(i64::from_le_bytes([
        bytes[start],
        bytes[start + 1],
        bytes[start + 2],
        bytes[start + 3],
        bytes[start + 4],
        bytes[start + 5],
        bytes[start + 6],
        bytes[start + 7],
    ]))
}

#[inline]
fn read_index_i64(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<i64> {
    match dtype {
        DType::I32 => read_i32_at(bytes, elem_idx).map(i64::from),
        DType::I64 => read_i64_at(bytes, elem_idx),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected I32 or I64 index dtype, got {other}"
        ))),
    }
}

#[inline]
fn read_bool_at(bytes: &[u8], elem_idx: usize) -> FireResult<bool> {
    bytes.get(elem_idx).copied().map(|b| b != 0).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "bool index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })
}

fn f64_vec_to_cpu_buf(
    pool: &Arc<CpuSlabPool>,
    dtype: DType,
    vals: &[f64],
) -> FireResult<PooledCpuBuffer> {
    let out_bytes = checked_byte_len(vals.len(), dtype, "wave14_write")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if vals.is_empty() {
        return Ok(out);
    }
    if dtype == DType::F32 {
        let dst = out.as_f32_mut_slice();
        for (o, &v) in dst.iter_mut().zip(vals) {
            *o = v as f32;
        }
        return Ok(out);
    }
    let out_raw = out.as_mut_slice();
    for (idx, &v) in vals.iter().enumerate() {
        write_f64_at(out_raw, dtype, idx, v)?;
    }
    Ok(out)
}

fn i64_vec_to_cpu_buf(pool: &Arc<CpuSlabPool>, vals: &[i64]) -> FireResult<PooledCpuBuffer> {
    let out_bytes = checked_byte_len(vals.len(), DType::I64, "wave14_write_i64")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    for (idx, &v) in vals.iter().enumerate() {
        let start = idx * 8;
        dst[start..start + 8].copy_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn materialize_f64(view: &TensorView<'_>) -> FireResult<Vec<f64>> {
    let buf = require_cpu_buf(view)?;
    let bytes = buf.as_slice();
    let f32_s = try_as_f32_slice(buf, view.dtype);
    let numel = view.shape.numel();
    let mut out = Vec::with_capacity(numel);
    for flat in 0..numel {
        out.push(read_view_flat_f64(view, bytes, f32_s, flat)?);
    }
    Ok(out)
}

fn materialize_i64(view: &TensorView<'_>) -> FireResult<Vec<i64>> {
    let buf = require_cpu_buf(view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.numel();
    let mut out = Vec::with_capacity(numel);
    for flat in 0..numel {
        let idx = if view.is_contiguous() {
            view.offset + flat
        } else {
            view.strides.offset_for_flat(view.shape, view.offset, flat)
        };
        out.push(read_index_i64(bytes, view.dtype, idx)?);
    }
    Ok(out)
}

// ============================================================================
// 1. FlexAttention Forward & Backward
// ============================================================================

/// Validated shape & layout metadata for FlexAttention forward/backward.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlexAttnLayout {
    pub batch: usize,
    pub hq: usize,
    pub hkv: usize,
    pub tq: usize,
    pub tk: usize,
    pub d: usize,
    pub dv: usize,
    pub lse_dtype: DType,
}

#[derive(Debug, Clone, Copy)]
struct Broadcast4d {
    strides: [usize; 4],
    offset: usize,
    /// Strides into a dense contiguous output matching the original bias shape (for backward).
    dense_strides: [usize; 4],
}

impl Broadcast4d {
    fn from_view(view: &TensorView<'_>, target: [usize; 4], label: &str) -> FireResult<Self> {
        let rank = view.shape.rank();
        if rank > 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{label}: expected rank <= 4 broadcastable to {target:?}, got {}",
                view.shape
            )));
        }
        validate_view_strides(view, label)?;
        let src_dims = view.shape.dims();
        let src_strides = view.strides.as_slice();
        let pad = 4 - rank;
        let mut strides = [0usize; 4];
        let mut dense_strides = [0usize; 4];

        // Compute dense C-contiguous strides for the original shape.
        let mut orig_dense = [1usize; 4];
        let mut acc = 1usize;
        for ax in (0..rank).rev() {
            orig_dense[pad + ax] = acc;
            acc = acc.saturating_mul(src_dims[ax].max(1));
        }

        for ax in 0..4 {
            if ax < pad {
                strides[ax] = 0;
                dense_strides[ax] = 0;
            } else {
                let d_val = src_dims[ax - pad];
                if d_val != target[ax] && d_val != 1 {
                    return Err(FireError::ShapeMismatch(format!(
                        "{label}: dim {ax} size {d_val} is not broadcastable to {} (shape {} -> {target:?})",
                        target[ax], view.shape
                    )));
                }
                if d_val == 1 {
                    strides[ax] = 0;
                    dense_strides[ax] = 0;
                } else {
                    strides[ax] = src_strides[ax - pad];
                    dense_strides[ax] = orig_dense[ax];
                }
            }
        }

        Ok(Self {
            strides,
            offset: view.offset,
            dense_strides,
        })
    }

    #[inline]
    fn src_index(&self, b: usize, h: usize, qi: usize, kj: usize) -> usize {
        self.offset
            + b * self.strides[0]
            + h * self.strides[1]
            + qi * self.strides[2]
            + kj * self.strides[3]
    }

    #[inline]
    fn dense_index(&self, b: usize, h: usize, qi: usize, kj: usize) -> usize {
        b * self.dense_strides[0]
            + h * self.dense_strides[1]
            + qi * self.dense_strides[2]
            + kj * self.dense_strides[3]
    }
}

#[derive(Debug, Clone, Copy)]
struct BlockMaskLayout {
    bm: usize,
    hm: usize,
    qm: usize,
    kvm: usize,
    bq: usize,
    bkv: usize,
    strides: [usize; 4],
    offset: usize,
}

impl BlockMaskLayout {
    fn from_view(
        view: &TensorView<'_>,
        batch: usize,
        hq: usize,
        tq: usize,
        tk: usize,
    ) -> FireResult<Self> {
        if view.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "flex_attention: block_mask must have Bool dtype, got {}",
                view.dtype
            )));
        }
        validate_view_strides(view, "flex_attention")?;
        let dims = view.shape.dims();
        let st = view.strides.as_slice();
        let (bm, hm, qm, kvm, strides) = match dims.len() {
            2 => (1, 1, dims[0], dims[1], [0, 0, st[0], st[1]]),
            3 => (1, dims[0], dims[1], dims[2], [0, st[0], st[1], st[2]]),
            4 => (
                dims[0],
                dims[1],
                dims[2],
                dims[3],
                [st[0], st[1], st[2], st[3]],
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "flex_attention: block_mask expects 2D..4D Bool tensor, got {}",
                    view.shape
                )));
            }
        };
        if bm != 1 && bm != batch {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention: block_mask batch {bm} incompatible with B={batch}"
            )));
        }
        if hm != 1 && hm != hq {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention: block_mask heads {hm} incompatible with Hq={hq}"
            )));
        }
        if (tq > 0 && (qm == 0 || qm > tq)) || (tq == 0 && qm != 0) {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention: block_mask query dim {qm} invalid for sequence length Tq={tq}"
            )));
        }
        if (tk > 0 && (kvm == 0 || kvm > tk)) || (tk == 0 && kvm != 0) {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention: block_mask key dim {kvm} invalid for sequence length Tk={tk}"
            )));
        }
        let bq = if qm == 0 || qm == tq {
            1
        } else {
            tq.div_ceil(qm)
        };
        let bkv = if kvm == 0 || kvm == tk {
            1
        } else {
            tk.div_ceil(kvm)
        };
        if tq.div_ceil(bq) != qm || tk.div_ceil(bkv) != kvm {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention: block_mask block dims ({qm}, {kvm}) incompatible with sequence lengths ({tq}, {tk}) for inferred block_size=({bq}, {bkv})"
            )));
        }
        Ok(Self {
            bm,
            hm,
            qm,
            kvm,
            bq,
            bkv,
            strides,
            offset: view.offset,
        })
    }

    #[inline]
    fn is_active(
        &self,
        bytes: &[u8],
        b: usize,
        h: usize,
        qi: usize,
        kj: usize,
    ) -> FireResult<bool> {
        let bi = if self.bm == 1 { 0 } else { b };
        let hi = if self.hm == 1 { 0 } else { h };
        let qb = if self.qm == 0 {
            0
        } else {
            (qi / self.bq).min(self.qm - 1)
        };
        let kvb = if self.kvm == 0 {
            0
        } else {
            (kj / self.bkv).min(self.kvm - 1)
        };
        let idx = self.offset
            + bi * self.strides[0]
            + hi * self.strides[1]
            + qb * self.strides[2]
            + kvb * self.strides[3];
        read_bool_at(bytes, idx)
    }
}

#[derive(Debug, Clone, Copy)]
struct DocIdsLayout {
    b_dim: usize,
    strides: [usize; 2],
    offset: usize,
    dtype: DType,
}

impl DocIdsLayout {
    fn from_view(view: &TensorView<'_>, batch: usize, tq: usize, tk: usize) -> FireResult<Self> {
        if !matches!(view.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "flex_attention: doc_ids must be I32 or I64, got {}",
                view.dtype
            )));
        }
        validate_view_strides(view, "flex_attention")?;
        let dims = view.shape.dims();
        let st = view.strides.as_slice();
        let (b_dim, t_dim, strides) = match dims.len() {
            1 => (1, dims[0], [0, st[0]]),
            2 => (dims[0], dims[1], [st[0], st[1]]),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "flex_attention: doc_ids expects 1D [T] or 2D [B, T], got {}",
                    view.shape
                )));
            }
        };
        if b_dim != 1 && b_dim != batch {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention: doc_ids batch {b_dim} incompatible with B={batch}"
            )));
        }
        let req_t = tq.max(tk);
        if t_dim < req_t {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention: doc_ids length {t_dim} is smaller than max(Tq={tq}, Tk={tk})"
            )));
        }
        Ok(Self {
            b_dim,
            strides,
            offset: view.offset,
            dtype: view.dtype,
        })
    }

    #[inline]
    fn get(&self, bytes: &[u8], b: usize, pos: usize) -> FireResult<i64> {
        let bi = if self.b_dim == 1 { 0 } else { b };
        let idx = self.offset + bi * self.strides[0] + pos * self.strides[1];
        read_index_i64(bytes, self.dtype, idx)
    }
}

#[derive(Debug, Clone, Copy)]
struct SlopesLayout {
    b_dim: usize,
    h_dim: usize,
    strides: [usize; 2],
    offset: usize,
    dtype: DType,
}

impl SlopesLayout {
    fn from_view(view: &TensorView<'_>, batch: usize, hq: usize) -> FireResult<Self> {
        ensure_float_dtype(view.dtype, "flex_attention slopes")?;
        validate_view_strides(view, "flex_attention")?;
        let dims = view.shape.dims();
        let st = view.strides.as_slice();
        let (b_dim, h_dim, strides) = match dims.len() {
            1 => (1, dims[0], [0, st[0]]),
            2 => (dims[0], dims[1], [st[0], st[1]]),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "flex_attention: slopes expects 1D [Hq] or 2D [B, Hq], got {}",
                    view.shape
                )));
            }
        };
        if b_dim != 1 && b_dim != batch {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention: slopes batch {b_dim} incompatible with B={batch}"
            )));
        }
        if h_dim != 1 && h_dim != hq {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention: slopes head count {h_dim} incompatible with Hq={hq}"
            )));
        }
        Ok(Self {
            b_dim,
            h_dim,
            strides,
            offset: view.offset,
            dtype: view.dtype,
        })
    }

    #[inline]
    fn get(&self, f32_s: Option<&[f32]>, bytes: &[u8], b: usize, h: usize) -> FireResult<f64> {
        let bi = if self.b_dim == 1 { 0 } else { b };
        let hi = if self.h_dim == 1 { 0 } else { h };
        let idx = self.offset + bi * self.strides[0] + hi * self.strides[1];
        read_indexed_f64(f32_s, bytes, self.dtype, idx)
    }
}

#[inline]
fn default_alibi_slope(q_h: usize, hq: usize) -> f64 {
    2.0_f64.powf(-8.0 * ((q_h + 1) as f64) / (hq.max(1) as f64))
}

#[inline]
fn validate_score_mod_params(
    score_mod_code: u8,
    scale: f32,
    softcap: f32,
    window: i32,
    has_bias: bool,
    has_doc_ids: bool,
) -> FireResult<()> {
    if score_mod_code > SCORE_MOD_BIAS_TENSOR {
        return Err(FireError::InvalidArgument(format!(
            "flex_attention: unknown score_mod_code {score_mod_code} (expected 0..=7)"
        )));
    }
    if !scale.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "flex_attention: scale must be finite, got {scale}"
        )));
    }
    if matches!(score_mod_code, SCORE_MOD_SOFTCAP | SCORE_MOD_SOFTCAP_CAUSAL)
        && (!softcap.is_finite() || softcap <= 0.0)
    {
        return Err(FireError::InvalidArgument(format!(
            "flex_attention: Softcap requires finite softcap > 0, got {softcap}"
        )));
    }
    if score_mod_code == SCORE_MOD_SLIDING_WINDOW && window <= 0 {
        return Err(FireError::InvalidArgument(format!(
            "flex_attention: SlidingWindow requires window > 0, got {window}"
        )));
    }
    if score_mod_code == SCORE_MOD_DOCUMENT_MASK && !has_doc_ids {
        return Err(FireError::InvalidArgument(
            "flex_attention: DocumentMask score_mod requires doc_ids tensor".into(),
        ));
    }
    if score_mod_code == SCORE_MOD_BIAS_TENSOR && !has_bias {
        return Err(FireError::InvalidArgument(
            "flex_attention: BiasTensor score_mod requires bias tensor".into(),
        ));
    }
    Ok(())
}

/// Validates FlexAttention forward inputs and returns `(batch, hq, hkv, tq, tk, d, dv, lse_dtype)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_flex_attention_fwd(
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    block_mask: Option<&TensorView<'_>>,
    doc_ids: Option<&TensorView<'_>>,
    slopes: Option<&TensorView<'_>>,
    score_mod_code: u8,
    scale: f32,
    softcap: f32,
    window: i32,
) -> FireResult<FlexAttnLayout> {
    ensure_float_dtype(q.dtype, "flex_attention")?;
    if q.dtype != k.dtype || q.dtype != v.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "flex_attention dtype mismatch: q={}, k={}, v={}",
            q.dtype, k.dtype, v.dtype
        )));
    }
    validate_view_strides(q, "flex_attention")?;
    validate_view_strides(k, "flex_attention")?;
    validate_view_strides(v, "flex_attention")?;
    if q.shape.rank() != 4 || k.shape.rank() != 4 || v.shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention expects 4D [B, H, T, D] tensors, got q={}, k={}, v={}",
            q.shape, k.shape, v.shape
        )));
    }
    let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
    let (batch, hq, tq, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (kb, hkv, tk, kd_dim) = (kd[0], kd[1], kd[2], kd[3]);
    let (vb, vhkv, vtk, dv) = (vd[0], vd[1], vd[2], vd[3]);
    if batch != kb || batch != vb || hkv != vhkv || tk != vtk || d != kd_dim {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention incompatible q/k/v shapes: q={}, k={}, v={}",
            q.shape, k.shape, v.shape
        )));
    }
    if hkv == 0 || !hq.is_multiple_of(hkv) {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention requires Hkv > 0 and Hq ({hq}) divisible by Hkv ({hkv})"
        )));
    }
    if d == 0 {
        return Err(FireError::InvalidArgument(
            "flex_attention head dimension D cannot be 0".into(),
        ));
    }

    validate_score_mod_params(
        score_mod_code,
        scale,
        softcap,
        window,
        bias.is_some(),
        doc_ids.is_some(),
    )?;

    if let Some(bv) = bias {
        if bv.dtype != q.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "flex_attention: bias dtype {} must match q dtype {}",
                bv.dtype, q.dtype
            )));
        }
        let _ = Broadcast4d::from_view(bv, [batch, hq, tq, tk], "flex_attention bias")?;
    }
    if let Some(mv) = block_mask {
        let _ = BlockMaskLayout::from_view(mv, batch, hq, tq, tk)?;
    }
    if let Some(dv_ids) = doc_ids {
        let _ = DocIdsLayout::from_view(dv_ids, batch, tq, tk)?;
    }
    if let Some(sv) = slopes {
        let _ = SlopesLayout::from_view(sv, batch, hq)?;
    }

    let _ = checked_mul_all(&[batch, hq, tq, dv], "flex_attention output")?;
    let lse_dtype = if q.dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    Ok(FlexAttnLayout {
        batch,
        hq,
        hkv,
        tq,
        tk,
        d,
        dv,
        lse_dtype,
    })
}

/// Validates FlexAttention backward inputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_flex_attention_bwd(
    grad_out: &TensorView<'_>,
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
    out: &TensorView<'_>,
    lse: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    block_mask: Option<&TensorView<'_>>,
    doc_ids: Option<&TensorView<'_>>,
    slopes: Option<&TensorView<'_>>,
    score_mod_code: u8,
    scale: f32,
    softcap: f32,
    window: i32,
) -> FireResult<FlexAttnLayout> {
    let layout = validate_flex_attention_fwd(
        q,
        k,
        v,
        bias,
        block_mask,
        doc_ids,
        slopes,
        score_mod_code,
        scale,
        softcap,
        window,
    )?;
    validate_view_strides(grad_out, "flex_attention_bwd")?;
    validate_view_strides(out, "flex_attention_bwd")?;
    validate_view_strides(lse, "flex_attention_bwd")?;
    if grad_out.dtype != q.dtype || out.dtype != q.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "flex_attention_bwd dtype mismatch: q={}, grad_out={}, out={}",
            q.dtype, grad_out.dtype, out.dtype
        )));
    }
    if !matches!(lse.dtype, DType::F32 | DType::F64) {
        return Err(FireError::DTypeMismatch(format!(
            "flex_attention_bwd lse must be F32 or F64, got {}",
            lse.dtype
        )));
    }
    let exp_out = Shape::new(&[layout.batch, layout.hq, layout.tq, layout.dv]);
    let exp_lse = Shape::new(&[layout.batch, layout.hq, layout.tq]);
    if grad_out.shape != &exp_out || out.shape != &exp_out || lse.shape != &exp_lse {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention_bwd shape mismatch: grad_out={}, out={}, lse={} (expected {exp_out} and {exp_lse})",
            grad_out.shape, out.shape, lse.shape
        )));
    }
    Ok(layout)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn flex_is_pair_active(
    score_mod_code: u8,
    window: i32,
    qi: usize,
    kj: usize,
    bi: usize,
    q_h: usize,
    block_mask: Option<(&BlockMaskLayout, &[u8])>,
    doc_ids: Option<(&DocIdsLayout, &[u8])>,
) -> FireResult<bool> {
    match score_mod_code {
        SCORE_MOD_CAUSAL | SCORE_MOD_SOFTCAP_CAUSAL => {
            if kj > qi {
                return Ok(false);
            }
        }
        SCORE_MOD_SLIDING_WINDOW => {
            if kj > qi || (qi - kj) >= (window as usize) {
                return Ok(false);
            }
        }
        SCORE_MOD_DOCUMENT_MASK => {
            if let Some((dl, dbytes)) = doc_ids {
                if dl.get(dbytes, bi, qi)? != dl.get(dbytes, bi, kj)? {
                    return Ok(false);
                }
            }
        }
        _ => {}
    }
    if let Some((ml, mbytes)) = block_mask {
        if !ml.is_active(mbytes, bi, q_h, qi, kj)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Applies the forward score modification to `raw_s = dot(q, k) * scale`, returning
/// `(modified_score, d_score_d_raw_s)`.
#[inline]
fn apply_score_mod(
    raw_s: f64,
    score_mod_code: u8,
    cap: f64,
    slope: f64,
    bias_val: f64,
    qi: usize,
    kj: usize,
) -> (f64, f64) {
    let (base, deriv) = match score_mod_code {
        SCORE_MOD_ALIBI => {
            let delta = (kj as isize - qi as isize) as f64;
            (raw_s + slope * delta, 1.0)
        }
        SCORE_MOD_SOFTCAP | SCORE_MOD_SOFTCAP_CAUSAL => {
            let t = (raw_s / cap).tanh();
            (cap * t, 1.0 - t * t)
        }
        _ => (raw_s, 1.0),
    };
    (base + bias_val, deriv)
}

/// CPU FlexAttention forward pass returning `(out [B, Hq, Tq, Dv], lse [B, Hq, Tq])`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_flex_attention_fwd(
    pool: &Arc<CpuSlabPool>,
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
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let layout = validate_flex_attention_fwd(
        &q,
        &k,
        &v,
        bias.as_ref(),
        block_mask.as_ref(),
        doc_ids.as_ref(),
        slopes.as_ref(),
        score_mod_code,
        scale,
        softcap,
        window,
    )?;

    let q_buf = require_cpu_buf(&q)?;
    let k_buf = require_cpu_buf(&k)?;
    let v_buf = require_cpu_buf(&v)?;

    let out_numel = layout.batch * layout.hq * layout.tq * layout.dv;
    let lse_numel = layout.batch * layout.hq * layout.tq;
    let mut out = pool.alloc_zeroed(checked_byte_len(out_numel, q.dtype, "flex_attention")?)?;
    let mut lse = pool.alloc_zeroed(checked_byte_len(
        lse_numel,
        layout.lse_dtype,
        "flex_attention_lse",
    )?)?;
    if lse_numel == 0 {
        return Ok((out, lse));
    }
    if layout.tk == 0 || layout.dv == 0 {
        if layout.lse_dtype == DType::F32 {
            lse.as_f32_mut_slice().fill(f32::NEG_INFINITY);
        } else {
            let lse_bytes = lse.as_mut_slice();
            for idx in 0..lse_numel {
                write_f64_at(lse_bytes, layout.lse_dtype, idx, f64::NEG_INFINITY)?;
            }
        }
        return Ok((out, lse));
    }

    let bias_info = match &bias {
        Some(bv) => {
            let bl = Broadcast4d::from_view(
                bv,
                [layout.batch, layout.hq, layout.tq, layout.tk],
                "flex_attention bias",
            )?;
            let bb = require_cpu_buf(bv)?;
            Some((bl, bb.as_slice(), try_as_f32_slice(bb, bv.dtype), bv.dtype))
        }
        None => None,
    };
    let mask_info = match &block_mask {
        Some(mv) => {
            let ml = BlockMaskLayout::from_view(mv, layout.batch, layout.hq, layout.tq, layout.tk)?;
            let mb = require_cpu_buf(mv)?;
            Some((ml, mb.as_slice()))
        }
        None => None,
    };
    let doc_info = match &doc_ids {
        Some(dv_ids) => {
            let dl = DocIdsLayout::from_view(dv_ids, layout.batch, layout.tq, layout.tk)?;
            let db = require_cpu_buf(dv_ids)?;
            Some((dl, db.as_slice()))
        }
        None => None,
    };
    let slopes_info = match &slopes {
        Some(sv) => {
            let sl = SlopesLayout::from_view(sv, layout.batch, layout.hq)?;
            let sb = require_cpu_buf(sv)?;
            Some((sl, sb.as_slice(), try_as_f32_slice(sb, sv.dtype)))
        }
        None => None,
    };

    let qs = q.strides.as_slice();
    let ks = k.strides.as_slice();
    let vs = v.strides.as_slice();
    let q_f32 = try_as_f32_slice(q_buf, q.dtype);
    let k_f32 = try_as_f32_slice(k_buf, k.dtype);
    let v_f32 = try_as_f32_slice(v_buf, v.dtype);

    let scale64 = f64::from(scale);
    let cap64 = f64::from(softcap);
    let group_size = layout.hq / layout.hkv;

    let mut q_row = vec![0.0f64; layout.d];
    let mut acc = vec![0.0f64; layout.dv];
    let mut active_scores: Vec<(usize, f64)> = Vec::with_capacity(layout.tk);

    for bi in 0..layout.batch {
        for q_h in 0..layout.hq {
            let kv_h = q_h / group_size;
            let q_bh = q.offset + bi * qs[0] + q_h * qs[1];
            let k_bh = k.offset + bi * ks[0] + kv_h * ks[1];
            let v_bh = v.offset + bi * vs[0] + kv_h * vs[1];
            let lse_bh = (bi * layout.hq + q_h) * layout.tq;
            let out_bh = lse_bh * layout.dv;

            let slope = if score_mod_code == SCORE_MOD_ALIBI {
                match slopes_info {
                    Some((sl, sb, sf32)) => sl.get(sf32, sb, bi, q_h)?,
                    None => default_alibi_slope(q_h, layout.hq),
                }
            } else {
                0.0
            };

            for qi in 0..layout.tq {
                let q_base = q_bh + qi * qs[2];
                for (m, qv) in q_row.iter_mut().enumerate() {
                    *qv = read_indexed_f64(q_f32, q_buf.as_slice(), q.dtype, q_base + m * qs[3])?;
                }

                active_scores.clear();
                let mut row_max = f64::NEG_INFINITY;

                for kj in 0..layout.tk {
                    let mask_ref = mask_info.as_ref().map(|(ml, mb)| (ml, *mb));
                    let doc_ref = doc_info.as_ref().map(|(dl, db)| (dl, *db));
                    if !flex_is_pair_active(
                        score_mod_code,
                        window,
                        qi,
                        kj,
                        bi,
                        q_h,
                        mask_ref,
                        doc_ref,
                    )? {
                        continue;
                    }
                    let k_base = k_bh + kj * ks[2];
                    let mut dot = 0.0f64;
                    for (m, &qv) in q_row.iter().enumerate() {
                        let kv =
                            read_indexed_f64(k_f32, k_buf.as_slice(), k.dtype, k_base + m * ks[3])?;
                        dot += qv * kv;
                    }
                    let bias_val = match bias_info {
                        Some((bl, bb, bf32, bdt)) => {
                            let idx = bl.src_index(bi, q_h, qi, kj);
                            read_indexed_f64(bf32, bb, bdt, idx)?
                        }
                        None => 0.0,
                    };
                    let (s, _) = apply_score_mod(
                        dot * scale64,
                        score_mod_code,
                        cap64,
                        slope,
                        bias_val,
                        qi,
                        kj,
                    );
                    if s.is_nan() || (!row_max.is_nan() && s > row_max) {
                        row_max = s;
                    }
                    active_scores.push((kj, s));
                }

                if active_scores.is_empty() {
                    if layout.lse_dtype == DType::F32 {
                        lse.as_f32_mut_slice()[lse_bh + qi] = f32::NEG_INFINITY;
                    } else {
                        write_f64_at(
                            lse.as_mut_slice(),
                            layout.lse_dtype,
                            lse_bh + qi,
                            f64::NEG_INFINITY,
                        )?;
                    }
                    continue;
                }

                acc.fill(0.0);
                let mut sum_exp = 0.0f64;
                for &(kj, s) in &active_scores {
                    let w = if row_max == f64::NEG_INFINITY {
                        0.0
                    } else {
                        (s - row_max).exp()
                    };
                    sum_exp += w;
                    let v_base = v_bh + kj * vs[2];
                    for (u, acc_slot) in acc.iter_mut().enumerate() {
                        let vv =
                            read_indexed_f64(v_f32, v_buf.as_slice(), v.dtype, v_base + u * vs[3])?;
                        *acc_slot += w * vv;
                    }
                }

                let lse_val = if sum_exp > 0.0 || sum_exp.is_nan() {
                    row_max + sum_exp.ln()
                } else {
                    f64::NEG_INFINITY
                };
                if layout.lse_dtype == DType::F32 {
                    lse.as_f32_mut_slice()[lse_bh + qi] = lse_val as f32;
                } else {
                    write_f64_at(lse.as_mut_slice(), layout.lse_dtype, lse_bh + qi, lse_val)?;
                }

                let out_base = out_bh + qi * layout.dv;
                for (u, &a_val) in acc.iter().enumerate() {
                    let val = if sum_exp > 0.0 || sum_exp.is_nan() {
                        a_val / sum_exp
                    } else {
                        0.0
                    };
                    if q.dtype == DType::F32 {
                        out.as_f32_mut_slice()[out_base + u] = val as f32;
                    } else {
                        write_f64_at(out.as_mut_slice(), q.dtype, out_base + u, val)?;
                    }
                }
            }
        }
    }

    Ok((out, lse))
}

/// CPU FlexAttention backward pass returning `(dq, dk, dv, dbias)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn run_flex_attention_bwd(
    pool: &Arc<CpuSlabPool>,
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
) -> FireResult<(
    PooledCpuBuffer,
    PooledCpuBuffer,
    PooledCpuBuffer,
    Option<PooledCpuBuffer>,
)> {
    let layout = validate_flex_attention_bwd(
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
        score_mod_code,
        scale,
        softcap,
        window,
    )?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let q_buf = require_cpu_buf(&q)?;
    let k_buf = require_cpu_buf(&k)?;
    let v_buf = require_cpu_buf(&v)?;
    let o_buf = require_cpu_buf(&out)?;
    let lse_buf = require_cpu_buf(&lse)?;

    let mut dq = pool.alloc_zeroed(checked_byte_len(q.shape.numel(), q.dtype, "flex_bwd_dq")?)?;
    let mut dk_acc = vec![0.0f64; k.shape.numel()];
    let mut dv_acc = vec![0.0f64; v.shape.numel()];
    let mut dbias_acc = bias.as_ref().map(|bv| vec![0.0f64; bv.shape.numel()]);

    if layout.batch == 0
        || layout.hq == 0
        || layout.hkv == 0
        || layout.tq == 0
        || layout.tk == 0
        || layout.dv == 0
    {
        let dk = f64_vec_to_cpu_buf(pool, k.dtype, &dk_acc)?;
        let dv_buf = f64_vec_to_cpu_buf(pool, v.dtype, &dv_acc)?;
        let db = match (&bias, &dbias_acc) {
            (Some(bv), Some(acc)) => Some(f64_vec_to_cpu_buf(pool, bv.dtype, acc)?),
            _ => None,
        };
        return Ok((dq, dk, dv_buf, db));
    }

    let bias_info = match &bias {
        Some(bv) => {
            let bl = Broadcast4d::from_view(
                bv,
                [layout.batch, layout.hq, layout.tq, layout.tk],
                "flex_attention_bwd bias",
            )?;
            let bb = require_cpu_buf(bv)?;
            Some((bl, bb.as_slice(), try_as_f32_slice(bb, bv.dtype), bv.dtype))
        }
        None => None,
    };
    let mask_info = match &block_mask {
        Some(mv) => {
            let ml = BlockMaskLayout::from_view(mv, layout.batch, layout.hq, layout.tq, layout.tk)?;
            let mb = require_cpu_buf(mv)?;
            Some((ml, mb.as_slice()))
        }
        None => None,
    };
    let doc_info = match &doc_ids {
        Some(dv_ids) => {
            let dl = DocIdsLayout::from_view(dv_ids, layout.batch, layout.tq, layout.tk)?;
            let db = require_cpu_buf(dv_ids)?;
            Some((dl, db.as_slice()))
        }
        None => None,
    };
    let slopes_info = match &slopes {
        Some(sv) => {
            let sl = SlopesLayout::from_view(sv, layout.batch, layout.hq)?;
            let sb = require_cpu_buf(sv)?;
            Some((sl, sb.as_slice(), try_as_f32_slice(sb, sv.dtype)))
        }
        None => None,
    };

    let gos = grad_out.strides.as_slice();
    let qs = q.strides.as_slice();
    let ks = k.strides.as_slice();
    let vs = v.strides.as_slice();
    let os = out.strides.as_slice();
    let ls = lse.strides.as_slice();

    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let q_f32 = try_as_f32_slice(q_buf, q.dtype);
    let k_f32 = try_as_f32_slice(k_buf, k.dtype);
    let v_f32 = try_as_f32_slice(v_buf, v.dtype);
    let o_f32 = try_as_f32_slice(o_buf, out.dtype);
    let lse_f32 = try_as_f32_slice(lse_buf, lse.dtype);

    let scale64 = f64::from(scale);
    let cap64 = f64::from(softcap);
    let group_size = layout.hq / layout.hkv;

    let mut q_row = vec![0.0f64; layout.d];
    let mut do_row = vec![0.0f64; layout.dv];
    let mut dq_row = vec![0.0f64; layout.d];

    for bi in 0..layout.batch {
        for q_h in 0..layout.hq {
            let kv_h = q_h / group_size;
            let go_bh = grad_out.offset + bi * gos[0] + q_h * gos[1];
            let q_bh = q.offset + bi * qs[0] + q_h * qs[1];
            let k_bh = k.offset + bi * ks[0] + kv_h * ks[1];
            let v_bh = v.offset + bi * vs[0] + kv_h * vs[1];
            let o_bh = out.offset + bi * os[0] + q_h * os[1];
            let lse_bh = lse.offset + bi * ls[0] + q_h * ls[1];

            let dq_bh = (bi * layout.hq + q_h) * layout.tq * layout.d;
            let dk_bh = (bi * layout.hkv + kv_h) * layout.tk * layout.d;
            let dv_bh = (bi * layout.hkv + kv_h) * layout.tk * layout.dv;

            let slope = if score_mod_code == SCORE_MOD_ALIBI {
                match slopes_info {
                    Some((sl, sb, sf32)) => sl.get(sf32, sb, bi, q_h)?,
                    None => default_alibi_slope(q_h, layout.hq),
                }
            } else {
                0.0
            };

            for qi in 0..layout.tq {
                let lse_i =
                    read_indexed_f64(lse_f32, lse_buf.as_slice(), lse.dtype, lse_bh + qi * ls[2])?;
                if lse_i == f64::NEG_INFINITY {
                    continue;
                }

                let q_base = q_bh + qi * qs[2];
                for (m, qv) in q_row.iter_mut().enumerate() {
                    *qv = read_indexed_f64(q_f32, q_buf.as_slice(), q.dtype, q_base + m * qs[3])?;
                }

                let go_base = go_bh + qi * gos[2];
                let o_base = o_bh + qi * os[2];
                let mut d_i = 0.0f64;
                for (u, dov) in do_row.iter_mut().enumerate() {
                    let g = read_indexed_f64(
                        go_f32,
                        go_buf.as_slice(),
                        grad_out.dtype,
                        go_base + u * gos[3],
                    )?;
                    let ov =
                        read_indexed_f64(o_f32, o_buf.as_slice(), out.dtype, o_base + u * os[3])?;
                    *dov = g;
                    d_i += g * ov;
                }

                dq_row.fill(0.0);

                for kj in 0..layout.tk {
                    let mask_ref = mask_info.as_ref().map(|(ml, mb)| (ml, *mb));
                    let doc_ref = doc_info.as_ref().map(|(dl, db)| (dl, *db));
                    if !flex_is_pair_active(
                        score_mod_code,
                        window,
                        qi,
                        kj,
                        bi,
                        q_h,
                        mask_ref,
                        doc_ref,
                    )? {
                        continue;
                    }

                    let k_base = k_bh + kj * ks[2];
                    let mut dot_qk = 0.0f64;
                    for (m, &qv) in q_row.iter().enumerate() {
                        let kv =
                            read_indexed_f64(k_f32, k_buf.as_slice(), k.dtype, k_base + m * ks[3])?;
                        dot_qk += qv * kv;
                    }
                    let bias_val = match bias_info {
                        Some((bl, bb, bf32, bdt)) => {
                            let idx = bl.src_index(bi, q_h, qi, kj);
                            read_indexed_f64(bf32, bb, bdt, idx)?
                        }
                        None => 0.0,
                    };
                    let (s_ij, ds_draw) = apply_score_mod(
                        dot_qk * scale64,
                        score_mod_code,
                        cap64,
                        slope,
                        bias_val,
                        qi,
                        kj,
                    );
                    let p_ij = (s_ij - lse_i).exp();

                    let v_base = v_bh + kj * vs[2];
                    let mut dp_ij = 0.0f64;
                    for (u, &dov) in do_row.iter().enumerate() {
                        let vv =
                            read_indexed_f64(v_f32, v_buf.as_slice(), v.dtype, v_base + u * vs[3])?;
                        dp_ij += dov * vv;
                    }

                    let ds_post = p_ij * (dp_ij - d_i);
                    if let (Some((bl, _, _, _)), Some(ref mut db_vec)) = (bias_info, &mut dbias_acc)
                    {
                        let b_flat = bl.dense_index(bi, q_h, qi, kj);
                        if b_flat < db_vec.len() {
                            db_vec[b_flat] += ds_post;
                        }
                    }

                    let ds_dot = ds_post * ds_draw * scale64;

                    let dv_row = &mut dv_acc[dv_bh + kj * layout.dv..dv_bh + (kj + 1) * layout.dv];
                    for (dv_slot, &dov) in dv_row.iter_mut().zip(&do_row) {
                        *dv_slot += p_ij * dov;
                    }

                    let dk_row = &mut dk_acc[dk_bh + kj * layout.d..dk_bh + (kj + 1) * layout.d];
                    for m in 0..layout.d {
                        dk_row[m] += ds_dot * q_row[m];
                        let kv =
                            read_indexed_f64(k_f32, k_buf.as_slice(), k.dtype, k_base + m * ks[3])?;
                        dq_row[m] += ds_dot * kv;
                    }
                }

                let dq_base = dq_bh + qi * layout.d;
                for (m, &val) in dq_row.iter().enumerate() {
                    if q.dtype == DType::F32 {
                        dq.as_f32_mut_slice()[dq_base + m] = val as f32;
                    } else {
                        write_f64_at(dq.as_mut_slice(), q.dtype, dq_base + m, val)?;
                    }
                }
            }
        }
    }

    let dk = f64_vec_to_cpu_buf(pool, k.dtype, &dk_acc)?;
    let dv_buf = f64_vec_to_cpu_buf(pool, v.dtype, &dv_acc)?;
    let db = match (&bias, &dbias_acc) {
        (Some(bv), Some(acc)) => Some(f64_vec_to_cpu_buf(pool, bv.dtype, acc)?),
        _ => None,
    };
    Ok((dq, dk, dv_buf, db))
}

// ============================================================================
// 2. Channels-Last Permute & As-Strided Scatter
// ============================================================================

/// Validates `channels_last_permute` arguments.
pub(crate) fn validate_channels_last_permute(
    x: &TensorView<'_>,
    dst_strides: &[usize],
    out_numel: usize,
) -> FireResult<()> {
    validate_view_strides(x, "channels_last_permute")?;
    if dst_strides.len() != x.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "channels_last_permute: dst_strides rank {} does not match input rank {}",
            dst_strides.len(),
            x.shape.rank()
        )));
    }
    let _ = checked_byte_len(out_numel, x.dtype, "channels_last_permute")?;
    let dims = x.shape.dims();
    if x.shape.numel() > 0 {
        let mut max_dst = 0usize;
        for (&d, &st) in dims.iter().zip(dst_strides.iter()) {
            let term = (d - 1).checked_mul(st).ok_or_else(|| {
                FireError::OutOfBounds("channels_last_permute: dst stride offset overflow".into())
            })?;
            max_dst = max_dst.checked_add(term).ok_or_else(|| {
                FireError::OutOfBounds("channels_last_permute: max dst offset overflow".into())
            })?;
        }
        if max_dst >= out_numel {
            return Err(FireError::OutOfBounds(format!(
                "channels_last_permute: max destination index {max_dst} >= out_numel {out_numel}"
            )));
        }
    }
    Ok(())
}

/// Copies elements of `x` into a buffer of `out_numel` elements laid out by `dst_strides`.
pub(crate) fn run_channels_last_permute(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dst_strides: &[usize],
    out_numel: usize,
) -> FireResult<PooledCpuBuffer> {
    validate_channels_last_permute(&x, dst_strides, out_numel)?;
    let out_bytes = checked_byte_len(out_numel, x.dtype, "channels_last_permute")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let numel = x.shape.numel();
    if numel == 0 {
        return Ok(out);
    }

    let src_buf = require_cpu_buf(&x)?;
    let src = src_buf.as_slice();
    let dst = out.as_mut_slice();
    let elem_size = x.dtype.byte_size();
    let dims = x.shape.dims();
    let src_strides = x.strides.as_slice();

    for flat in 0..numel {
        let mut rem = flat;
        let mut src_elem = x.offset;
        let mut dst_elem = 0usize;
        for ax in (0..dims.len()).rev() {
            let dim = dims[ax];
            let coord = rem % dim;
            rem /= dim;
            src_elem += coord * src_strides[ax];
            dst_elem += coord * dst_strides[ax];
        }
        let s_start = src_elem.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("channels_last_permute: src byte offset overflow".into())
        })?;
        let s_end = s_start + elem_size;
        if s_end > src.len() {
            return Err(FireError::OutOfBounds(format!(
                "channels_last_permute: src byte range {s_start}..{s_end} exceeds {}",
                src.len()
            )));
        }
        let d_start = dst_elem * elem_size;
        dst[d_start..d_start + elem_size].copy_from_slice(&src[s_start..s_end]);
    }
    Ok(out)
}

/// Validates `as_strided_scatter` arguments.
pub(crate) fn validate_as_strided_scatter(
    base: &TensorView<'_>,
    src: &TensorView<'_>,
    view_shape: &[usize],
    view_strides: &[usize],
    view_offset: usize,
) -> FireResult<()> {
    validate_view_strides(base, "as_strided_scatter")?;
    validate_view_strides(src, "as_strided_scatter")?;
    if base.dtype != src.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "as_strided_scatter: dtype mismatch base={} vs src={}",
            base.dtype, src.dtype
        )));
    }
    if view_shape.len() != view_strides.len() {
        return Err(FireError::ShapeMismatch(format!(
            "as_strided_scatter: view_shape len {} != view_strides len {}",
            view_shape.len(),
            view_strides.len()
        )));
    }
    if src.shape.dims() != view_shape {
        return Err(FireError::ShapeMismatch(format!(
            "as_strided_scatter: src shape {} does not match view_shape {view_shape:?}",
            src.shape
        )));
    }
    let out_numel = base.shape.checked_numel()?;
    let _ = checked_byte_len(out_numel, base.dtype, "as_strided_scatter")?;
    let src_numel = src.shape.checked_numel()?;
    if src_numel > 0 {
        let mut max_dst = view_offset;
        for (&d, &st) in view_shape.iter().zip(view_strides.iter()) {
            let term = (d - 1).checked_mul(st).ok_or_else(|| {
                FireError::OutOfBounds("as_strided_scatter: view stride offset overflow".into())
            })?;
            max_dst = max_dst.checked_add(term).ok_or_else(|| {
                FireError::OutOfBounds("as_strided_scatter: max view offset overflow".into())
            })?;
        }
        if max_dst >= out_numel {
            return Err(FireError::OutOfBounds(format!(
                "as_strided_scatter: view max index {max_dst} out of bounds for base numel {out_numel}"
            )));
        }
    }
    Ok(())
}

/// Out-of-place `as_strided_scatter`: clones `base` into contiguous storage and scatters `src`
/// into the strided slice `(view_shape, view_strides, view_offset)`.
pub(crate) fn run_as_strided_scatter(
    pool: &Arc<CpuSlabPool>,
    base: TensorView<'_>,
    src: TensorView<'_>,
    view_shape: &[usize],
    view_strides: &[usize],
    view_offset: usize,
) -> FireResult<PooledCpuBuffer> {
    validate_as_strided_scatter(&base, &src, view_shape, view_strides, view_offset)?;
    let mut out = crate::cpu::materialize_contiguous(pool, base)?;
    let src_numel = src.shape.numel();
    if src_numel == 0 {
        return Ok(out);
    }

    let src_buf = require_cpu_buf(&src)?;
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let elem_size = base.dtype.byte_size();

    for flat in 0..src_numel {
        let mut rem = flat;
        let mut dst_elem = view_offset;
        for ax in (0..view_shape.len()).rev() {
            let dim = view_shape[ax];
            let coord = rem % dim;
            rem /= dim;
            dst_elem += coord * view_strides[ax];
        }
        let src_elem = if src.is_contiguous() {
            src.offset + flat
        } else {
            src.strides.offset_for_flat(src.shape, src.offset, flat)
        };
        let s_start = src_elem.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("as_strided_scatter: src byte offset overflow".into())
        })?;
        let s_end = s_start + elem_size;
        if s_end > src_bytes.len() {
            return Err(FireError::OutOfBounds(format!(
                "as_strided_scatter: src byte range {s_start}..{s_end} exceeds {}",
                src_bytes.len()
            )));
        }
        let d_start = dst_elem * elem_size;
        dst_bytes[d_start..d_start + elem_size].copy_from_slice(&src_bytes[s_start..s_end]);
    }
    Ok(out)
}

// ============================================================================
// 3. Conv TBC Forward & Backward (PyTorch `ConvolutionTBC.cpp`)
// ============================================================================

/// Validates `conv_tbc` forward inputs (`input [T, B, C_in]`, `weight [K, C_in, C_out]`, `bias [C_out]`)
/// and returns the output shape `[T_out, B, C_out]`.
pub(crate) fn validate_conv_tbc_fwd(
    input: &TensorView<'_>,
    weight: &TensorView<'_>,
    bias: &TensorView<'_>,
    pad: usize,
) -> FireResult<Shape> {
    ensure_float_dtype(input.dtype, "conv_tbc")?;
    if input.dtype != weight.dtype || input.dtype != bias.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_tbc dtype mismatch: input={}, weight={}, bias={}",
            input.dtype, weight.dtype, bias.dtype
        )));
    }
    validate_view_strides(input, "conv_tbc")?;
    validate_view_strides(weight, "conv_tbc")?;
    validate_view_strides(bias, "conv_tbc")?;
    if input.shape.rank() != 3 || weight.shape.rank() != 3 || bias.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc expects input [T, B, Cin], weight [K, Cin, Cout], bias [Cout]; got {}, {}, {}",
            input.shape, weight.shape, bias.shape
        )));
    }
    let (ilen, batch, c_in) = (
        input.shape.dims()[0],
        input.shape.dims()[1],
        input.shape.dims()[2],
    );
    let (kw, w_cin, c_out) = (
        weight.shape.dims()[0],
        weight.shape.dims()[1],
        weight.shape.dims()[2],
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
    if bias.shape.dims()[0] != c_out {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc: bias length ({}) != output channels ({c_out})",
            bias.shape.dims()[0]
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
    let olen = padded_plus_one - kw;
    let _ = checked_mul_all(&[olen, batch, c_out], "conv_tbc output")?;
    Ok(Shape::new(&[olen, batch, c_out]))
}

/// Validates `conv_tbc` backward inputs and returns expected `grad_out` shape `[T_out, B, C_out]`.
pub(crate) fn validate_conv_tbc_bwd(
    grad_out: &TensorView<'_>,
    input: &TensorView<'_>,
    weight: &TensorView<'_>,
    pad: usize,
) -> FireResult<Shape> {
    ensure_float_dtype(input.dtype, "conv_tbc_bwd")?;
    if grad_out.dtype != input.dtype || weight.dtype != input.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_tbc_bwd dtype mismatch: grad_out={}, input={}, weight={}",
            grad_out.dtype, input.dtype, weight.dtype
        )));
    }
    validate_view_strides(grad_out, "conv_tbc_bwd")?;
    validate_view_strides(input, "conv_tbc_bwd")?;
    validate_view_strides(weight, "conv_tbc_bwd")?;
    if grad_out.shape.rank() != 3 || input.shape.rank() != 3 || weight.shape.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc_bwd expects 3D grad_out, input, weight; got {}, {}, {}",
            grad_out.shape, input.shape, weight.shape
        )));
    }
    let (ilen, batch, c_in) = (
        input.shape.dims()[0],
        input.shape.dims()[1],
        input.shape.dims()[2],
    );
    let (kw, w_cin, c_out) = (
        weight.shape.dims()[0],
        weight.shape.dims()[1],
        weight.shape.dims()[2],
    );
    if kw == 0 {
        return Err(FireError::InvalidArgument(
            "conv_tbc_bwd: kernel width K must be > 0".into(),
        ));
    }
    if c_in != w_cin {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc_bwd: input channels ({c_in}) != weight dim 1 ({w_cin})"
        )));
    }
    let padded_plus_one = pad
        .checked_mul(2)
        .and_then(|p2| ilen.checked_add(p2))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::OutOfBounds("conv_tbc_bwd: output length overflow".into()))?;
    if padded_plus_one < kw {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc_bwd: padded length {} < kernel width {kw}",
            padded_plus_one - 1
        )));
    }
    let expected = Shape::new(&[padded_plus_one - kw, batch, c_out]);
    if grad_out.shape != &expected {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc_bwd: grad_out shape {} != expected {expected}",
            grad_out.shape
        )));
    }
    Ok(expected)
}

/// CPU `conv_tbc` forward matching PyTorch `ConvolutionTBC.cpp`.
pub(crate) fn run_conv_tbc_fwd(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    pad: usize,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_conv_tbc_fwd(&input, &weight, &bias, pad)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return pool.alloc_zeroed(0);
    }

    let ilen = input.shape.dims()[0];
    let batch = input.shape.dims()[1];
    let c_in = input.shape.dims()[2];
    let kw = weight.shape.dims()[0];
    let c_out = weight.shape.dims()[2];
    let olen = out_shape.dims()[0];
    let real_pad = (olen as isize - ilen as isize + kw as isize - 1) / 2;

    let inp = materialize_f64(&input)?;
    let wt = materialize_f64(&weight)?;
    let bs = materialize_f64(&bias)?;

    let mut out = vec![0.0f64; out_numel];
    for ot in 0..olen {
        for b in 0..batch {
            let base = (ot * batch + b) * c_out;
            out[base..base + c_out].copy_from_slice(&bs);
        }
    }

    for k in 0..kw {
        let k_is = k as isize;
        let i_shift = (k_is - real_pad).max(0) as usize;
        let o_shift = (real_pad - k_is).max(0) as usize;
        let t_end = (ilen as isize + real_pad - k_is).min(olen as isize);
        if t_end <= o_shift as isize {
            continue;
        }
        let t_len = (t_end - o_shift as isize) as usize;
        let w_k = k * c_in * c_out;
        for dt in 0..t_len {
            let it = i_shift + dt;
            let ot = o_shift + dt;
            for b in 0..batch {
                let in_row = (it * batch + b) * c_in;
                let out_row = (ot * batch + b) * c_out;
                for ci in 0..c_in {
                    let x_val = inp[in_row + ci];
                    let w_row = w_k + ci * c_out;
                    for co in 0..c_out {
                        out[out_row + co] += x_val * wt[w_row + co];
                    }
                }
            }
        }
    }

    f64_vec_to_cpu_buf(pool, input.dtype, &out)
}

/// CPU `conv_tbc` backward returning `(d_input, d_weight, d_bias)` matching `ConvolutionTBC.cpp`.
pub(crate) fn run_conv_tbc_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    weight: TensorView<'_>,
    pad: usize,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_conv_tbc_bwd(&grad_out, &input, &weight, pad)?;
    let ilen = input.shape.dims()[0];
    let batch = input.shape.dims()[1];
    let c_in = input.shape.dims()[2];
    let kw = weight.shape.dims()[0];
    let c_out = weight.shape.dims()[2];
    let olen = out_shape.dims()[0];
    let real_pad = (olen as isize - ilen as isize + kw as isize - 1) / 2;

    let mut d_input = vec![0.0f64; input.shape.numel()];
    let mut d_weight = vec![0.0f64; weight.shape.numel()];
    let mut d_bias = vec![0.0f64; c_out];

    if grad_out.shape.numel() > 0 {
        let go = materialize_f64(&grad_out)?;
        let inp = materialize_f64(&input)?;
        let wt = materialize_f64(&weight)?;

        for ot in 0..olen {
            for b in 0..batch {
                let go_row = (ot * batch + b) * c_out;
                for co in 0..c_out {
                    d_bias[co] += go[go_row + co];
                }
            }
        }

        for k in 0..kw {
            let k_is = k as isize;
            let i_shift = (k_is - real_pad).max(0) as usize;
            let o_shift = (real_pad - k_is).max(0) as usize;
            let t_end = (ilen as isize + real_pad - k_is).min(olen as isize);
            if t_end <= o_shift as isize {
                continue;
            }
            let t_len = (t_end - o_shift as isize) as usize;
            let w_k = k * c_in * c_out;
            for dt in 0..t_len {
                let it = i_shift + dt;
                let ot = o_shift + dt;
                for b in 0..batch {
                    let go_row = (ot * batch + b) * c_out;
                    let in_row = (it * batch + b) * c_in;
                    for ci in 0..c_in {
                        let x_val = inp[in_row + ci];
                        let w_row = w_k + ci * c_out;
                        let mut acc_di = 0.0f64;
                        for co in 0..c_out {
                            let g = go[go_row + co];
                            acc_di += g * wt[w_row + co];
                            d_weight[w_row + co] += x_val * g;
                        }
                        d_input[in_row + ci] += acc_di;
                    }
                }
            }
        }
    }

    Ok((
        f64_vec_to_cpu_buf(pool, input.dtype, &d_input)?,
        f64_vec_to_cpu_buf(pool, weight.dtype, &d_weight)?,
        f64_vec_to_cpu_buf(pool, input.dtype, &d_bias)?,
    ))
}

// ============================================================================
// 4. Fractional Max Pool 2D & 3D (Exact PyTorch `generate_intervals`)
// ============================================================================

/// Exact PyTorch `FractionalMaxPooling.h::generate_intervals` in `f32` or `f64` precision.
fn generate_intervals(
    sample: f64,
    input_size: usize,
    output_size: usize,
    pool_size: usize,
    use_f64: bool,
) -> FireResult<Vec<usize>> {
    if !sample.is_finite() || !(0.0..1.0).contains(&sample) {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool: random sample must be in [0, 1), got {sample}"
        )));
    }
    let max_start = input_size - pool_size;
    let max_start_i64 = max_start.min(i64::MAX as usize) as i64;
    let mut seq = vec![0usize; output_size];
    if output_size > 1 {
        if use_f64 {
            let alpha = (max_start as f64) / ((output_size - 1) as f64);
            let offset = (sample * alpha) as i64;
            for (i, slot) in seq.iter_mut().take(output_size - 1).enumerate() {
                let raw = (((i as f64) + sample) * alpha) as i64 - offset;
                *slot = raw.clamp(0, max_start_i64) as usize;
            }
        } else {
            let s32 = sample as f32;
            let alpha = (max_start as f32) / ((output_size - 1) as f32);
            let offset = (s32 * alpha) as i64;
            for (i, slot) in seq.iter_mut().take(output_size - 1).enumerate() {
                let raw = (((i as f32) + s32) * alpha) as i64 - offset;
                *slot = raw.clamp(0, max_start_i64) as usize;
            }
        }
    }
    if output_size > 0 {
        seq[output_size - 1] = max_start;
    }
    Ok(seq)
}

/// Validated layout for `fractional_max_pool2d_fwd`.
#[derive(Debug, Clone)]
pub(crate) struct Fmp2dLayout {
    pub unbatched: bool,
    pub n: usize,
    pub c: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub out_shape: Shape,
}

pub(crate) fn validate_fractional_max_pool2d_fwd(
    input: &TensorView<'_>,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: &TensorView<'_>,
) -> FireResult<Fmp2dLayout> {
    ensure_float_dtype(input.dtype, "fractional_max_pool2d")?;
    ensure_float_dtype(random_samples.dtype, "fractional_max_pool2d random_samples")?;
    validate_view_strides(input, "fractional_max_pool2d")?;
    validate_view_strides(random_samples, "fractional_max_pool2d")?;

    let (kh, kw) = (kernel_size[0], kernel_size[1]);
    let (oh, ow) = (output_size[0], output_size[1]);
    if kh == 0 || kw == 0 || oh == 0 || ow == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool2d: kernel_size ({kernel_size:?}) and output_size ({output_size:?}) must be > 0"
        )));
    }
    let (unbatched, n, c, h_in, w_in) = match input.shape.dims() {
        [c, h, w] => (true, 1usize, *c, *h, *w),
        [n, c, h, w] => (false, *n, *c, *h, *w),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool2d expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                input.shape
            )));
        }
    };
    if c == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool2d: non-batch dims must be non-zero, got {}",
            input.shape
        )));
    }
    if kh > h_in || oh - 1 > h_in - kh || kw > w_in || ow - 1 > w_in - kw {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool2d: output_size ({oh}, {ow}) + kernel_size ({kh}, {kw}) - 1 exceeds input ({h_in}, {w_in})"
        )));
    }
    let expected_samples = if unbatched { vec![c, 2] } else { vec![n, c, 2] };
    let rs_dims = random_samples.shape.dims();
    if rs_dims != expected_samples.as_slice() && !(unbatched && rs_dims == [1, c, 2]) {
        return Err(FireError::ShapeMismatch(format!(
            "fractional_max_pool2d: expected random_samples shape {expected_samples:?}, got {}",
            random_samples.shape
        )));
    }
    let out_shape = if unbatched {
        Shape::new(&[c, oh, ow])
    } else {
        Shape::new(&[n, c, oh, ow])
    };
    let _ = checked_mul_all(out_shape.dims(), "fractional_max_pool2d output")?;
    Ok(Fmp2dLayout {
        unbatched,
        n,
        c,
        h_in,
        w_in,
        out_shape,
    })
}

/// CPU `fractional_max_pool2d` forward matching PyTorch `FractionalMaxPool2d.cpp`.
/// Note: PyTorch orders `random_samples` per plane as `[sample_W, sample_H]`.
pub(crate) fn run_fractional_max_pool2d_fwd(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: TensorView<'_>,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let layout =
        validate_fractional_max_pool2d_fwd(&input, kernel_size, output_size, &random_samples)?;
    let out_numel = layout.out_shape.numel();
    if out_numel == 0 {
        return Ok((pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }

    let (kh, kw) = (kernel_size[0], kernel_size[1]);
    let (oh, ow) = (output_size[0], output_size[1]);
    let xd = materialize_f64(&input)?;
    let samples = materialize_f64(&random_samples)?;
    let use_f64 = input.dtype == DType::F64;

    let planes = layout.n * layout.c;
    let in_hw = layout.h_in * layout.w_in;
    let out_hw = oh * ow;
    let mut out_vals = vec![0.0f64; out_numel];
    let mut idx_vals = vec![0i64; out_numel];

    for p in 0..planes {
        let sample_w = samples[p * 2];
        let sample_h = samples[p * 2 + 1];
        let seq_w = generate_intervals(sample_w, layout.w_in, ow, kw, use_f64)?;
        let seq_h = generate_intervals(sample_h, layout.h_in, oh, kh, use_f64)?;
        let in_base = p * in_hw;
        let out_base = p * out_hw;

        for (h_o, &h_start) in seq_h.iter().enumerate() {
            for (w_o, &w_start) in seq_w.iter().enumerate() {
                let mut max_val = f64::NEG_INFINITY;
                let mut max_idx = (h_start * layout.w_in + w_start) as i64;
                for h2 in h_start..(h_start + kh) {
                    let row_off = h2 * layout.w_in;
                    for w2 in w_start..(w_start + kw) {
                        let plane_idx = row_off + w2;
                        let val = xd[in_base + plane_idx];
                        if val > max_val || val.is_nan() {
                            max_val = val;
                            max_idx = plane_idx as i64;
                        }
                    }
                }
                let o_pos = out_base + h_o * ow + w_o;
                out_vals[o_pos] = max_val;
                idx_vals[o_pos] = max_idx;
            }
        }
    }

    Ok((
        f64_vec_to_cpu_buf(pool, input.dtype, &out_vals)?,
        i64_vec_to_cpu_buf(pool, &idx_vals)?,
    ))
}

pub(crate) fn validate_fractional_max_pool2d_bwd(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    in_shape: [usize; 4],
) -> FireResult<(usize, usize, usize, usize, usize, usize)> {
    ensure_float_dtype(grad_out.dtype, "fractional_max_pool2d_bwd")?;
    if !matches!(indices.dtype, DType::I64 | DType::I32) {
        return Err(FireError::DTypeMismatch(format!(
            "fractional_max_pool2d_bwd: indices must be I64 or I32, got {}",
            indices.dtype
        )));
    }
    validate_view_strides(grad_out, "fractional_max_pool2d_bwd")?;
    validate_view_strides(indices, "fractional_max_pool2d_bwd")?;
    if grad_out.shape != indices.shape {
        return Err(FireError::ShapeMismatch(format!(
            "fractional_max_pool2d_bwd: grad_out {} != indices {}",
            grad_out.shape, indices.shape
        )));
    }
    let [n, c, h_in, w_in] = in_shape;
    let (oh, ow) = match grad_out.shape.dims() {
        [gc, oh, ow] if n == 1 && *gc == c => (*oh, *ow),
        [gn, gc, oh, ow] if *gn == n && *gc == c => (*oh, *ow),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool2d_bwd: grad_out {} incompatible with in_shape {in_shape:?}",
                grad_out.shape
            )));
        }
    };
    let _ = checked_mul_all(&in_shape, "fractional_max_pool2d_bwd output")?;
    Ok((n, c, h_in, w_in, oh, ow))
}

/// CPU `fractional_max_pool2d` backward scatter-add matching `FractionalMaxPool2d.cpp`.
pub(crate) fn run_fractional_max_pool2d_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: [usize; 4],
) -> FireResult<PooledCpuBuffer> {
    let (n, c, h_in, w_in, oh, ow) =
        validate_fractional_max_pool2d_bwd(&grad_out, &indices, in_shape)?;
    let in_numel = n * c * h_in * w_in;
    if in_numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let go = materialize_f64(&grad_out)?;
    let idx = materialize_i64(&indices)?;
    let planes = n * c;
    let in_hw = h_in * w_in;
    let out_hw = oh * ow;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let gi_base = p * in_hw;
        let go_base = p * out_hw;
        for o in 0..out_hw {
            let target = idx[go_base + o];
            if target < 0 || (target as usize) >= in_hw {
                return Err(FireError::OutOfBounds(format!(
                    "fractional_max_pool2d_bwd: index {target} out of bounds for plane size {in_hw}"
                )));
            }
            grad_in[gi_base + target as usize] += go[go_base + o];
        }
    }
    f64_vec_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

/// Validated layout for `fractional_max_pool3d_fwd`.
#[derive(Debug, Clone)]
pub(crate) struct Fmp3dLayout {
    pub unbatched: bool,
    pub n: usize,
    pub c: usize,
    pub d_in: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub out_shape: Shape,
}

pub(crate) fn validate_fractional_max_pool3d_fwd(
    input: &TensorView<'_>,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: &TensorView<'_>,
) -> FireResult<Fmp3dLayout> {
    ensure_float_dtype(input.dtype, "fractional_max_pool3d")?;
    ensure_float_dtype(random_samples.dtype, "fractional_max_pool3d random_samples")?;
    validate_view_strides(input, "fractional_max_pool3d")?;
    validate_view_strides(random_samples, "fractional_max_pool3d")?;

    let (kd, kh, kw) = (kernel_size[0], kernel_size[1], kernel_size[2]);
    let (od, oh, ow) = (output_size[0], output_size[1], output_size[2]);
    if kd == 0 || kh == 0 || kw == 0 || od == 0 || oh == 0 || ow == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool3d: kernel_size ({kernel_size:?}) and output_size ({output_size:?}) must be > 0"
        )));
    }
    let (unbatched, n, c, d_in, h_in, w_in) = match input.shape.dims() {
        [c, d, h, w] => (true, 1usize, *c, *d, *h, *w),
        [n, c, d, h, w] => (false, *n, *c, *d, *h, *w),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                input.shape
            )));
        }
    };
    if c == 0 || d_in == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool3d: non-batch dims must be non-zero, got {}",
            input.shape
        )));
    }
    if kd > d_in
        || od - 1 > d_in - kd
        || kh > h_in
        || oh - 1 > h_in - kh
        || kw > w_in
        || ow - 1 > w_in - kw
    {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool3d: output_size ({od}, {oh}, {ow}) + kernel_size ({kd}, {kh}, {kw}) - 1 exceeds input ({d_in}, {h_in}, {w_in})"
        )));
    }
    let expected_samples = if unbatched { vec![c, 3] } else { vec![n, c, 3] };
    let rs_dims = random_samples.shape.dims();
    if rs_dims != expected_samples.as_slice() && !(unbatched && rs_dims == [1, c, 3]) {
        return Err(FireError::ShapeMismatch(format!(
            "fractional_max_pool3d: expected random_samples shape {expected_samples:?}, got {}",
            random_samples.shape
        )));
    }
    let out_shape = if unbatched {
        Shape::new(&[c, od, oh, ow])
    } else {
        Shape::new(&[n, c, od, oh, ow])
    };
    let _ = checked_mul_all(out_shape.dims(), "fractional_max_pool3d output")?;
    Ok(Fmp3dLayout {
        unbatched,
        n,
        c,
        d_in,
        h_in,
        w_in,
        out_shape,
    })
}

/// CPU `fractional_max_pool3d` forward matching PyTorch `FractionalMaxPool3d.cpp`.
/// Note: PyTorch orders `random_samples` per plane as `[sample_T(D), sample_H, sample_W]`.
pub(crate) fn run_fractional_max_pool3d_fwd(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: TensorView<'_>,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let layout =
        validate_fractional_max_pool3d_fwd(&input, kernel_size, output_size, &random_samples)?;
    let out_numel = layout.out_shape.numel();
    if out_numel == 0 {
        return Ok((pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }

    let (kd, kh, kw) = (kernel_size[0], kernel_size[1], kernel_size[2]);
    let (od, oh, ow) = (output_size[0], output_size[1], output_size[2]);
    let xd = materialize_f64(&input)?;
    let samples = materialize_f64(&random_samples)?;
    let use_f64 = input.dtype == DType::F64;

    let planes = layout.n * layout.c;
    let in_hw = layout.h_in * layout.w_in;
    let in_dhw = layout.d_in * in_hw;
    let out_dhw = od * oh * ow;
    let mut out_vals = vec![0.0f64; out_numel];
    let mut idx_vals = vec![0i64; out_numel];

    for p in 0..planes {
        let sample_d = samples[p * 3];
        let sample_h = samples[p * 3 + 1];
        let sample_w = samples[p * 3 + 2];
        let seq_d = generate_intervals(sample_d, layout.d_in, od, kd, use_f64)?;
        let seq_h = generate_intervals(sample_h, layout.h_in, oh, kh, use_f64)?;
        let seq_w = generate_intervals(sample_w, layout.w_in, ow, kw, use_f64)?;
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;

        for (d_o, &d_start) in seq_d.iter().enumerate() {
            for (h_o, &h_start) in seq_h.iter().enumerate() {
                for (w_o, &w_start) in seq_w.iter().enumerate() {
                    let mut max_val = f64::NEG_INFINITY;
                    let mut max_idx = (d_start * in_hw + h_start * layout.w_in + w_start) as i64;
                    for d2 in d_start..(d_start + kd) {
                        let d_off = d2 * in_hw;
                        for h2 in h_start..(h_start + kh) {
                            let h_off = d_off + h2 * layout.w_in;
                            for w2 in w_start..(w_start + kw) {
                                let plane_idx = h_off + w2;
                                let val = xd[in_base + plane_idx];
                                if val > max_val || val.is_nan() {
                                    max_val = val;
                                    max_idx = plane_idx as i64;
                                }
                            }
                        }
                    }
                    let o_pos = out_base + (d_o * oh + h_o) * ow + w_o;
                    out_vals[o_pos] = max_val;
                    idx_vals[o_pos] = max_idx;
                }
            }
        }
    }

    Ok((
        f64_vec_to_cpu_buf(pool, input.dtype, &out_vals)?,
        i64_vec_to_cpu_buf(pool, &idx_vals)?,
    ))
}

pub(crate) type Pool3dBwdDims = (usize, usize, usize, usize, usize, usize, usize, usize);

pub(crate) fn validate_fractional_max_pool3d_bwd(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    in_shape: [usize; 5],
) -> FireResult<Pool3dBwdDims> {
    ensure_float_dtype(grad_out.dtype, "fractional_max_pool3d_bwd")?;
    if !matches!(indices.dtype, DType::I64 | DType::I32) {
        return Err(FireError::DTypeMismatch(format!(
            "fractional_max_pool3d_bwd: indices must be I64 or I32, got {}",
            indices.dtype
        )));
    }
    validate_view_strides(grad_out, "fractional_max_pool3d_bwd")?;
    validate_view_strides(indices, "fractional_max_pool3d_bwd")?;
    if grad_out.shape != indices.shape {
        return Err(FireError::ShapeMismatch(format!(
            "fractional_max_pool3d_bwd: grad_out {} != indices {}",
            grad_out.shape, indices.shape
        )));
    }
    let [n, c, d_in, h_in, w_in] = in_shape;
    let (od, oh, ow) = match grad_out.shape.dims() {
        [gc, od, oh, ow] if n == 1 && *gc == c => (*od, *oh, *ow),
        [gn, gc, od, oh, ow] if *gn == n && *gc == c => (*od, *oh, *ow),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool3d_bwd: grad_out {} incompatible with in_shape {in_shape:?}",
                grad_out.shape
            )));
        }
    };
    let _ = checked_mul_all(&in_shape, "fractional_max_pool3d_bwd output")?;
    Ok((n, c, d_in, h_in, w_in, od, oh, ow))
}

/// CPU `fractional_max_pool3d` backward scatter-add matching `FractionalMaxPool3d.cpp`.
pub(crate) fn run_fractional_max_pool3d_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: [usize; 5],
) -> FireResult<PooledCpuBuffer> {
    let (n, c, d_in, h_in, w_in, od, oh, ow) =
        validate_fractional_max_pool3d_bwd(&grad_out, &indices, in_shape)?;
    let in_numel = n * c * d_in * h_in * w_in;
    if in_numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let go = materialize_f64(&grad_out)?;
    let idx = materialize_i64(&indices)?;
    let planes = n * c;
    let in_dhw = d_in * h_in * w_in;
    let out_dhw = od * oh * ow;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let gi_base = p * in_dhw;
        let go_base = p * out_dhw;
        for o in 0..out_dhw {
            let target = idx[go_base + o];
            if target < 0 || (target as usize) >= in_dhw {
                return Err(FireError::OutOfBounds(format!(
                    "fractional_max_pool3d_bwd: index {target} out of bounds for volume size {in_dhw}"
                )));
            }
            grad_in[gi_base + target as usize] += go[go_base + o];
        }
    }
    f64_vec_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

// ============================================================================
// 5. Threshold & RReLU Forward / Backward
// ============================================================================

pub(crate) fn validate_threshold_fwd(
    x: &TensorView<'_>,
    threshold: f64,
    value: f64,
) -> FireResult<()> {
    ensure_float_dtype(x.dtype, "threshold")?;
    validate_view_strides(x, "threshold")?;
    if !threshold.is_finite() || !value.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "threshold: threshold ({threshold}) and value ({value}) must be finite"
        )));
    }
    Ok(())
}

pub(crate) fn run_threshold_fwd(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    threshold: f64,
    value: f64,
) -> FireResult<PooledCpuBuffer> {
    validate_threshold_fwd(&x, threshold, value)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_byte_len(numel, x.dtype, "threshold")?)?;
    if numel == 0 {
        return Ok(out);
    }
    let x_buf = require_cpu_buf(&x)?;
    let x_bytes = x_buf.as_slice();
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let t64 = threshold;
    let v64 = value;

    for flat in 0..numel {
        let v = read_view_flat_f64(&x, x_bytes, x_f32, flat)?;
        let y = if v <= t64 { v64 } else { v };
        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[flat] = y as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, flat, y)?;
        }
    }
    Ok(out)
}

pub(crate) fn validate_threshold_bwd(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    threshold: f64,
) -> FireResult<()> {
    ensure_float_dtype(x.dtype, "threshold_bwd")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "threshold_bwd: grad_out dtype {} != x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "threshold_bwd: grad_out shape {} != x shape {}",
            grad_out.shape, x.shape
        )));
    }
    validate_view_strides(grad_out, "threshold_bwd")?;
    validate_view_strides(x, "threshold_bwd")?;
    if !threshold.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "threshold_bwd: threshold ({threshold}) must be finite"
        )));
    }
    Ok(())
}

pub(crate) fn run_threshold_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    threshold: f64,
) -> FireResult<PooledCpuBuffer> {
    validate_threshold_bwd(&grad_out, &x, threshold)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_byte_len(numel, x.dtype, "threshold_bwd")?)?;
    if numel == 0 {
        return Ok(out);
    }
    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let t64 = threshold;

    for flat in 0..numel {
        let xv = read_view_flat_f64(&x, x_buf.as_slice(), x_f32, flat)?;
        let g = if xv <= t64 {
            0.0
        } else {
            read_view_flat_f64(&grad_out, go_buf.as_slice(), go_f32, flat)?
        };
        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[flat] = g as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, flat, g)?;
        }
    }
    Ok(out)
}

pub(crate) fn validate_rrelu_fwd(x: &TensorView<'_>, noise: &TensorView<'_>) -> FireResult<()> {
    ensure_float_dtype(x.dtype, "rrelu")?;
    if noise.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "rrelu: noise dtype {} != x dtype {}",
            noise.dtype, x.dtype
        )));
    }
    if noise.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "rrelu: noise shape {} != x shape {}",
            noise.shape, x.shape
        )));
    }
    validate_view_strides(x, "rrelu")?;
    validate_view_strides(noise, "rrelu")?;
    Ok(())
}

pub(crate) fn run_rrelu_fwd(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    noise: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    validate_rrelu_fwd(&x, &noise)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_byte_len(numel, x.dtype, "rrelu")?)?;
    if numel == 0 {
        return Ok(out);
    }
    let x_buf = require_cpu_buf(&x)?;
    let n_buf = require_cpu_buf(&noise)?;
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let n_f32 = try_as_f32_slice(n_buf, noise.dtype);

    for flat in 0..numel {
        let xv = read_view_flat_f64(&x, x_buf.as_slice(), x_f32, flat)?;
        let y = if xv <= 0.0 {
            let nv = read_view_flat_f64(&noise, n_buf.as_slice(), n_f32, flat)?;
            xv * nv
        } else {
            xv
        };
        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[flat] = y as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, flat, y)?;
        }
    }
    Ok(out)
}

pub(crate) fn validate_rrelu_bwd(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    noise: &TensorView<'_>,
) -> FireResult<()> {
    validate_rrelu_fwd(x, noise)?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "rrelu_bwd: grad_out dtype {} != x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "rrelu_bwd: grad_out shape {} != x shape {}",
            grad_out.shape, x.shape
        )));
    }
    validate_view_strides(grad_out, "rrelu_bwd")?;
    Ok(())
}

pub(crate) fn run_rrelu_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    noise: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    validate_rrelu_bwd(&grad_out, &x, &noise)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_byte_len(numel, x.dtype, "rrelu_bwd")?)?;
    if numel == 0 {
        return Ok(out);
    }
    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let n_buf = require_cpu_buf(&noise)?;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let n_f32 = try_as_f32_slice(n_buf, noise.dtype);

    for flat in 0..numel {
        let xv = read_view_flat_f64(&x, x_buf.as_slice(), x_f32, flat)?;
        let go = read_view_flat_f64(&grad_out, go_buf.as_slice(), go_f32, flat)?;
        let g = if xv > 0.0 {
            go
        } else {
            let nv = read_view_flat_f64(&noise, n_buf.as_slice(), n_f32, flat)?;
            go * nv
        };
        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[flat] = g as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, flat, g)?;
        }
    }
    Ok(out)
}

// ============================================================================
// 6. BSR SpMM & Sampled AddMM (CSR)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_bsr_spmm(
    crow: &TensorView<'_>,
    col: &TensorView<'_>,
    vals: &TensorView<'_>,
    dense: &TensorView<'_>,
    m_blocks: usize,
    block_r: usize,
    block_c: usize,
    n_cols: usize,
) -> FireResult<Shape> {
    ensure_float_dtype(vals.dtype, "bsr_spmm")?;
    if dense.dtype != vals.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "bsr_spmm: dense dtype {} != vals dtype {}",
            dense.dtype, vals.dtype
        )));
    }
    if !matches!(crow.dtype, DType::I32 | DType::I64)
        || !matches!(col.dtype, DType::I32 | DType::I64)
    {
        return Err(FireError::DTypeMismatch(format!(
            "bsr_spmm: crow ({}) and col ({}) must be I32 or I64",
            crow.dtype, col.dtype
        )));
    }
    validate_view_strides(crow, "bsr_spmm")?;
    validate_view_strides(col, "bsr_spmm")?;
    validate_view_strides(vals, "bsr_spmm")?;
    validate_view_strides(dense, "bsr_spmm")?;
    if block_r == 0 || block_c == 0 {
        return Err(FireError::InvalidArgument(format!(
            "bsr_spmm: block dimensions ({block_r}, {block_c}) must be > 0"
        )));
    }
    let exp_crow = m_blocks
        .checked_add(1)
        .ok_or_else(|| FireError::OutOfBounds("bsr_spmm: m_blocks + 1 overflow".into()))?;
    if crow.shape.dims() != [exp_crow] {
        return Err(FireError::ShapeMismatch(format!(
            "bsr_spmm: expected crow shape [{exp_crow}], got {}",
            crow.shape
        )));
    }
    if col.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "bsr_spmm: expected 1D col, got {}",
            col.shape
        )));
    }
    let nnz_blocks = col.shape.dims()[0];
    if vals.shape.dims() != [nnz_blocks, block_r, block_c] {
        return Err(FireError::ShapeMismatch(format!(
            "bsr_spmm: expected vals shape [{nnz_blocks}, {block_r}, {block_c}], got {}",
            vals.shape
        )));
    }
    if dense.shape.rank() != 2
        || dense.shape.dims()[1] != n_cols
        || !dense.shape.dims()[0].is_multiple_of(block_c)
    {
        return Err(FireError::ShapeMismatch(format!(
            "bsr_spmm: dense shape {} incompatible with block_c={block_c}, n_cols={n_cols}",
            dense.shape
        )));
    }
    let m_rows = m_blocks
        .checked_mul(block_r)
        .ok_or_else(|| FireError::OutOfBounds("bsr_spmm: m_blocks * block_r overflow".into()))?;
    let _ = checked_mul_all(&[m_rows, n_cols], "bsr_spmm output")?;
    Ok(Shape::new(&[m_rows, n_cols]))
}

/// CPU Block Sparse Row SpMM: `BSR([m_blocks*block_r, k_blocks*block_c]) @ dense([K, n_cols])`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_bsr_spmm(
    pool: &Arc<CpuSlabPool>,
    crow: TensorView<'_>,
    col: TensorView<'_>,
    vals: TensorView<'_>,
    dense: TensorView<'_>,
    m_blocks: usize,
    block_r: usize,
    block_c: usize,
    n_cols: usize,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_bsr_spmm(
        &crow, &col, &vals, &dense, m_blocks, block_r, block_c, n_cols,
    )?;
    let out_numel = out_shape.numel();
    let crow_vals = materialize_i64(&crow)?;
    let col_vals = materialize_i64(&col)?;
    let nnz_blocks = col_vals.len();
    let k_blocks = dense.shape.dims()[0] / block_c;

    // Always validate CSR/BSR index structure even when output is empty.
    if crow_vals[0] < 0 || (crow_vals[0] as usize) > nnz_blocks {
        return Err(FireError::InvalidArgument(format!(
            "bsr_spmm: invalid crow[0] = {}",
            crow_vals[0]
        )));
    }
    for br in 0..m_blocks {
        let start = crow_vals[br];
        let end = crow_vals[br + 1];
        if start < 0 || end < start || (end as usize) > nnz_blocks {
            return Err(FireError::InvalidArgument(format!(
                "bsr_spmm: invalid crow range [{start}, {end}) at block row {br} (nnz_blocks={nnz_blocks})"
            )));
        }
        for &bc in &col_vals[start as usize..end as usize] {
            if bc < 0 || (bc as usize) >= k_blocks {
                return Err(FireError::OutOfBounds(format!(
                    "bsr_spmm: block column index {bc} out of bounds for k_blocks={k_blocks}"
                )));
            }
        }
    }

    if out_numel == 0 {
        return pool.alloc_zeroed(0);
    }

    let val_f64 = materialize_f64(&vals)?;
    let dense_f64 = materialize_f64(&dense)?;
    let mut out = vec![0.0f64; out_numel];
    let block_area = block_r * block_c;

    for br in 0..m_blocks {
        let start = crow_vals[br] as usize;
        let end = crow_vals[br + 1] as usize;
        for (offset, &bc_raw) in col_vals[start..end].iter().enumerate() {
            let blk = start + offset;
            let bc = bc_raw as usize;
            let blk_off = blk * block_area;
            for lr in 0..block_r {
                let out_row = (br * block_r + lr) * n_cols;
                let v_row = blk_off + lr * block_c;
                for lc in 0..block_c {
                    let a_val = val_f64[v_row + lc];
                    let d_row = (bc * block_c + lc) * n_cols;
                    for j in 0..n_cols {
                        out[out_row + j] += a_val * dense_f64[d_row + j];
                    }
                }
            }
        }
    }

    f64_vec_to_cpu_buf(pool, vals.dtype, &out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_sampled_addmm_csr(
    crow: &TensorView<'_>,
    col: &TensorView<'_>,
    vals: &TensorView<'_>,
    mat1: &TensorView<'_>,
    mat2: &TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
    beta: f32,
    alpha: f32,
) -> FireResult<Shape> {
    ensure_float_dtype(vals.dtype, "sampled_addmm_csr")?;
    if mat1.dtype != vals.dtype || mat2.dtype != vals.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "sampled_addmm_csr: dtype mismatch vals={}, mat1={}, mat2={}",
            vals.dtype, mat1.dtype, mat2.dtype
        )));
    }
    if !matches!(crow.dtype, DType::I32 | DType::I64)
        || !matches!(col.dtype, DType::I32 | DType::I64)
    {
        return Err(FireError::DTypeMismatch(format!(
            "sampled_addmm_csr: crow ({}) and col ({}) must be I32 or I64",
            crow.dtype, col.dtype
        )));
    }
    if !beta.is_finite() || !alpha.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "sampled_addmm_csr: beta ({beta}) and alpha ({alpha}) must be finite"
        )));
    }
    validate_view_strides(crow, "sampled_addmm_csr")?;
    validate_view_strides(col, "sampled_addmm_csr")?;
    validate_view_strides(vals, "sampled_addmm_csr")?;
    validate_view_strides(mat1, "sampled_addmm_csr")?;
    validate_view_strides(mat2, "sampled_addmm_csr")?;

    let exp_crow = m
        .checked_add(1)
        .ok_or_else(|| FireError::OutOfBounds("sampled_addmm_csr: m + 1 overflow".into()))?;
    if crow.shape.dims() != [exp_crow] {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm_csr: expected crow shape [{exp_crow}], got {}",
            crow.shape
        )));
    }
    if col.shape.rank() != 1
        || vals.shape.rank() != 1
        || col.shape.dims()[0] != vals.shape.dims()[0]
    {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm_csr: col ({}) and vals ({}) must be 1D with equal nnz",
            col.shape, vals.shape
        )));
    }
    if mat1.shape.dims() != [m, k] {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm_csr: expected mat1 shape [{m}, {k}], got {}",
            mat1.shape
        )));
    }
    if mat2.shape.dims() != [k, n] {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm_csr: expected mat2 shape [{k}, {n}], got {}",
            mat2.shape
        )));
    }
    Ok(vals.shape.clone())
}

/// CPU `sampled_addmm_csr`: computes `beta * vals[p] + alpha * dot(mat1[i, :], mat2[:, col[p]])`
/// at every non-zero coordinate `(i, col[p])` of the CSR sparsity pattern.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sampled_addmm_csr(
    pool: &Arc<CpuSlabPool>,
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
) -> FireResult<PooledCpuBuffer> {
    let out_shape =
        validate_sampled_addmm_csr(&crow, &col, &vals, &mat1, &mat2, m, k, n, beta, alpha)?;
    let nnz = out_shape.numel();
    let crow_vals = materialize_i64(&crow)?;
    let col_vals = materialize_i64(&col)?;

    if crow_vals[0] < 0 || (crow_vals[0] as usize) > nnz {
        return Err(FireError::InvalidArgument(format!(
            "sampled_addmm_csr: invalid crow[0] = {}",
            crow_vals[0]
        )));
    }
    for row in 0..m {
        let start = crow_vals[row];
        let end = crow_vals[row + 1];
        if start < 0 || end < start || (end as usize) > nnz {
            return Err(FireError::InvalidArgument(format!(
                "sampled_addmm_csr: invalid crow range [{start}, {end}) at row {row} (nnz={nnz})"
            )));
        }
        for &c_idx in &col_vals[start as usize..end as usize] {
            if c_idx < 0 || (c_idx as usize) >= n {
                return Err(FireError::OutOfBounds(format!(
                    "sampled_addmm_csr: column index {c_idx} out of bounds for n={n}"
                )));
            }
        }
    }

    if nnz == 0 {
        return pool.alloc_zeroed(0);
    }

    let val_f64 = materialize_f64(&vals)?;
    let m1 = materialize_f64(&mat1)?;
    let m2 = materialize_f64(&mat2)?;
    let beta64 = f64::from(beta);
    let alpha64 = f64::from(alpha);
    let mut out = vec![0.0f64; nnz];

    for row in 0..m {
        let start = crow_vals[row] as usize;
        let end = crow_vals[row + 1] as usize;
        let m1_row = row * k;
        for p in start..end {
            let c_idx = col_vals[p] as usize;
            let base_term = if beta64 == 0.0 {
                0.0
            } else {
                beta64 * val_f64[p]
            };
            let mm_term = if alpha64 == 0.0 {
                0.0
            } else {
                let mut dot = 0.0f64;
                for t in 0..k {
                    dot += m1[m1_row + t] * m2[t * n + c_idx];
                }
                alpha64 * dot
            };
            out[p] = base_term + mm_term;
        }
    }

    f64_vec_to_cpu_buf(pool, vals.dtype, &out)
}

// ============================================================================
// 7. Semi-Structured 2:4 Sparse Matrix Multiplication
// ============================================================================

pub(crate) fn validate_semi_structured_2_4_mm(
    compressed_values: &TensorView<'_>,
    metadata: &TensorView<'_>,
    rhs: &TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<Shape> {
    let op = "semi_structured_2_4_mm";
    ensure_float_dtype(compressed_values.dtype, op)?;
    if rhs.dtype != compressed_values.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: rhs dtype {} != compressed_values dtype {}",
            rhs.dtype, compressed_values.dtype
        )));
    }
    if metadata.dtype != DType::U8 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: metadata must have U8 dtype, got {}",
            metadata.dtype
        )));
    }
    validate_view_strides(compressed_values, op)?;
    validate_view_strides(metadata, op)?;
    validate_view_strides(rhs, op)?;
    if !k.is_multiple_of(4) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: trailing dimension K ({k}) must be divisible by 4"
        )));
    }
    let comp_k = k / 2;
    let groups = k / 4;
    if compressed_values.shape.dims() != [m, comp_k] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected compressed_values shape [{m}, {comp_k}], got {}",
            compressed_values.shape
        )));
    }
    if metadata.shape.dims() != [m, groups] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected metadata shape [{m}, {groups}], got {}",
            metadata.shape
        )));
    }
    if rhs.shape.dims() != [k, n] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected rhs shape [{k}, {n}], got {}",
            rhs.shape
        )));
    }
    let out_shape = Shape::try_new(&[m, n])?;
    let _ = out_shape.checked_numel()?;
    Ok(out_shape)
}

/// CPU `2:4` semi-structured sparse-dense matrix multiplication:
/// `out[i, j] = sum_{g=0..K/4} (comp[i, 2g] * rhs[4g + i0, j] + comp[i, 2g + 1] * rhs[4g + i1, j])`.
pub(crate) fn run_semi_structured_2_4_mm(
    pool: &Arc<CpuSlabPool>,
    compressed_values: TensorView<'_>,
    metadata: TensorView<'_>,
    rhs: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_semi_structured_2_4_mm(&compressed_values, &metadata, &rhs, m, k, n)?;
    let out_numel = out_shape.checked_numel()?;
    let groups = k / 4;
    let comp_k = k / 2;

    // Validate all metadata bytes even when `n == 0`.
    let meta_numel = checked_mul_all(&[m, groups], "semi_structured_2_4_mm metadata")?;
    let mut meta_pairs = Vec::with_capacity(meta_numel);
    if meta_numel > 0 {
        let meta_buf = require_cpu_buf(&metadata)?;
        let meta_raw = meta_buf.as_slice();
        let m_st = metadata.strides.as_slice();
        for i in 0..m {
            for g in 0..groups {
                let idx = metadata.offset + i * m_st[0] + g * m_st[1];
                let byte = *meta_raw.get(idx).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "semi_structured_2_4_mm: metadata index {idx} out of bounds for buffer of {} bytes",
                        meta_raw.len()
                    ))
                })?;
                let upper = byte >> 4;
                let i0 = (byte & 3) as usize;
                let i1 = ((byte >> 2) & 3) as usize;
                if upper != 0 || i0 >= i1 {
                    return Err(FireError::InvalidArgument(format!(
                        "semi_structured_2_4_mm: invalid 2:4 metadata byte 0x{byte:02x} at ({i}, {g}) (expected upper 4 bits 0 and i0 < i1)"
                    )));
                }
                meta_pairs.push((i0, i1));
            }
        }
    }

    if out_numel == 0 {
        return pool.alloc_zeroed(0);
    }
    if groups == 0 {
        return pool.alloc_zeroed(checked_byte_len(
            out_numel,
            compressed_values.dtype,
            "semi_structured_2_4_mm",
        )?);
    }

    let comp = materialize_f64(&compressed_values)?;
    let b = materialize_f64(&rhs)?;
    let mut out = vec![0.0f64; out_numel];

    for i in 0..m {
        let out_row = i * n;
        let comp_row = i * comp_k;
        let meta_row = i * groups;
        for g in 0..groups {
            let (i0, i1) = meta_pairs[meta_row + g];
            let v0 = comp[comp_row + 2 * g];
            let v1 = comp[comp_row + 2 * g + 1];
            let b0_row = (4 * g + i0) * n;
            let b1_row = (4 * g + i1) * n;
            for j in 0..n {
                out[out_row + j] += v0 * b[b0_row + j] + v1 * b[b1_row + j];
            }
        }
    }

    f64_vec_to_cpu_buf(pool, compressed_values.dtype, &out)
}

// ============================================================================
// Unit Tests (CPU Kernels & Numerical Parity Checks)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu_pool, StorageBuffer};
    use fire_types::Strides;

    fn make_f64_buf(vals: &[f64]) -> StorageBuffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes).expect("alloc"))
    }

    fn make_f32_buf(vals: &[f32]) -> StorageBuffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes).expect("alloc"))
    }

    fn make_i64_buf(vals: &[i64]) -> StorageBuffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes).expect("alloc"))
    }

    fn make_bool_buf(vals: &[bool]) -> StorageBuffer {
        let bytes: Vec<u8> = vals.iter().map(|&b| u8::from(b)).collect();
        StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes).expect("alloc"))
    }

    fn tv<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    fn read_f64s(buf: &PooledCpuBuffer) -> Vec<f64> {
        crate::cpu::bytes_to_f64_vec(buf.as_slice()).expect("f64")
    }

    fn read_f32s(buf: &PooledCpuBuffer) -> Vec<f32> {
        crate::cpu::bytes_to_f32_vec(buf.as_slice()).expect("f32")
    }

    fn read_i64s(buf: &PooledCpuBuffer) -> Vec<i64> {
        crate::cpu::bytes_to_i64_vec(buf.as_slice()).expect("i64")
    }

    #[test]
    fn flex_attention_softcap_and_bias_finite_diff_gradcheck_f64() {
        let (b, hq, hkv, tq, tk, d, dv) = (1, 2, 1, 3, 4, 3, 2);
        let q_shape = Shape::new(&[b, hq, tq, d]);
        let k_shape = Shape::new(&[b, hkv, tk, d]);
        let v_shape = Shape::new(&[b, hkv, tk, dv]);
        let o_shape = Shape::new(&[b, hq, tq, dv]);
        let lse_shape = Shape::new(&[b, hq, tq]);
        let bias_shape = Shape::new(&[1, hq, 1, tk]);

        let q_st = Strides::contiguous(&q_shape);
        let k_st = Strides::contiguous(&k_shape);
        let v_st = Strides::contiguous(&v_shape);
        let o_st = Strides::contiguous(&o_shape);
        let lse_st = Strides::contiguous(&lse_shape);
        let bias_st = Strides::contiguous(&bias_shape);

        let q_vals: Vec<f64> = (0..q_shape.numel())
            .map(|i| ((i as f64) * 0.37).sin() * 0.7)
            .collect();
        let k_vals: Vec<f64> = (0..k_shape.numel())
            .map(|i| ((i as f64) * 0.53).cos() * 0.6)
            .collect();
        let v_vals: Vec<f64> = (0..v_shape.numel())
            .map(|i| ((i as f64) * 0.29 + 0.5).sin() * 0.8)
            .collect();
        let bias_vals: Vec<f64> = (0..bias_shape.numel())
            .map(|i| ((i as f64) * 0.41).cos() * 0.25)
            .collect();
        let go_vals: Vec<f64> = (0..o_shape.numel())
            .map(|i| ((i as f64) * 0.67 + 0.2).sin())
            .collect();

        let scale = 1.0f32 / (d as f32).sqrt();
        let eps = 1e-6f64;

        // Check SoftcapCausal (code 5) and BiasTensor (code 7)
        for &(code, softcap, use_bias) in &[
            (SCORE_MOD_SOFTCAP_CAUSAL, 1.5f32, false),
            (SCORE_MOD_BIAS_TENSOR, 0.0f32, true),
        ] {
            let qb = make_f64_buf(&q_vals);
            let kb = make_f64_buf(&k_vals);
            let vb = make_f64_buf(&v_vals);
            let bb = make_f64_buf(&bias_vals);
            let gob = make_f64_buf(&go_vals);

            let bias_v = use_bias.then(|| tv(&bb, &bias_shape, &bias_st, DType::F64));
            let (out_cpu, lse_cpu) = run_flex_attention_fwd(
                cpu_pool(),
                tv(&qb, &q_shape, &q_st, DType::F64),
                tv(&kb, &k_shape, &k_st, DType::F64),
                tv(&vb, &v_shape, &v_st, DType::F64),
                bias_v,
                None,
                None,
                None,
                code,
                scale,
                softcap,
                0,
            )
            .expect("fwd");

            let out_sb = StorageBuffer::Cpu(out_cpu);
            let lse_sb = StorageBuffer::Cpu(lse_cpu);
            let (dq, dk, dv_g, db) = run_flex_attention_bwd(
                cpu_pool(),
                tv(&gob, &o_shape, &o_st, DType::F64),
                tv(&qb, &q_shape, &q_st, DType::F64),
                tv(&kb, &k_shape, &k_st, DType::F64),
                tv(&vb, &v_shape, &v_st, DType::F64),
                tv(&out_sb, &o_shape, &o_st, DType::F64),
                tv(&lse_sb, &lse_shape, &lse_st, DType::F64),
                bias_v,
                None,
                None,
                None,
                code,
                scale,
                softcap,
                0,
            )
            .expect("bwd");

            let eval_loss = |qv: &[f64], kv: &[f64], vv: &[f64], bv: &[f64]| -> f64 {
                let q_b = make_f64_buf(qv);
                let k_b = make_f64_buf(kv);
                let v_b = make_f64_buf(vv);
                let b_b = make_f64_buf(bv);
                let b_v = use_bias.then(|| tv(&b_b, &bias_shape, &bias_st, DType::F64));
                let (o, _) = run_flex_attention_fwd(
                    cpu_pool(),
                    tv(&q_b, &q_shape, &q_st, DType::F64),
                    tv(&k_b, &k_shape, &k_st, DType::F64),
                    tv(&v_b, &v_shape, &v_st, DType::F64),
                    b_v,
                    None,
                    None,
                    None,
                    code,
                    scale,
                    softcap,
                    0,
                )
                .expect("eval");
                read_f64s(&o).iter().zip(&go_vals).map(|(x, g)| x * g).sum()
            };

            let dq_v = read_f64s(&dq);
            for i in 0..q_vals.len() {
                let mut qp = q_vals.clone();
                let mut qm = q_vals.clone();
                qp[i] += eps;
                qm[i] -= eps;
                let num = (eval_loss(&qp, &k_vals, &v_vals, &bias_vals)
                    - eval_loss(&qm, &k_vals, &v_vals, &bias_vals))
                    / (2.0 * eps);
                assert!(
                    (dq_v[i] - num).abs() < 1e-7,
                    "code={code} dq[{i}]: analytical={} numeric={num}",
                    dq_v[i]
                );
            }

            let dk_v = read_f64s(&dk);
            for i in 0..k_vals.len() {
                let mut kp = k_vals.clone();
                let mut km = k_vals.clone();
                kp[i] += eps;
                km[i] -= eps;
                let num = (eval_loss(&q_vals, &kp, &v_vals, &bias_vals)
                    - eval_loss(&q_vals, &km, &v_vals, &bias_vals))
                    / (2.0 * eps);
                assert!(
                    (dk_v[i] - num).abs() < 1e-7,
                    "code={code} dk[{i}]: analytical={} numeric={num}",
                    dk_v[i]
                );
            }

            let dv_v = read_f64s(&dv_g);
            for i in 0..v_vals.len() {
                let mut vp = v_vals.clone();
                let mut vm = v_vals.clone();
                vp[i] += eps;
                vm[i] -= eps;
                let num = (eval_loss(&q_vals, &k_vals, &vp, &bias_vals)
                    - eval_loss(&q_vals, &k_vals, &vm, &bias_vals))
                    / (2.0 * eps);
                assert!(
                    (dv_v[i] - num).abs() < 1e-7,
                    "code={code} dv[{i}]: analytical={} numeric={num}",
                    dv_v[i]
                );
            }

            if use_bias {
                let db_v = read_f64s(db.as_ref().expect("dbias"));
                for i in 0..bias_vals.len() {
                    let mut bp = bias_vals.clone();
                    let mut bm = bias_vals.clone();
                    bp[i] += eps;
                    bm[i] -= eps;
                    let num = (eval_loss(&q_vals, &k_vals, &v_vals, &bp)
                        - eval_loss(&q_vals, &k_vals, &v_vals, &bm))
                        / (2.0 * eps);
                    assert!(
                        (db_v[i] - num).abs() < 1e-7,
                        "dbias[{i}]: analytical={} numeric={num}",
                        db_v[i]
                    );
                }
            }
        }
    }

    #[test]
    fn flex_attention_all_masked_row_is_nan_free() {
        let s = Shape::new(&[1, 1, 2, 2]);
        let st = Strides::contiguous(&s);
        let q = make_f32_buf(&[1.0, 2.0, 3.0, 4.0]);
        let k = make_f32_buf(&[1.0, -1.0, 0.5, 0.5]);
        let v = make_f32_buf(&[2.0, 3.0, 4.0, 5.0]);
        let mask_s = Shape::new(&[1, 1, 2, 2]);
        let mask_st = Strides::contiguous(&mask_s);
        // Row 0 is completely masked out; row 1 attends to both keys.
        let mask = make_bool_buf(&[false, false, true, true]);
        let (o, lse) = run_flex_attention_fwd(
            cpu_pool(),
            tv(&q, &s, &st, DType::F32),
            tv(&k, &s, &st, DType::F32),
            tv(&v, &s, &st, DType::F32),
            None,
            Some(tv(&mask, &mask_s, &mask_st, DType::Bool)),
            None,
            None,
            SCORE_MOD_NOOP,
            0.5,
            0.0,
            0,
        )
        .expect("fwd");
        let o_v = read_f32s(&o);
        let lse_v = read_f32s(&lse);
        assert_eq!(o_v[0], 0.0);
        assert_eq!(o_v[1], 0.0);
        assert!(lse_v[0] == f32::NEG_INFINITY);
        assert!(lse_v[1].is_finite());

        let go = make_f32_buf(&[1.0, 1.0, 1.0, 1.0]);
        let o_sb = StorageBuffer::Cpu(o);
        let lse_sb = StorageBuffer::Cpu(lse);
        let lse_s = Shape::new(&[1, 1, 2]);
        let lse_st = Strides::contiguous(&lse_s);
        let (dq, dk, dv, _) = run_flex_attention_bwd(
            cpu_pool(),
            tv(&go, &s, &st, DType::F32),
            tv(&q, &s, &st, DType::F32),
            tv(&k, &s, &st, DType::F32),
            tv(&v, &s, &st, DType::F32),
            tv(&o_sb, &s, &st, DType::F32),
            tv(&lse_sb, &lse_s, &lse_st, DType::F32),
            None,
            Some(tv(&mask, &mask_s, &mask_st, DType::Bool)),
            None,
            None,
            SCORE_MOD_NOOP,
            0.5,
            0.0,
            0,
        )
        .expect("bwd");
        assert!(read_f32s(&dq).iter().all(|v| v.is_finite()));
        assert!(read_f32s(&dk).iter().all(|v| v.is_finite()));
        assert!(read_f32s(&dv).iter().all(|v| v.is_finite()));
        assert_eq!(read_f32s(&dq)[0], 0.0);
        assert_eq!(read_f32s(&dq)[1], 0.0);
    }

    #[test]
    fn conv_tbc_and_fractional_max_pool_and_sparse_cpu_parity() {
        // 1. conv_tbc fwd + bwd
        let in_s = Shape::new(&[4, 2, 3]);
        let w_s = Shape::new(&[3, 3, 2]);
        let b_s = Shape::new(&[2]);
        let in_st = Strides::contiguous(&in_s);
        let w_st = Strides::contiguous(&w_s);
        let b_st = Strides::contiguous(&b_s);
        let inp: Vec<f64> = (0..24).map(|i| (i as f64) * 0.1 - 1.0).collect();
        let wt: Vec<f64> = (0..18).map(|i| ((i as f64) * 0.3).sin()).collect();
        let bs = vec![0.25, -0.5];
        let ib = make_f64_buf(&inp);
        let wb = make_f64_buf(&wt);
        let bb = make_f64_buf(&bs);
        let out = run_conv_tbc_fwd(
            cpu_pool(),
            tv(&ib, &in_s, &in_st, DType::F64),
            tv(&wb, &w_s, &w_st, DType::F64),
            tv(&bb, &b_s, &b_st, DType::F64),
            1,
        )
        .expect("conv_tbc");
        let out_v = read_f64s(&out);
        assert_eq!(out_v.len(), 4 * 2 * 2);

        let go_s = Shape::new(&[4, 2, 2]);
        let go_st = Strides::contiguous(&go_s);
        let go_vals: Vec<f64> = (0..16).map(|i| ((i as f64) * 0.5).cos()).collect();
        let gob = make_f64_buf(&go_vals);
        let (di, dw, db) = run_conv_tbc_bwd(
            cpu_pool(),
            tv(&gob, &go_s, &go_st, DType::F64),
            tv(&ib, &in_s, &in_st, DType::F64),
            tv(&wb, &w_s, &w_st, DType::F64),
            1,
        )
        .expect("conv_tbc_bwd");
        let db_v = read_f64s(&db);
        let exp_db0: f64 = go_vals.iter().step_by(2).sum();
        let exp_db1: f64 = go_vals.iter().skip(1).step_by(2).sum();
        assert!((db_v[0] - exp_db0).abs() < 1e-12);
        assert!((db_v[1] - exp_db1).abs() < 1e-12);
        assert_eq!(read_f64s(&di).len(), 24);
        assert_eq!(read_f64s(&dw).len(), 18);

        // 2. fractional_max_pool2d fwd + bwd (sample order [W, H])
        let p_in_s = Shape::new(&[1, 1, 5, 5]);
        let p_in_st = Strides::contiguous(&p_in_s);
        let p_vals: Vec<f32> = (0..25).map(|i| i as f32).collect();
        let p_buf = make_f32_buf(&p_vals);
        let rs_s = Shape::new(&[1, 1, 2]);
        let rs_st = Strides::contiguous(&rs_s);
        let rs_buf = make_f32_buf(&[0.25, 0.75]);
        let (p_out, p_idx) = run_fractional_max_pool2d_fwd(
            cpu_pool(),
            tv(&p_buf, &p_in_s, &p_in_st, DType::F32),
            [2, 2],
            [3, 3],
            tv(&rs_buf, &rs_s, &rs_st, DType::F32),
        )
        .expect("fmp2d");
        let p_out_v = read_f32s(&p_out);
        let p_idx_v = read_i64s(&p_idx);
        assert_eq!(p_out_v.len(), 9);
        for (&v, &idx) in p_out_v.iter().zip(&p_idx_v) {
            assert_eq!(v, p_vals[idx as usize]);
        }

        let p_go_s = Shape::new(&[1, 1, 3, 3]);
        let p_go_st = Strides::contiguous(&p_go_s);
        let p_go_buf = make_f32_buf(&[1.0; 9]);
        let p_idx_sb = StorageBuffer::Cpu(p_idx);
        let p_gi = run_fractional_max_pool2d_bwd(
            cpu_pool(),
            tv(&p_go_buf, &p_go_s, &p_go_st, DType::F32),
            tv(&p_idx_sb, &p_go_s, &p_go_st, DType::I64),
            [1, 1, 5, 5],
        )
        .expect("fmp2d_bwd");
        let sum_gi: f32 = read_f32s(&p_gi).iter().sum();
        assert!((sum_gi - 9.0).abs() < 1e-6);

        // 3. BSR SpMM & sampled_addmm_csr
        let crow = make_i64_buf(&[0, 1, 2]);
        let col = make_i64_buf(&[0, 1]);
        let vals = make_f32_buf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let dense = make_f32_buf(&[1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0]);
        let crow_s = Shape::new(&[3]);
        let col_s = Shape::new(&[2]);
        let vals_s = Shape::new(&[2, 2, 2]);
        let dense_s = Shape::new(&[4, 2]);
        let bsr_out = run_bsr_spmm(
            cpu_pool(),
            tv(&crow, &crow_s, &Strides::contiguous(&crow_s), DType::I64),
            tv(&col, &col_s, &Strides::contiguous(&col_s), DType::I64),
            tv(&vals, &vals_s, &Strides::contiguous(&vals_s), DType::F32),
            tv(&dense, &dense_s, &Strides::contiguous(&dense_s), DType::F32),
            2,
            2,
            2,
            2,
        )
        .expect("bsr_spmm");
        // Block 0: [[1,2],[3,4]] @ [[1,0],[0,1]] = [[1,2],[3,4]]
        // Block 1: [[5,6],[7,8]] @ [[2,1],[1,2]] = [[16,17],[22,23]]
        assert_eq!(
            read_f32s(&bsr_out),
            vec![1.0, 2.0, 3.0, 4.0, 16.0, 17.0, 22.0, 23.0]
        );

        let s_crow = make_i64_buf(&[0, 1, 2]);
        let s_col = make_i64_buf(&[1, 0]);
        let s_vals = make_f32_buf(&[10.0, 20.0]);
        let m1 = make_f32_buf(&[1.0, 2.0, 3.0, 4.0]);
        let m2 = make_f32_buf(&[5.0, 6.0, 7.0, 8.0]);
        let s_vals_s = Shape::new(&[2]);
        let m_s = Shape::new(&[2, 2]);
        let s_out = run_sampled_addmm_csr(
            cpu_pool(),
            tv(&s_crow, &crow_s, &Strides::contiguous(&crow_s), DType::I64),
            tv(&s_col, &col_s, &Strides::contiguous(&col_s), DType::I64),
            tv(
                &s_vals,
                &s_vals_s,
                &Strides::contiguous(&s_vals_s),
                DType::F32,
            ),
            tv(&m1, &m_s, &Strides::contiguous(&m_s), DType::F32),
            tv(&m2, &m_s, &Strides::contiguous(&m_s), DType::F32),
            2,
            2,
            2,
            0.5,
            2.0,
        )
        .expect("sampled_addmm_csr");
        // (0,1): 0.5*10 + 2*(1*6 + 2*8) = 5 + 44 = 49
        // (1,0): 0.5*20 + 2*(3*5 + 4*7) = 10 + 86 = 96
        assert_eq!(read_f32s(&s_out), vec![49.0, 96.0]);
    }

    #[test]
    fn wave14_cpu_all_remaining_ops_and_pytorch_oracle_parity() {
        // 1. PyTorch 2.14.1 exact oracle checks: fractional_max_pool2d & 3d
        let p2_s = Shape::new(&[1, 1, 5, 5]);
        let p2_buf = make_f32_buf(&(0..25).map(|i| i as f32).collect::<Vec<_>>());
        let rs2_s = Shape::new(&[1, 1, 2]);
        let rs2_buf = make_f32_buf(&[0.25, 0.75]);
        let (o2, i2) = run_fractional_max_pool2d_fwd(
            cpu_pool(),
            tv(&p2_buf, &p2_s, &Strides::contiguous(&p2_s), DType::F32),
            [2, 2],
            [3, 3],
            tv(&rs2_buf, &rs2_s, &Strides::contiguous(&rs2_s), DType::F32),
        )
        .expect("fmp2d");
        assert_eq!(
            read_f32s(&o2),
            vec![6.0, 7.0, 9.0, 11.0, 12.0, 14.0, 21.0, 22.0, 24.0]
        );
        assert_eq!(read_i64s(&i2), vec![6, 7, 9, 11, 12, 14, 21, 22, 24]);

        let p3_s = Shape::new(&[1, 1, 4, 4, 4]);
        let p3_buf = make_f32_buf(&(0..64).map(|i| i as f32).collect::<Vec<_>>());
        let rs3_s = Shape::new(&[1, 1, 3]);
        let rs3_buf = make_f32_buf(&[0.2, 0.5, 0.8]);
        let (o3, i3) = run_fractional_max_pool3d_fwd(
            cpu_pool(),
            tv(&p3_buf, &p3_s, &Strides::contiguous(&p3_s), DType::F32),
            [2, 2, 2],
            [2, 2, 2],
            tv(&rs3_buf, &rs3_s, &Strides::contiguous(&rs3_s), DType::F32),
        )
        .expect("fmp3d");
        assert_eq!(
            read_f32s(&o3),
            vec![21.0, 23.0, 29.0, 31.0, 53.0, 55.0, 61.0, 63.0]
        );
        assert_eq!(read_i64s(&i3), vec![21, 23, 29, 31, 53, 55, 61, 63]);

        let go3_s = Shape::new(&[1, 1, 2, 2, 2]);
        let go3_buf = make_f32_buf(&[1.0; 8]);
        let i3_sb = StorageBuffer::Cpu(i3);
        let gi3 = run_fractional_max_pool3d_bwd(
            cpu_pool(),
            tv(&go3_buf, &go3_s, &Strides::contiguous(&go3_s), DType::F32),
            tv(&i3_sb, &go3_s, &Strides::contiguous(&go3_s), DType::I64),
            [1, 1, 4, 4, 4],
        )
        .expect("fmp3d_bwd");
        assert_eq!(read_f32s(&gi3).iter().sum::<f32>(), 8.0);

        // 2. channels_last_permute (NCHW [1, 2, 2, 2] -> NHWC strides [8, 1, 4, 2])
        let nchw_s = Shape::new(&[1, 2, 2, 2]);
        let nchw = make_f32_buf(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let nhwc = run_channels_last_permute(
            cpu_pool(),
            tv(&nchw, &nchw_s, &Strides::contiguous(&nchw_s), DType::F32),
            &[8, 1, 4, 2],
            8,
        )
        .expect("cl_permute");
        assert_eq!(
            read_f32s(&nhwc),
            vec![0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0]
        );

        // 3. as_strided_scatter
        let base_s = Shape::new(&[6]);
        let base = make_f32_buf(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let src_s = Shape::new(&[2]);
        let src = make_f32_buf(&[99.0, 88.0]);
        let scat = run_as_strided_scatter(
            cpu_pool(),
            tv(&base, &base_s, &Strides::contiguous(&base_s), DType::F32),
            tv(&src, &src_s, &Strides::contiguous(&src_s), DType::F32),
            &[2],
            &[2],
            1,
        )
        .expect("as_strided_scatter");
        assert_eq!(read_f32s(&scat), vec![0.0, 99.0, 2.0, 88.0, 4.0, 5.0]);

        // 4. threshold fwd + bwd & rrelu fwd + bwd
        let x_s = Shape::new(&[4]);
        let x = make_f32_buf(&[-2.0, 0.0, 0.5, 3.0]);
        let go = make_f32_buf(&[1.0, 2.0, 3.0, 4.0]);
        let th_o = run_threshold_fwd(
            cpu_pool(),
            tv(&x, &x_s, &Strides::contiguous(&x_s), DType::F32),
            0.25,
            -9.0,
        )
        .expect("th_fwd");
        assert_eq!(read_f32s(&th_o), vec![-9.0, -9.0, 0.5, 3.0]);
        let th_g = run_threshold_bwd(
            cpu_pool(),
            tv(&go, &x_s, &Strides::contiguous(&x_s), DType::F32),
            tv(&x, &x_s, &Strides::contiguous(&x_s), DType::F32),
            0.25,
        )
        .expect("th_bwd");
        assert_eq!(read_f32s(&th_g), vec![0.0, 0.0, 3.0, 4.0]);

        let noise = make_f32_buf(&[0.2, 0.3, 0.4, 0.5]);
        let rr_o = run_rrelu_fwd(
            cpu_pool(),
            tv(&x, &x_s, &Strides::contiguous(&x_s), DType::F32),
            tv(&noise, &x_s, &Strides::contiguous(&x_s), DType::F32),
        )
        .expect("rr_fwd");
        assert_eq!(read_f32s(&rr_o), vec![-0.4, 0.0, 0.5, 3.0]);
        let rr_g = run_rrelu_bwd(
            cpu_pool(),
            tv(&go, &x_s, &Strides::contiguous(&x_s), DType::F32),
            tv(&x, &x_s, &Strides::contiguous(&x_s), DType::F32),
            tv(&noise, &x_s, &Strides::contiguous(&x_s), DType::F32),
        )
        .expect("rr_bwd");
        assert_eq!(read_f32s(&rr_g), vec![0.2, 0.6, 3.0, 4.0]);

        // 5. FlexAttention SlidingWindow, Alibi, DocumentMask
        let s = Shape::new(&[1, 2, 4, 2]);
        let st = Strides::contiguous(&s);
        let q = make_f32_buf(&(0..16).map(|i| (i as f32) * 0.1).collect::<Vec<_>>());
        let k = make_f32_buf(
            &(0..16)
                .map(|i| ((i as f32) * 0.2).cos())
                .collect::<Vec<_>>(),
        );
        let v = make_f32_buf(&(0..16).map(|i| (i as f32) * 0.05 + 1.0).collect::<Vec<_>>());
        let doc_s = Shape::new(&[1, 4]);
        let doc_st = Strides::contiguous(&doc_s);
        let doc = make_i64_buf(&[0, 0, 1, 1]);
        let sl_s = Shape::new(&[2]);
        let sl_st = Strides::contiguous(&sl_s);
        let slopes = make_f32_buf(&[0.5, 0.25]);

        for &(code, use_doc, use_slopes, win) in &[
            (SCORE_MOD_SLIDING_WINDOW, false, false, 2i32),
            (SCORE_MOD_ALIBI, false, true, 0i32),
            (SCORE_MOD_DOCUMENT_MASK, true, false, 0i32),
        ] {
            let doc_v = use_doc.then(|| tv(&doc, &doc_s, &doc_st, DType::I64));
            let sl_v = use_slopes.then(|| tv(&slopes, &sl_s, &sl_st, DType::F32));
            let (o, lse) = run_flex_attention_fwd(
                cpu_pool(),
                tv(&q, &s, &st, DType::F32),
                tv(&k, &s, &st, DType::F32),
                tv(&v, &s, &st, DType::F32),
                None,
                None,
                doc_v,
                sl_v,
                code,
                std::f32::consts::FRAC_1_SQRT_2,
                0.0,
                win,
            )
            .expect("flex mode");
            assert!(read_f32s(&o).iter().all(|x| x.is_finite()));
            assert!(read_f32s(&lse).iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn wave14_cpu_remediation_semi_structured_threshold_and_block_mask() {
        // 1. BlockMaskLayout rejects non-realizable qm (tq=5, qm=4 => bq=2, 5.div_ceil(2)=3 != 4)
        //    and validates tq > 0 independently when tk == 0
        let bm_bad = make_bool_buf(&[true; 4]);
        let bm_s = Shape::new(&[1, 1, 4, 1]);
        assert!(
            BlockMaskLayout::from_view(
                &tv(&bm_bad, &bm_s, &Strides::contiguous(&bm_s), DType::Bool),
                1,
                1,
                5,
                1,
            )
            .is_err(),
            "non-realizable block count qm=4 for tq=5 must error"
        );
        let bm_empty = make_bool_buf(&[]);
        let bm_empty_s = Shape::new(&[1, 1, 0, 0]);
        assert!(
            BlockMaskLayout::from_view(
                &tv(
                    &bm_empty,
                    &bm_empty_s,
                    &Strides::contiguous(&bm_empty_s),
                    DType::Bool
                ),
                1,
                1,
                4,
                0,
            )
            .is_err(),
            "qm=0 with tq=4 must error even when tk=0"
        );

        // 2. threshold exact f64 + NaN propagation and rrelu_bwd NaN behavior
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);
        let t_hi = 1.0f64 + 1e-12;
        let v_hi = -5.0f64 - 1e-12;
        let x64 = make_f64_buf(&[1.0, t_hi, 1.0 + 2e-12, f64::NAN]);
        let go64 = make_f64_buf(&[1.0, 2.0, 3.0, 4.0]);
        let tf64 = run_threshold_fwd(cpu_pool(), tv(&x64, &s4, &st4, DType::F64), t_hi, v_hi)
            .expect("th_fwd f64");
        let tfv = read_f64s(&tf64);
        assert_eq!(tfv[0], v_hi);
        assert_eq!(tfv[1], v_hi);
        assert_eq!(tfv[2], 1.0 + 2e-12);
        assert!(tfv[3].is_nan());
        let tb64 = run_threshold_bwd(
            cpu_pool(),
            tv(&go64, &s4, &st4, DType::F64),
            tv(&x64, &s4, &st4, DType::F64),
            t_hi,
        )
        .expect("th_bwd f64");
        assert_eq!(read_f64s(&tb64), vec![0.0, 0.0, 3.0, 4.0]);

        let rx = make_f64_buf(&[-1.0, 0.0, 2.0, f64::NAN]);
        let rn = make_f64_buf(&[0.5, 0.5, 0.5, 0.5]);
        let rg = run_rrelu_bwd(
            cpu_pool(),
            tv(&go64, &s4, &st4, DType::F64),
            tv(&rx, &s4, &st4, DType::F64),
            tv(&rn, &s4, &st4, DType::F64),
        )
        .expect("rrelu_bwd nan");
        assert_eq!(read_f64s(&rg), vec![0.5, 1.0, 3.0, 2.0]);

        // 3. semi_structured_2_4_mm via crate-root re-export (`fire_backend::run_semi_structured_2_4_mm`)
        let meta_bytes: [u8; 4] = [2 << 2, 1 | (3 << 2), 1 | (2 << 2), 3 << 2];
        let comp_vals: [f32; 8] = [2.0, -3.0, 4.0, 5.0, -1.0, 0.5, 3.0, -2.0];
        let rhs_vals: Vec<f32> = (1..=24).map(|x| x as f32 * 0.25).collect();
        let comp_b = make_f32_buf(&comp_vals);
        let meta_b = StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&meta_bytes).expect("meta"));
        let rhs_b = make_f32_buf(&rhs_vals);
        let sc = Shape::new(&[2, 4]);
        let sm = Shape::new(&[2, 2]);
        let sr = Shape::new(&[8, 3]);
        let out_sb = crate::run_semi_structured_2_4_mm(
            tv(&comp_b, &sc, &Strides::contiguous(&sc), DType::F32),
            tv(&meta_b, &sm, &Strides::contiguous(&sm), DType::U8),
            tv(&rhs_b, &sr, &Strides::contiguous(&sr), DType::F32),
            2,
            8,
            3,
        )
        .expect("root run_semi_structured_2_4_mm");
        let got = out_sb.copy_to_host_f32().expect("host f32");
        let mut expected = [0.0f32; 6];
        for i in 0..2 {
            for g in 0..2 {
                let b = meta_bytes[i * 2 + g];
                let i0 = (b & 3) as usize;
                let i1 = ((b >> 2) & 3) as usize;
                let v0 = comp_vals[i * 4 + 2 * g];
                let v1 = comp_vals[i * 4 + 2 * g + 1];
                for j in 0..3 {
                    expected[i * 3 + j] +=
                        v0 * rhs_vals[(4 * g + i0) * 3 + j] + v1 * rhs_vals[(4 * g + i1) * 3 + j];
                }
            }
        }
        assert_eq!(got, expected);

        // Reject invalid metadata (i0 >= i1)
        let bad_meta = StorageBuffer::Cpu(
            cpu_pool()
                .alloc_from_bytes(&[2u8 | (1u8 << 2), 0x05, 0x05, 0x05])
                .expect("bad meta"),
        );
        assert!(crate::run_semi_structured_2_4_mm(
            tv(&comp_b, &sc, &Strides::contiguous(&sc), DType::F32),
            tv(&bad_meta, &sm, &Strides::contiguous(&sm), DType::U8),
            tv(&rhs_b, &sr, &Strides::contiguous(&sr), DType::F32),
            2,
            8,
            3,
        )
        .is_err());
    }
}
