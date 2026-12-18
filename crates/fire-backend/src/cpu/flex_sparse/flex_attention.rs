use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, require_cpu_buf, try_as_f32_slice, write_f64_at};
use crate::TensorView;

use super::{
    checked_byte_len, checked_mul_all, f64_vec_to_cpu_buf, read_bool_at, read_index_i64,
    read_indexed_f64, validate_view_strides, SCORE_MOD_ALIBI, SCORE_MOD_BIAS_TENSOR,
    SCORE_MOD_CAUSAL, SCORE_MOD_DOCUMENT_MASK, SCORE_MOD_SLIDING_WINDOW, SCORE_MOD_SOFTCAP,
    SCORE_MOD_SOFTCAP_CAUSAL,
};

// FlexAttention Forward & Backward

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
pub(super) struct BlockMaskLayout {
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
    pub(super) fn from_view(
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

// Channels-Last Permute & As-Strided Scatter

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
