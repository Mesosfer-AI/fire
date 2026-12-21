//! ROCm runtime dispatch for FlexAttention forward and backward across all 8 score-mod modes.

use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::super::{checked_u32, checked_u64, RocmBufRef};
use super::permute_strided_scatter::{
    arg_ptr, checked_elem_bytes, f32_to_le_bytes, is_mock_rocm, is_rocm_capturing, read_f32_slice,
    read_idx_as_i64, require_f32, require_index_dtype,
};
use crate::rocm::kernels_flex_sparse::{
    RocmFlexScoreMod, HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC, HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC,
};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::TensorView;

const BLOCK_ATTN: u32 = 128;

/// Configuration parameters for [`crate::rocm::RocmContext::run_flex_attention_fwd_rocm`]
/// and [`crate::rocm::RocmContext::run_flex_attention_bwd_rocm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlexAttentionRocmParams {
    /// Score modification mode (`0..=7`).
    pub score_mod: RocmFlexScoreMod,
    /// Optional explicit QK scale (`None` defaults to `1.0 / sqrt(head_dim)`).
    pub scale: Option<f32>,
    /// Sliding-window size for [`RocmFlexScoreMod::SlidingWindow`] (`0` disables window bound).
    pub window_size: usize,
    /// Logit softcapping value for [`RocmFlexScoreMod::Softcap`] / [`RocmFlexScoreMod::CausalSoftcap`].
    pub softcap: f32,
    /// Bidirectional prefix length for [`RocmFlexScoreMod::PrefixLm`].
    pub prefix_len: usize,
    /// Query block size for optional `block_mask` (`0` auto-derives `seq_q.div_ceil(num_q_blocks)`).
    pub block_size_q: usize,
    /// Key/value block size for optional `block_mask` (`0` auto-derives `seq_k.div_ceil(num_k_blocks)`).
    pub block_size_k: usize,
}

impl Default for FlexAttentionRocmParams {
    fn default() -> Self {
        Self {
            score_mod: RocmFlexScoreMod::Identity,
            scale: None,
            window_size: 0,
            softcap: 0.0,
            prefix_len: 0,
            block_size_q: 0,
            block_size_k: 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn flex_is_unmasked_host(
    b: usize,
    h: usize,
    q_idx: usize,
    kv_idx: usize,
    params: FlexAttentionRocmParams,
    bm: Option<&[u8]>,
    bm_strides: [usize; 2],
    num_q_blocks: usize,
    num_k_blocks: usize,
    block_size_q: usize,
    block_size_k: usize,
    doc_ids: Option<&[i64]>,
    doc_b_stride: usize,
    doc_seq_len: usize,
) -> bool {
    match params.score_mod {
        RocmFlexScoreMod::Causal | RocmFlexScoreMod::CausalSoftcap => {
            if kv_idx > q_idx {
                return false;
            }
        }
        RocmFlexScoreMod::SlidingWindow => {
            if kv_idx > q_idx || (params.window_size > 0 && (q_idx - kv_idx) >= params.window_size)
            {
                return false;
            }
        }
        RocmFlexScoreMod::PrefixLm => {
            if kv_idx > q_idx && kv_idx >= params.prefix_len {
                return false;
            }
        }
        RocmFlexScoreMod::Identity
        | RocmFlexScoreMod::Alibi
        | RocmFlexScoreMod::Softcap
        | RocmFlexScoreMod::DocumentMask => {}
    }

    if params.score_mod == RocmFlexScoreMod::DocumentMask {
        if let Some(docs) = doc_ids {
            if q_idx >= doc_seq_len || kv_idx >= doc_seq_len {
                return false;
            }
            let base = b * doc_b_stride;
            if docs[base + q_idx] != docs[base + kv_idx] {
                return false;
            }
        }
    }

    if let Some(mask) = bm {
        if block_size_q == 0 || block_size_k == 0 || num_q_blocks == 0 || num_k_blocks == 0 {
            return false;
        }
        let qb = (q_idx / block_size_q).min(num_q_blocks - 1);
        let kb = (kv_idx / block_size_k).min(num_k_blocks - 1);
        let pos = b * bm_strides[0] + h * bm_strides[1] + qb * num_k_blocks + kb;
        if mask[pos] == 0 {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn flex_score_mod_host(
    raw_score: f32,
    bias_val: f32,
    b: usize,
    h: usize,
    num_heads: usize,
    q_idx: usize,
    kv_idx: usize,
    params: FlexAttentionRocmParams,
    slopes: Option<&[f32]>,
    slopes_strides: [usize; 2],
) -> (f32, f32) {
    let base = match params.score_mod {
        RocmFlexScoreMod::Alibi => {
            let slope = match slopes {
                Some(sl) => sl[b * slopes_strides[0] + h * slopes_strides[1]],
                None => 2.0_f32.powf(-8.0 * ((h + 1) as f32) / (num_heads.max(1) as f32)),
            };
            let delta = (kv_idx as isize - q_idx as isize) as f32;
            raw_score + slope * delta
        }
        RocmFlexScoreMod::Softcap | RocmFlexScoreMod::CausalSoftcap if params.softcap > 0.0 => {
            params.softcap * (raw_score / params.softcap).tanh()
        }
        _ => raw_score,
    };
    (raw_score, base + bias_val)
}

impl RocmContext {
    /// Executes FlexAttention forward on ROCm via `fire_rocm_flex_attention_fwd_f32`.
    ///
    /// Returns `(out [B, Hq, Tq, Dv] F32, lse [B, Hq, Tq] F32)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_flex_attention_fwd_rocm(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        block_mask: Option<TensorView<'_>>,
        doc_ids: Option<TensorView<'_>>,
        slopes: Option<TensorView<'_>>,
        params: FlexAttentionRocmParams,
    ) -> FireResult<(RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_flex_attention_fwd_rocm";
        require_f32(&q, OP, "q")?;
        require_f32(&k, OP, "k")?;
        require_f32(&v, OP, "v")?;
        if q.shape.rank() != 4 || k.shape.rank() != 4 || v.shape.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: q, k, v must be 4D [B, H, T, D], got {}, {}, {}",
                q.shape, k.shape, v.shape
            )));
        }
        let qd = q.shape.dims();
        let kd = k.shape.dims();
        let vd = v.shape.dims();
        let (batch, num_heads, seq_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (kb, num_kv_heads, seq_k, k_dim) = (kd[0], kd[1], kd[2], kd[3]);
        let head_dim_v = vd[3];
        if batch != kb || batch != vd[0] || num_kv_heads != vd[1] || seq_k != vd[2] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: q/k/v batch/head/seq mismatch: q={}, k={}, v={}",
                q.shape, k.shape, v.shape
            )));
        }
        if head_dim == 0 || k_dim != head_dim {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: head_dim must be positive and equal across q/k, got {head_dim} vs {k_dim}"
            )));
        }
        if num_heads > 0 && (num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads)) {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )));
        }

        let (q_buf, q_off_sz) = self.ensure_contiguous_rocm_w14(q, OP, "q")?;
        let (k_buf, k_off_sz) = self.ensure_contiguous_rocm_w14(k, OP, "k")?;
        let (v_buf, v_off_sz) = self.ensure_contiguous_rocm_w14(v, OP, "v")?;

        let (bias_ref, bias_off_sz, bias_strides) = if let Some(bv) = bias {
            require_f32(&bv, OP, "bias")?;
            let target = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
            let contig_st = Strides::contiguous(bv.shape);
            let expanded = contig_st.expand(bv.shape, &target).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{OP}: bias shape {} is not broadcastable to [{batch}, {num_heads}, {seq_q}, {seq_k}]",
                    bv.shape
                ))
            })?;
            let es = expanded.as_slice();
            let (buf, off) = self.ensure_contiguous_rocm_w14(bv, OP, "bias")?;
            (Some(buf), off, [es[0], es[1], es[2], es[3]])
        } else {
            (None, 0, [0, 0, 0, 0])
        };

        let (bm_ref, bm_off_sz, bm_strides, num_q_blocks, num_k_blocks, bsq, bsk) = if let Some(
            bmv,
        ) =
            block_mask
        {
            if !matches!(bmv.dtype, DType::Bool | DType::U8) {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: block_mask must be Bool or U8, got {}",
                    bmv.dtype
                )));
            }
            if bmv.shape.rank() < 2 || bmv.shape.rank() > 4 {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: block_mask must be 2D..4D, got {}",
                    bmv.shape
                )));
            }
            let bmd = bmv.shape.dims();
            let nqb = bmd[bmd.len() - 2];
            let nkb = bmd[bmd.len() - 1];
            let target = Shape::try_new(&[batch, num_heads, nqb, nkb])?;
            let contig_st = Strides::contiguous(bmv.shape);
            let expanded = contig_st.expand(bmv.shape, &target).map_err(|_| {
                    FireError::ShapeMismatch(format!(
                        "{OP}: block_mask shape {} not broadcastable to [{batch}, {num_heads}, {nqb}, {nkb}]",
                        bmv.shape
                    ))
                })?;
            let es = expanded.as_slice();
            let eff_bsq = if params.block_size_q > 0 {
                params.block_size_q
            } else if nqb == 0 || nqb == seq_q {
                1
            } else {
                seq_q.div_ceil(nqb)
            };
            let eff_bsk = if params.block_size_k > 0 {
                params.block_size_k
            } else if nkb == 0 || nkb == seq_k {
                1
            } else {
                seq_k.div_ceil(nkb)
            };
            let (buf, off) = self.ensure_contiguous_rocm_w14(bmv, OP, "block_mask")?;
            (Some(buf), off, [es[0], es[1]], nqb, nkb, eff_bsq, eff_bsk)
        } else {
            (None, 0, [0, 0], 0, 0, 1, 1)
        };

        let (doc_ref, doc_off_sz, doc_b_stride, doc_seq_len, doc_numel, doc_is_i64) =
            if let Some(dv) = doc_ids {
                let is_i64 = require_index_dtype(&dv, OP, "doc_ids")?;
                let (b_stride, seq_len) = match dv.shape.dims() {
                    [t] => (0usize, *t),
                    [db, t] if *db == 1 => (0usize, *t),
                    [db, t] if *db == batch => (*t, *t),
                    _ => {
                        return Err(FireError::ShapeMismatch(format!(
                            "{OP}: doc_ids must have shape [T] or [B={batch}, T], got {}",
                            dv.shape
                        )));
                    }
                };
                let dnum = dv.shape.checked_numel()?;
                let (buf, off) = self.ensure_contiguous_rocm_w14(dv, OP, "doc_ids")?;
                (Some(buf), off, b_stride, seq_len, dnum, is_i64)
            } else {
                (None, 0, 0, 0, 0, false)
            };

        let (slopes_ref, slopes_off_sz, slopes_strides, slopes_numel) = if let Some(sv) = slopes {
            require_f32(&sv, OP, "slopes")?;
            let (sb, sh) = match sv.shape.dims() {
                [h] if *h == 1 => (0usize, 0usize),
                [h] if *h == num_heads => (0usize, 1usize),
                [sb_d, sh_d]
                    if (*sb_d == 1 || *sb_d == batch) && (*sh_d == 1 || *sh_d == num_heads) =>
                {
                    (
                        if *sb_d == 1 { 0 } else { *sh_d },
                        if *sh_d == 1 { 0 } else { 1 },
                    )
                }
                _ => {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: slopes must have shape [Hq={num_heads}] or [B={batch}, Hq={num_heads}], got {}",
                        sv.shape
                    )));
                }
            };
            let snum = sv.shape.checked_numel()?;
            let (buf, off) = self.ensure_contiguous_rocm_w14(sv, OP, "slopes")?;
            (Some(buf), off, [sb, sh], snum)
        } else {
            (None, 0, [0, 0], 0)
        };

        let out_numel = batch
            .checked_mul(num_heads)
            .and_then(|x| x.checked_mul(seq_q))
            .and_then(|x| x.checked_mul(head_dim_v))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: out numel overflow")))?;
        let lse_numel = batch
            .checked_mul(num_heads)
            .and_then(|x| x.checked_mul(seq_q))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: lse numel overflow")))?;
        let out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        let lse_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(lse_numel, 4, OP, "lse")?)?;

        if lse_numel == 0 {
            return Ok((out_buf, lse_buf));
        }

        let scale = params.scale.unwrap_or(1.0f32 / (head_dim as f32).sqrt());

        let mut q_ptr = q_buf.device_ptr();
        let mut k_ptr = k_buf.device_ptr();
        let mut v_ptr = v_buf.device_ptr();
        let mut bias_ptr = bias_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut bm_ptr = bm_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut doc_ptr = doc_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut slopes_ptr = slopes_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut out_ptr = out_buf.device_ptr();
        let mut lse_ptr = lse_buf.device_ptr();

        let mut q_off = checked_u64(q_off_sz, OP, "q_off")?;
        let mut k_off = checked_u64(k_off_sz, OP, "k_off")?;
        let mut v_off = checked_u64(v_off_sz, OP, "v_off")?;
        let mut bias_off = checked_u64(bias_off_sz, OP, "bias_off")?;
        let mut bm_off = checked_u64(bm_off_sz, OP, "bm_off")?;
        let mut doc_off = checked_u64(doc_off_sz, OP, "doc_off")?;
        let mut slopes_off = checked_u64(slopes_off_sz, OP, "slopes_off")?;

        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut hq_u32 = checked_u32(num_heads, OP, "num_heads")?;
        let mut hkv_u32 = checked_u32(num_kv_heads, OP, "num_kv_heads")?;
        let mut sq_u32 = checked_u32(seq_q, OP, "seq_q")?;
        let mut sk_u32 = checked_u32(seq_k, OP, "seq_k")?;
        let mut d_u32 = checked_u32(head_dim, OP, "head_dim")?;
        let mut dv_u32 = checked_u32(head_dim_v, OP, "head_dim_v")?;
        let mut scale_f = scale;
        let mut mod_u32 = params.score_mod.code();
        let mut win_u32 = checked_u32(params.window_size, OP, "window_size")?;
        let mut softcap_f = params.softcap;
        let mut prefix_u32 = checked_u32(params.prefix_len, OP, "prefix_len")?;

        let mut bb_st = checked_u64(bias_strides[0], OP, "bias_b_stride")?;
        let mut bh_st = checked_u64(bias_strides[1], OP, "bias_h_stride")?;
        let mut bq_st = checked_u64(bias_strides[2], OP, "bias_q_stride")?;
        let mut bk_st = checked_u64(bias_strides[3], OP, "bias_k_stride")?;
        let mut bmb_st = checked_u64(bm_strides[0], OP, "bm_b_stride")?;
        let mut bmh_st = checked_u64(bm_strides[1], OP, "bm_h_stride")?;
        let mut nqb_u32 = checked_u32(num_q_blocks, OP, "num_q_blocks")?;
        let mut nkb_u32 = checked_u32(num_k_blocks, OP, "num_k_blocks")?;
        let mut bsq_u32 = checked_u32(bsq, OP, "block_size_q")?;
        let mut bsk_u32 = checked_u32(bsk, OP, "block_size_k")?;
        let mut doc_b_st = checked_u64(doc_b_stride, OP, "doc_b_stride")?;
        let mut doc_len_u32 = checked_u32(doc_seq_len, OP, "doc_seq_len")?;
        let mut doc_i64_i32 = i32::from(doc_is_i64);
        let mut sl_b_st = checked_u64(slopes_strides[0], OP, "slopes_b_stride")?;
        let mut sl_h_st = checked_u64(slopes_strides[1], OP, "slopes_h_stride")?;

        let mut args = [
            arg_ptr(&mut q_ptr),
            arg_ptr(&mut k_ptr),
            arg_ptr(&mut v_ptr),
            arg_ptr(&mut bias_ptr),
            arg_ptr(&mut bm_ptr),
            arg_ptr(&mut doc_ptr),
            arg_ptr(&mut slopes_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut q_off),
            arg_ptr(&mut k_off),
            arg_ptr(&mut v_off),
            arg_ptr(&mut bias_off),
            arg_ptr(&mut bm_off),
            arg_ptr(&mut doc_off),
            arg_ptr(&mut slopes_off),
            arg_ptr(&mut b_u32),
            arg_ptr(&mut hq_u32),
            arg_ptr(&mut hkv_u32),
            arg_ptr(&mut sq_u32),
            arg_ptr(&mut sk_u32),
            arg_ptr(&mut d_u32),
            arg_ptr(&mut dv_u32),
            arg_ptr(&mut scale_f),
            arg_ptr(&mut mod_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut softcap_f),
            arg_ptr(&mut prefix_u32),
            arg_ptr(&mut bb_st),
            arg_ptr(&mut bh_st),
            arg_ptr(&mut bq_st),
            arg_ptr(&mut bk_st),
            arg_ptr(&mut bmb_st),
            arg_ptr(&mut bmh_st),
            arg_ptr(&mut nqb_u32),
            arg_ptr(&mut nkb_u32),
            arg_ptr(&mut bsq_u32),
            arg_ptr(&mut bsk_u32),
            arg_ptr(&mut doc_b_st),
            arg_ptr(&mut doc_len_u32),
            arg_ptr(&mut doc_i64_i32),
            arg_ptr(&mut sl_b_st),
            arg_ptr(&mut sl_h_st),
        ];

        // SAFETY: All device pointers belong to `self.pool` with validated capacities and `args`
        // matches `fire_rocm_flex_attention_fwd_f32` in `HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_flex_attention_fwd_f32",
                HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC,
                &[],
                [sq_u32, hq_u32, b_u32],
                [BLOCK_ATTN, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let mut out_host = vec![0.0f32; out_numel];
            let mut lse_host = vec![f32::NEG_INFINITY; lse_numel];

            if seq_k > 0 && head_dim_v > 0 {
                let qv = read_f32_slice(q_buf.as_buf(), q_off_sz, q.shape.checked_numel()?)?;
                let kv = read_f32_slice(k_buf.as_buf(), k_off_sz, k.shape.checked_numel()?)?;
                let vv = read_f32_slice(v_buf.as_buf(), v_off_sz, v.shape.checked_numel()?)?;
                let bias_v = match (&bias_ref, bias) {
                    (Some(bref), Some(bv)) => Some(read_f32_slice(
                        bref.as_buf(),
                        bias_off_sz,
                        bv.shape.checked_numel()?,
                    )?),
                    _ => None,
                };
                let bm_v = match (&bm_ref, block_mask) {
                    (Some(bref), Some(bmv)) => {
                        let raw = bref.as_buf().read_to_host_bytes()?;
                        let cnt = bmv.shape.checked_numel()?;
                        Some(raw[bm_off_sz..bm_off_sz + cnt].to_vec())
                    }
                    _ => None,
                };
                let doc_v = match &doc_ref {
                    Some(dref) => Some(read_idx_as_i64(
                        dref.as_buf(),
                        doc_off_sz,
                        doc_numel,
                        doc_is_i64,
                    )?),
                    None => None,
                };
                let slopes_v = match &slopes_ref {
                    Some(sref) => Some(read_f32_slice(sref.as_buf(), slopes_off_sz, slopes_numel)?),
                    None => None,
                };

                let group = (num_heads / num_kv_heads).max(1);

                for b in 0..batch {
                    for h in 0..num_heads {
                        let kv_h = h / group;
                        let k_head_base = (b * num_kv_heads + kv_h) * seq_k * head_dim;
                        let v_head_base = (b * num_kv_heads + kv_h) * seq_k * head_dim_v;
                        for qi in 0..seq_q {
                            let row_id = (b * num_heads + h) * seq_q + qi;
                            let q_base = row_id * head_dim;
                            let o_base = row_id * head_dim_v;
                            let mut scores = vec![f32::NEG_INFINITY; seq_k];
                            let mut max_s = f32::NEG_INFINITY;
                            for (ki, slot) in scores.iter_mut().enumerate() {
                                if !flex_is_unmasked_host(
                                    b,
                                    h,
                                    qi,
                                    ki,
                                    params,
                                    bm_v.as_deref(),
                                    bm_strides,
                                    num_q_blocks,
                                    num_k_blocks,
                                    bsq,
                                    bsk,
                                    doc_v.as_deref(),
                                    doc_b_stride,
                                    doc_seq_len,
                                ) {
                                    continue;
                                }
                                let k_row = k_head_base + ki * head_dim;
                                let mut dot = 0.0f32;
                                for d in 0..head_dim {
                                    dot += qv[q_base + d] * kv[k_row + d];
                                }
                                let b_val = bias_v.as_ref().map_or(0.0f32, |bv| {
                                    let bi = b * bias_strides[0]
                                        + h * bias_strides[1]
                                        + qi * bias_strides[2]
                                        + ki * bias_strides[3];
                                    bv[bi]
                                });
                                let (_, s_mod) = flex_score_mod_host(
                                    dot * scale,
                                    b_val,
                                    b,
                                    h,
                                    num_heads,
                                    qi,
                                    ki,
                                    params,
                                    slopes_v.as_deref(),
                                    slopes_strides,
                                );
                                *slot = s_mod;
                                if s_mod.is_nan() || (!max_s.is_nan() && s_mod > max_s) {
                                    max_s = s_mod;
                                }
                            }
                            if max_s == f32::NEG_INFINITY {
                                lse_host[row_id] = f32::NEG_INFINITY;
                                continue;
                            }
                            let mut sum_e = 0.0f32;
                            let mut probs = vec![0.0f32; seq_k];
                            for ki in 0..seq_k {
                                if scores[ki] != f32::NEG_INFINITY {
                                    let p = (scores[ki] - max_s).exp();
                                    probs[ki] = p;
                                    sum_e += p;
                                }
                            }
                            if sum_e > 0.0f32 || sum_e.is_nan() || max_s.is_nan() {
                                lse_host[row_id] = max_s + sum_e.ln();
                                for d in 0..head_dim_v {
                                    let mut acc = 0.0f32;
                                    for (ki, &p) in probs.iter().enumerate() {
                                        if p != 0.0f32 {
                                            acc += p * vv[v_head_base + ki * head_dim_v + d];
                                        }
                                    }
                                    out_host[o_base + d] = acc / sum_e;
                                }
                            }
                        }
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&out_host))?;
            lse_buf.write_from_host_bytes(&f32_to_le_bytes(&lse_host))?;
        }

        Ok((out_buf, lse_buf))
    }

    /// Executes FlexAttention analytical backward on ROCm via `fire_rocm_flex_attention_bwd_f32`.
    ///
    /// Returns `(dq, dk, dv, Option<dbias>)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_flex_attention_bwd_rocm(
        &self,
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
        need_dbias: bool,
        params: FlexAttentionRocmParams,
    ) -> FireResult<(RocmBuffer, RocmBuffer, RocmBuffer, Option<RocmBuffer>)> {
        const OP: &str = "RocmContext::run_flex_attention_bwd_rocm";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&q, OP, "q")?;
        require_f32(&k, OP, "k")?;
        require_f32(&v, OP, "v")?;
        require_f32(&out, OP, "out")?;
        require_f32(&lse, OP, "lse")?;
        if q.shape.rank() != 4
            || k.shape.rank() != 4
            || v.shape.rank() != 4
            || grad_out.shape != out.shape
            || out.shape.rank() != 4
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: q/k/v/out/grad_out must be 4D and out must match grad_out"
            )));
        }
        let qd = q.shape.dims();
        let kd = k.shape.dims();
        let vd = v.shape.dims();
        let (batch, num_heads, seq_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (num_kv_heads, seq_k) = (kd[1], kd[2]);
        let head_dim_v = vd[3];
        if kd[0] != batch
            || kd[3] != head_dim
            || vd[0] != batch
            || vd[1] != num_kv_heads
            || vd[2] != seq_k
            || out.shape.dims() != [batch, num_heads, seq_q, head_dim_v]
            || head_dim == 0
            || (num_heads > 0 && (num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads)))
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible q/k/v/out shapes: q={}, k={}, v={}, out={}",
                q.shape, k.shape, v.shape, out.shape
            )));
        }
        if lse.shape.dims() != [batch, num_heads, seq_q] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: lse must have shape [{batch}, {num_heads}, {seq_q}], got {}",
                lse.shape
            )));
        }

        let (go_buf, go_off_sz) = self.ensure_contiguous_rocm_w14(grad_out, OP, "grad_out")?;
        let (q_buf, q_off_sz) = self.ensure_contiguous_rocm_w14(q, OP, "q")?;
        let (k_buf, k_off_sz) = self.ensure_contiguous_rocm_w14(k, OP, "k")?;
        let (v_buf, v_off_sz) = self.ensure_contiguous_rocm_w14(v, OP, "v")?;
        let (o_buf, o_off_sz) = self.ensure_contiguous_rocm_w14(out, OP, "out")?;
        let (lse_buf, lse_off_sz) = self.ensure_contiguous_rocm_w14(lse, OP, "lse")?;

        let (bias_ref, bias_off_sz, bias_strides, bias_numel) = if let Some(bv) = bias {
            require_f32(&bv, OP, "bias")?;
            let target = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
            let expanded = Strides::contiguous(bv.shape)
                .expand(bv.shape, &target)
                .map_err(|_| {
                    FireError::ShapeMismatch(format!(
                        "{OP}: bias shape {} is not broadcastable to [{batch}, {num_heads}, {seq_q}, {seq_k}]",
                        bv.shape
                    ))
                })?;
            let es = expanded.as_slice();
            let b_num = bv.shape.checked_numel()?;
            let (buf, off) = self.ensure_contiguous_rocm_w14(bv, OP, "bias")?;
            (Some(buf), off, [es[0], es[1], es[2], es[3]], b_num)
        } else {
            (None, 0, [0, 0, 0, 0], 0)
        };

        let (bm_ref, bm_off_sz, bm_strides, num_q_blocks, num_k_blocks, bsq, bsk) = if let Some(
            bmv,
        ) =
            block_mask
        {
            if !matches!(bmv.dtype, DType::Bool | DType::U8) {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: block_mask must be Bool or U8, got {}",
                    bmv.dtype
                )));
            }
            let bmd = bmv.shape.dims();
            if bmd.len() < 2 || bmd.len() > 4 {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: block_mask must be 2D..4D, got {}",
                    bmv.shape
                )));
            }
            let nqb = bmd[bmd.len() - 2];
            let nkb = bmd[bmd.len() - 1];
            let target = Shape::try_new(&[batch, num_heads, nqb, nkb])?;
            let expanded = Strides::contiguous(bmv.shape)
                    .expand(bmv.shape, &target)
                    .map_err(|_| {
                        FireError::ShapeMismatch(format!(
                            "{OP}: block_mask shape {} incompatible with [{batch}, {num_heads}, {nqb}, {nkb}]",
                            bmv.shape
                        ))
                    })?;
            let es = expanded.as_slice();
            let eff_bsq = if params.block_size_q > 0 {
                params.block_size_q
            } else if nqb == 0 || nqb == seq_q {
                1
            } else {
                seq_q.div_ceil(nqb)
            };
            let eff_bsk = if params.block_size_k > 0 {
                params.block_size_k
            } else if nkb == 0 || nkb == seq_k {
                1
            } else {
                seq_k.div_ceil(nkb)
            };
            let (buf, off) = self.ensure_contiguous_rocm_w14(bmv, OP, "block_mask")?;
            (Some(buf), off, [es[0], es[1]], nqb, nkb, eff_bsq, eff_bsk)
        } else {
            (None, 0, [0, 0], 0, 0, 1, 1)
        };

        let (doc_ref, doc_off_sz, doc_b_stride, doc_seq_len, doc_numel, doc_is_i64) =
            if let Some(dv) = doc_ids {
                let is_i64 = require_index_dtype(&dv, OP, "doc_ids")?;
                let (b_stride, sl) = match dv.shape.dims() {
                    [t] => (0usize, *t),
                    [db, t] if *db == 1 => (0usize, *t),
                    [db, t] if *db == batch => (*t, *t),
                    _ => {
                        return Err(FireError::ShapeMismatch(format!(
                            "{OP}: doc_ids must have shape [T] or [B={batch}, T], got {}",
                            dv.shape
                        )));
                    }
                };
                let dnum = dv.shape.checked_numel()?;
                let (buf, off) = self.ensure_contiguous_rocm_w14(dv, OP, "doc_ids")?;
                (Some(buf), off, b_stride, sl, dnum, is_i64)
            } else {
                (None, 0, 0, 0, 0, false)
            };

        let (slopes_ref, slopes_off_sz, slopes_strides, slopes_numel) = if let Some(sv) = slopes {
            require_f32(&sv, OP, "slopes")?;
            let (sb, sh) = match sv.shape.dims() {
                [h] if *h == 1 => (0usize, 0usize),
                [h] if *h == num_heads => (0usize, 1usize),
                [sb_d, sh_d]
                    if (*sb_d == 1 || *sb_d == batch) && (*sh_d == 1 || *sh_d == num_heads) =>
                {
                    (
                        if *sb_d == 1 { 0 } else { *sh_d },
                        if *sh_d == 1 { 0 } else { 1 },
                    )
                }
                _ => {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: slopes must have shape [Hq={num_heads}] or [B={batch}, Hq={num_heads}], got {}",
                        sv.shape
                    )));
                }
            };
            let snum = sv.shape.checked_numel()?;
            let (buf, off) = self.ensure_contiguous_rocm_w14(sv, OP, "slopes")?;
            (Some(buf), off, [sb, sh], snum)
        } else {
            (None, 0, [0, 0], 0)
        };

        let q_numel = q.shape.checked_numel()?;
        let k_numel = k.shape.checked_numel()?;
        let v_numel = v.shape.checked_numel()?;
        let o_numel = out.shape.checked_numel()?;
        let dq_buf = self.alloc_zeroed_f32_stream_safe(q_numel, OP)?;
        let dk_buf = self.alloc_zeroed_f32_stream_safe(k_numel, OP)?;
        let dv_buf = self.alloc_zeroed_f32_stream_safe(v_numel, OP)?;
        let dbias_buf = if need_dbias && bias_ref.is_some() {
            Some(self.alloc_zeroed_f32_stream_safe(bias_numel, OP)?)
        } else {
            None
        };

        if q_numel == 0 || k_numel == 0 || o_numel == 0 {
            return Ok((dq_buf, dk_buf, dv_buf, dbias_buf));
        }

        let scale = params.scale.unwrap_or(1.0f32 / (head_dim as f32).sqrt());

        let mut go_ptr = go_buf.device_ptr();
        let mut q_ptr = q_buf.device_ptr();
        let mut k_ptr = k_buf.device_ptr();
        let mut v_ptr = v_buf.device_ptr();
        let mut o_ptr = o_buf.device_ptr();
        let mut lse_ptr = lse_buf.device_ptr();
        let mut bias_ptr = bias_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut bm_ptr = bm_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut doc_ptr = doc_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut slopes_ptr = slopes_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut dq_ptr = dq_buf.device_ptr();
        let mut dk_ptr = dk_buf.device_ptr();
        let mut dv_ptr = dv_buf.device_ptr();
        let mut dbias_ptr = dbias_buf
            .as_ref()
            .map_or(ptr::null_mut(), RocmBuffer::device_ptr);

        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut q_off = checked_u64(q_off_sz, OP, "q_off")?;
        let mut k_off = checked_u64(k_off_sz, OP, "k_off")?;
        let mut v_off = checked_u64(v_off_sz, OP, "v_off")?;
        let mut o_off = checked_u64(o_off_sz, OP, "out_off")?;
        let mut lse_off = checked_u64(lse_off_sz, OP, "lse_off")?;
        let mut bias_off = checked_u64(bias_off_sz, OP, "bias_off")?;
        let mut bm_off = checked_u64(bm_off_sz, OP, "bm_off")?;
        let mut doc_off = checked_u64(doc_off_sz, OP, "doc_off")?;
        let mut slopes_off = checked_u64(slopes_off_sz, OP, "slopes_off")?;

        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut hq_u32 = checked_u32(num_heads, OP, "num_heads")?;
        let mut hkv_u32 = checked_u32(num_kv_heads, OP, "num_kv_heads")?;
        let mut sq_u32 = checked_u32(seq_q, OP, "seq_q")?;
        let mut sk_u32 = checked_u32(seq_k, OP, "seq_k")?;
        let mut d_u32 = checked_u32(head_dim, OP, "head_dim")?;
        let mut dv_u32 = checked_u32(head_dim_v, OP, "head_dim_v")?;
        let mut scale_f = scale;
        let mut mod_u32 = params.score_mod.code();
        let mut win_u32 = checked_u32(params.window_size, OP, "window_size")?;
        let mut softcap_f = params.softcap;
        let mut prefix_u32 = checked_u32(params.prefix_len, OP, "prefix_len")?;

        let mut bb_st = checked_u64(bias_strides[0], OP, "bias_b_stride")?;
        let mut bh_st = checked_u64(bias_strides[1], OP, "bias_h_stride")?;
        let mut bq_st = checked_u64(bias_strides[2], OP, "bias_q_stride")?;
        let mut bk_st = checked_u64(bias_strides[3], OP, "bias_k_stride")?;
        let mut bmb_st = checked_u64(bm_strides[0], OP, "bm_b_stride")?;
        let mut bmh_st = checked_u64(bm_strides[1], OP, "bm_h_stride")?;
        let mut nqb_u32 = checked_u32(num_q_blocks, OP, "num_q_blocks")?;
        let mut nkb_u32 = checked_u32(num_k_blocks, OP, "num_k_blocks")?;
        let mut bsq_u32 = checked_u32(bsq, OP, "block_size_q")?;
        let mut bsk_u32 = checked_u32(bsk, OP, "block_size_k")?;
        let mut doc_b_st = checked_u64(doc_b_stride, OP, "doc_b_stride")?;
        let mut doc_len_u32 = checked_u32(doc_seq_len, OP, "doc_seq_len")?;
        let mut doc_i64_i32 = i32::from(doc_is_i64);
        let mut sl_b_st = checked_u64(slopes_strides[0], OP, "slopes_b_stride")?;
        let mut sl_h_st = checked_u64(slopes_strides[1], OP, "slopes_h_stride")?;

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut q_ptr),
            arg_ptr(&mut k_ptr),
            arg_ptr(&mut v_ptr),
            arg_ptr(&mut o_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut bias_ptr),
            arg_ptr(&mut bm_ptr),
            arg_ptr(&mut doc_ptr),
            arg_ptr(&mut slopes_ptr),
            arg_ptr(&mut dq_ptr),
            arg_ptr(&mut dk_ptr),
            arg_ptr(&mut dv_ptr),
            arg_ptr(&mut dbias_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut q_off),
            arg_ptr(&mut k_off),
            arg_ptr(&mut v_off),
            arg_ptr(&mut o_off),
            arg_ptr(&mut lse_off),
            arg_ptr(&mut bias_off),
            arg_ptr(&mut bm_off),
            arg_ptr(&mut doc_off),
            arg_ptr(&mut slopes_off),
            arg_ptr(&mut b_u32),
            arg_ptr(&mut hq_u32),
            arg_ptr(&mut hkv_u32),
            arg_ptr(&mut sq_u32),
            arg_ptr(&mut sk_u32),
            arg_ptr(&mut d_u32),
            arg_ptr(&mut dv_u32),
            arg_ptr(&mut scale_f),
            arg_ptr(&mut mod_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut softcap_f),
            arg_ptr(&mut prefix_u32),
            arg_ptr(&mut bb_st),
            arg_ptr(&mut bh_st),
            arg_ptr(&mut bq_st),
            arg_ptr(&mut bk_st),
            arg_ptr(&mut bmb_st),
            arg_ptr(&mut bmh_st),
            arg_ptr(&mut nqb_u32),
            arg_ptr(&mut nkb_u32),
            arg_ptr(&mut bsq_u32),
            arg_ptr(&mut bsk_u32),
            arg_ptr(&mut doc_b_st),
            arg_ptr(&mut doc_len_u32),
            arg_ptr(&mut doc_i64_i32),
            arg_ptr(&mut sl_b_st),
            arg_ptr(&mut sl_h_st),
        ];

        // SAFETY: All device pointers belong to `self.pool` with validated capacities and `args`
        // matches `fire_rocm_flex_attention_bwd_f32` in `HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_flex_attention_bwd_f32",
                HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC,
                &[],
                [sq_u32, hq_u32, b_u32],
                [BLOCK_ATTN, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, o_numel)?;
            let qv = read_f32_slice(q_buf.as_buf(), q_off_sz, q_numel)?;
            let kv = read_f32_slice(k_buf.as_buf(), k_off_sz, k_numel)?;
            let vv = read_f32_slice(v_buf.as_buf(), v_off_sz, v_numel)?;
            let ov = read_f32_slice(o_buf.as_buf(), o_off_sz, o_numel)?;
            let lsev = read_f32_slice(lse_buf.as_buf(), lse_off_sz, batch * num_heads * seq_q)?;
            let bias_v = match &bias_ref {
                Some(bref) => Some(read_f32_slice(bref.as_buf(), bias_off_sz, bias_numel)?),
                None => None,
            };
            let bm_v = match (&bm_ref, block_mask) {
                (Some(bref), Some(bmv)) => {
                    let raw = bref.as_buf().read_to_host_bytes()?;
                    let cnt = bmv.shape.checked_numel()?;
                    Some(raw[bm_off_sz..bm_off_sz + cnt].to_vec())
                }
                _ => None,
            };
            let doc_v = match &doc_ref {
                Some(dref) => Some(read_idx_as_i64(
                    dref.as_buf(),
                    doc_off_sz,
                    doc_numel,
                    doc_is_i64,
                )?),
                None => None,
            };
            let slopes_v = match &slopes_ref {
                Some(sref) => Some(read_f32_slice(sref.as_buf(), slopes_off_sz, slopes_numel)?),
                None => None,
            };

            let mut dq_h = vec![0.0f32; q_numel];
            let mut dk_h = vec![0.0f32; k_numel];
            let mut dv_h = vec![0.0f32; v_numel];
            let mut dbias_h = dbias_buf.as_ref().map(|_| vec![0.0f32; bias_numel]);
            let group = (num_heads / num_kv_heads).max(1);
            let has_softcap = matches!(
                params.score_mod,
                RocmFlexScoreMod::Softcap | RocmFlexScoreMod::CausalSoftcap
            ) && params.softcap > 0.0;

            for b in 0..batch {
                for h in 0..num_heads {
                    let kv_h = h / group;
                    let k_head_base = (b * num_kv_heads + kv_h) * seq_k * head_dim;
                    let v_head_base = (b * num_kv_heads + kv_h) * seq_k * head_dim_v;
                    for qi in 0..seq_q {
                        let row_id = (b * num_heads + h) * seq_q + qi;
                        let lse_val = lsev[row_id];
                        if lse_val == f32::NEG_INFINITY
                            || (lse_val.is_infinite() && lse_val.is_sign_negative())
                        {
                            continue;
                        }
                        let q_base = row_id * head_dim;
                        let o_base = row_id * head_dim_v;
                        let mut delta = 0.0f32;
                        for d in 0..head_dim_v {
                            delta += gov[o_base + d] * ov[o_base + d];
                        }
                        for ki in 0..seq_k {
                            if !flex_is_unmasked_host(
                                b,
                                h,
                                qi,
                                ki,
                                params,
                                bm_v.as_deref(),
                                bm_strides,
                                num_q_blocks,
                                num_k_blocks,
                                bsq,
                                bsk,
                                doc_v.as_deref(),
                                doc_b_stride,
                                doc_seq_len,
                            ) {
                                continue;
                            }
                            let k_row = k_head_base + ki * head_dim;
                            let v_row = v_head_base + ki * head_dim_v;
                            let mut qk_dot = 0.0f32;
                            for d in 0..head_dim {
                                qk_dot += qv[q_base + d] * kv[k_row + d];
                            }
                            let mut dp = 0.0f32;
                            for d in 0..head_dim_v {
                                dp += gov[o_base + d] * vv[v_row + d];
                            }
                            let bi = b * bias_strides[0]
                                + h * bias_strides[1]
                                + qi * bias_strides[2]
                                + ki * bias_strides[3];
                            let b_val = bias_v.as_ref().map_or(0.0f32, |bv| bv[bi]);
                            let (pre_sc, mod_sc) = flex_score_mod_host(
                                qk_dot * scale,
                                b_val,
                                b,
                                h,
                                num_heads,
                                qi,
                                ki,
                                params,
                                slopes_v.as_deref(),
                                slopes_strides,
                            );
                            let p = (mod_sc - lse_val).exp();
                            let ds_mod = p * (dp - delta);
                            let ds_pre = if has_softcap {
                                let t = (pre_sc / params.softcap).tanh();
                                ds_mod * (1.0f32 - t * t)
                            } else {
                                ds_mod
                            };
                            if let Some(ref mut db) = dbias_h {
                                db[bi] += ds_mod;
                            }
                            let ds_s = ds_pre * scale;
                            for d in 0..head_dim {
                                dq_h[q_base + d] += ds_s * kv[k_row + d];
                                dk_h[k_row + d] += ds_s * qv[q_base + d];
                            }
                            for d in 0..head_dim_v {
                                dv_h[v_row + d] += p * gov[o_base + d];
                            }
                        }
                    }
                }
            }

            dq_buf.write_from_host_bytes(&f32_to_le_bytes(&dq_h))?;
            dk_buf.write_from_host_bytes(&f32_to_le_bytes(&dk_h))?;
            dv_buf.write_from_host_bytes(&f32_to_le_bytes(&dv_h))?;
            if let (Some(ref db_b), Some(ref db_h)) = (&dbias_buf, &dbias_h) {
                db_b.write_from_host_bytes(&f32_to_le_bytes(db_h))?;
            }
        }

        Ok((dq_buf, dk_buf, dv_buf, dbias_buf))
    }
}
