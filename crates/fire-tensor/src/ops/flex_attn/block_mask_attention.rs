//! FlexAttention block-sparse masks, score modification specifications, and reverse-mode autograd.

use std::sync::Arc;

use fire_backend::dispatch_flex_sparse;
pub use fire_backend::dispatch_flex_sparse::FlexScoreModKind;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::threshold_rrelu_samplers::f64_vec_to_tensor;
use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_low_precision;
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

/// Block-sparse attention mask for [`flex_attention`], matching PyTorch `BlockMask`.
///
/// Stores both the coarse `[B, H, Q_blocks, KV_blocks]` block sparsity tensor and (when any block
/// is partial or `block_size` is non-dividing) the exact element-level `[B, H, Q_len, KV_len]`
/// boolean mask so partial blocks preserve 100% exact per-element `mask_mod` semantics across CPU,
/// OpenCL iGPU, CUDA, and ROCm.
#[derive(Debug, Clone)]
pub struct FlexBlockMask {
    block_mask: Tensor,
    dense_mask: Option<Tensor>,
    batch_size: usize,
    num_heads: usize,
    q_len: usize,
    kv_len: usize,
    block_size: (usize, usize),
}

impl FlexBlockMask {
    /// Constructs a [`FlexBlockMask`] directly from a pre-built `Bool` block mask tensor of shape
    /// `[B_or_1, H_or_1, Q_blocks, KV_blocks]` (where each active block is fully unmasked).
    pub fn from_block_mask(
        block_mask: Tensor,
        q_len: usize,
        kv_len: usize,
        block_size: (usize, usize),
    ) -> FireResult<Self> {
        if block_mask.dtype() != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "FlexBlockMask requires Bool block_mask, got {}",
                block_mask.dtype()
            )));
        }
        if block_size.0 == 0 || block_size.1 == 0 {
            return Err(FireError::InvalidArgument(format!(
                "FlexBlockMask requires positive block_size, got {block_size:?}"
            )));
        }
        let dims = block_mask.dims();
        if dims.len() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "FlexBlockMask expects 4D [B, H, Q_blocks, KV_blocks], got {}",
                block_mask.shape()
            )));
        }
        let exp_qb = q_len.div_ceil(block_size.0);
        let exp_kvb = kv_len.div_ceil(block_size.1);
        if dims[2] != exp_qb || dims[3] != exp_kvb {
            return Err(FireError::ShapeMismatch(format!(
                "FlexBlockMask block dims ({}, {}) do not match ceil(({q_len}, {kv_len}) / {block_size:?}) = ({exp_qb}, {exp_kvb})",
                dims[2], dims[3]
            )));
        }
        let (batch_size, num_heads) = (dims[0], dims[1]);
        Ok(Self {
            batch_size,
            num_heads,
            q_len,
            kv_len,
            block_size,
            block_mask,
            dense_mask: None,
        })
    }

    /// Coarse `[B, H, Q_blocks, KV_blocks]` boolean block mask (`true` iff block has any active entry).
    #[inline]
    pub fn block_mask(&self) -> &Tensor {
        &self.block_mask
    }

    /// Logical `[B, H, Q_len, KV_len]` shape of the attention mask.
    #[inline]
    pub fn shape(&self) -> [usize; 4] {
        [self.batch_size, self.num_heads, self.q_len, self.kv_len]
    }

    /// Block dimensions `(Q_BLOCK_SIZE, KV_BLOCK_SIZE)`.
    #[inline]
    pub fn block_size(&self) -> (usize, usize) {
        self.block_size
    }

    /// Fraction of blocks masked out (`0.0` = fully dense, `1.0` = all blocks masked).
    pub fn sparsity(&self) -> FireResult<f64> {
        let total = self.block_mask.numel();
        if total == 0 {
            return Ok(0.0);
        }
        if self.block_mask.device() == Device::Meta {
            return Ok(0.0);
        }
        let vals = self.block_mask.to_bool_vec()?;
        let active = vals.iter().filter(|&&b| b).count();
        Ok(1.0 - (active as f64) / (total as f64))
    }

    /// Materializes the exact element-level `Bool [B, H, Q_len, KV_len]` mask on the same device.
    pub fn to_dense(&self) -> FireResult<Tensor> {
        if let Some(dm) = &self.dense_mask {
            return Ok(dm.clone());
        }
        let dims = [self.batch_size, self.num_heads, self.q_len, self.kv_len];
        let dense_numel = Shape::try_new(&dims)?.checked_numel()?;
        let dev = self.block_mask.device();
        if dev == Device::Meta {
            return Tensor::zeros(&dims, DType::Bool, Device::Meta);
        }
        if self.block_size == (1, 1) {
            return Ok(self.block_mask.clone());
        }
        let bm_dims = self.block_mask.dims();
        let (qb_n, kvb_n) = (bm_dims[2], bm_dims[3]);
        let (bq, bkv) = self.block_size;
        let bm_vals = self.block_mask.to_bool_vec()?;
        let mut dense = vec![false; dense_numel];
        for bi in 0..self.batch_size {
            for hi in 0..self.num_heads {
                let bm_bh = (bi * self.num_heads + hi) * qb_n * kvb_n;
                let d_bh = (bi * self.num_heads + hi) * self.q_len * self.kv_len;
                for qi in 0..self.q_len {
                    let qb = qi / bq;
                    for kj in 0..self.kv_len {
                        let kvb = kj / bkv;
                        dense[d_bh + qi * self.kv_len + kj] = bm_vals[bm_bh + qb * kvb_n + kvb];
                    }
                }
            }
        }
        Tensor::from_bool(&dense, &dims, dev)
    }
}

/// Evaluates `mask_mod(b, h, q_idx, kv_idx)` into a dense `Bool [B, H, Q_len, KV_len]` tensor,
/// matching `torch.nn.attention.flex_attention.create_mask`.
pub fn create_mask<F>(
    mask_mod: F,
    b: usize,
    h: usize,
    q_len: usize,
    kv_len: usize,
    device: Device,
) -> FireResult<Tensor>
where
    F: Fn(usize, usize, usize, usize) -> bool,
{
    let shape = Shape::try_new(&[b, h, q_len, kv_len])?;
    if device == Device::Meta {
        return Tensor::zeros(shape.dims(), DType::Bool, Device::Meta);
    }
    let mut vals = Vec::with_capacity(shape.numel());
    for bi in 0..b {
        for hi in 0..h {
            for qi in 0..q_len {
                for kj in 0..kv_len {
                    vals.push(mask_mod(bi, hi, qi, kj));
                }
            }
        }
    }
    Tensor::from_bool(&vals, shape.dims(), device)
}

/// Evaluates `mask_mod(b, h, q_idx, kv_idx)` into a block-sparse [`FlexBlockMask`] with tile size
/// `block_size = (bq, bkv)`, matching `torch.nn.attention.flex_attention.create_block_mask`.
pub fn create_block_mask<F>(
    mask_mod: F,
    b: usize,
    h: usize,
    q_len: usize,
    kv_len: usize,
    block_size: (usize, usize),
    device: Device,
) -> FireResult<FlexBlockMask>
where
    F: Fn(usize, usize, usize, usize) -> bool,
{
    let (bq, bkv) = block_size;
    if bq == 0 || bkv == 0 {
        return Err(FireError::InvalidArgument(format!(
            "create_block_mask: block_size must be positive, got {block_size:?}"
        )));
    }
    let q_blocks = q_len.div_ceil(bq);
    let kv_blocks = kv_len.div_ceil(bkv);
    let bm_shape = Shape::try_new(&[b, h, q_blocks, kv_blocks])?;
    let dense_shape = Shape::try_new(&[b, h, q_len, kv_len])?;

    if device == Device::Meta {
        let block_mask = Tensor::zeros(bm_shape.dims(), DType::Bool, Device::Meta)?;
        let dense_mask = Some(Tensor::zeros(
            dense_shape.dims(),
            DType::Bool,
            Device::Meta,
        )?);
        return Ok(FlexBlockMask {
            block_mask,
            dense_mask,
            batch_size: b,
            num_heads: h,
            q_len,
            kv_len,
            block_size,
        });
    }

    let mut bm_vals = vec![false; bm_shape.numel()];
    let mut dense_vals = vec![false; dense_shape.numel()];
    let mut has_partial = false;

    for bi in 0..b {
        for hi in 0..h {
            let bm_bh = (bi * h + hi) * q_blocks * kv_blocks;
            let d_bh = (bi * h + hi) * q_len * kv_len;
            for qb in 0..q_blocks {
                let q0 = qb * bq;
                let q1 = (q0 + bq).min(q_len);
                for kvb in 0..kv_blocks {
                    let k0 = kvb * bkv;
                    let k1 = (k0 + bkv).min(kv_len);
                    let mut any_true = false;
                    let mut all_true = true;
                    for qi in q0..q1 {
                        for kj in k0..k1 {
                            let active = mask_mod(bi, hi, qi, kj);
                            dense_vals[d_bh + qi * kv_len + kj] = active;
                            any_true |= active;
                            all_true &= active;
                        }
                    }
                    bm_vals[bm_bh + qb * kv_blocks + kvb] = any_true;
                    if any_true && !all_true {
                        has_partial = true;
                    }
                }
            }
        }
    }

    let block_mask = Tensor::from_bool(&bm_vals, bm_shape.dims(), device)?;
    let dense_mask = if has_partial || bq > 1 || bkv > 1 {
        Some(Tensor::from_bool(&dense_vals, dense_shape.dims(), device)?)
    } else {
        None
    };

    Ok(FlexBlockMask {
        block_mask,
        dense_mask,
        batch_size: b,
        num_heads: h,
        q_len,
        kv_len,
        block_size,
    })
}

/// Score modification specification for [`flex_attention`].
#[derive(Debug, Clone)]
pub enum FlexScoreMod {
    /// Identity score modification (`s`).
    Noop,
    /// Lower-triangular causal mask (`kv_idx <= q_idx`).
    Causal,
    /// Causal sliding-window mask (`kv_idx <= q_idx && q_idx - kv_idx < window`).
    SlidingWindow { window: usize },
    /// ALiBi linear bias `s + slope[h] * (kv_idx - q_idx)` (defaults to Press et al. geometric slopes if `None`).
    Alibi { slopes: Option<Tensor> },
    /// Tanh logit soft-capping `cap * tanh(s / cap)` with exact `sech^2` backward.
    Softcap { cap: f32 },
    /// Combined tanh soft-capping + causal masking.
    SoftcapCausal { cap: f32 },
    /// Document-packed block-diagonal mask (`doc_ids[b, q_idx] == doc_ids[b, kv_idx]`).
    DocumentMask { doc_ids: Tensor },
    /// Differentiable broadcast additive bias tensor (`s + bias`).
    BiasTensor { bias: Tensor },
}

fn default_alibi_slopes_tensor(hq: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
    let slope_dtype = if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    if device == Device::Meta {
        return Tensor::zeros(&[hq], slope_dtype, Device::Meta);
    }
    let vals: Vec<f64> = (0..hq)
        .map(|h| 2.0_f64.powf(-8.0 * ((h + 1) as f64) / (hq.max(1) as f64)))
        .collect();
    f64_vec_to_tensor(&vals, &[hq], slope_dtype, device)
}

type FlexSavedState = (
    (
        Tensor,
        Tensor,
        Tensor,
        Option<Tensor>,
        SavedTensor,
        SavedTensor,
        SavedTensor,
    ),
    (
        SavedTensor,
        SavedTensor,
        Option<SavedTensor>,
        Option<SavedTensor>,
        Option<SavedTensor>,
        Option<SavedTensor>,
    ),
);

struct FlexAttentionBackward {
    state: SavedSlot<FlexSavedState>,
    score_mod: FlexScoreModKind,
    scale: f32,
    softcap: f32,
    window: i32,
}

impl GradNode for FlexAttentionBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|((q, k, v, bias, _, _, _), _)| {
                let mut ins = vec![q.clone(), k.clone(), v.clone()];
                if let Some(b) = bias {
                    ins.push(b.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (
            (q_orig, k_orig, v_orig, bias_orig, saved_q, saved_k, saved_v),
            (saved_out, saved_lse, saved_bias, saved_mask, saved_doc_ids, saved_slopes),
        ) = self.state.get()?;
        let q = saved_q.check_and_get()?;
        let k = saved_k.check_and_get()?;
        let v = saved_v.check_and_get()?;
        let out = saved_out.check_and_get()?;
        let lse = saved_lse.check_and_get()?;
        let bias_t = match &saved_bias {
            Some(sb) => Some(sb.check_and_get()?),
            None => None,
        };
        let mask = match &saved_mask {
            Some(sm) => Some(sm.check_and_get()?),
            None => None,
        };
        let doc_ids = match &saved_doc_ids {
            Some(sd) => Some(sd.check_and_get()?),
            None => None,
        };
        let slopes = match &saved_slopes {
            Some(ss) => Some(ss.check_and_get()?),
            None => None,
        };

        let mut tensors: Vec<&Tensor> = vec![grad_output, q, k, v, out, lse];
        let bias_idx = bias_t.map(|t| {
            let i = tensors.len();
            tensors.push(t);
            i
        });
        let mask_idx = mask.map(|t| {
            let i = tensors.len();
            tensors.push(t);
            i
        });
        let doc_idx = doc_ids.map(|t| {
            let i = tensors.len();
            tensors.push(t);
            i
        });
        let slopes_idx = slopes.map(|t| {
            let i = tensors.len();
            tensors.push(t);
            i
        });

        let need_dbias = bias_orig.as_ref().is_some_and(Tensor::requires_grad);
        let (dq_buf, dk_buf, dv_buf, db_buf) = Tensor::with_views(&tensors, |views| {
            dispatch_flex_sparse::run_flex_attention_bwd_with_options(
                views[0],
                views[1],
                views[2],
                views[3],
                views[4],
                views[5],
                bias_idx.map(|i| views[i]),
                mask_idx.map(|i| views[i]),
                doc_idx.map(|i| views[i]),
                slopes_idx.map(|i| views[i]),
                self.score_mod,
                self.scale,
                self.softcap,
                self.window,
                need_dbias,
            )
        })?;

        let dq = q_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dq_buf, q.shape().clone(), q.dtype()));
        let dk = k_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dk_buf, k.shape().clone(), k.dtype()));
        let dv = v_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dv_buf, v.shape().clone(), v.dtype()));

        let mut grads = vec![dq, dk, dv];
        if let Some(b_orig) = bias_orig {
            let db = if b_orig.requires_grad() {
                let buf = db_buf.ok_or_else(|| {
                    FireError::BackendError(
                        "flex_attention_bwd omitted required bias gradient".into(),
                    )
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    b_orig.shape().clone(),
                    b_orig.dtype(),
                ))
            } else {
                None
            };
            grads.push(db);
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Differentiable `FlexAttention` returning `(output [B, Hq, Tq, Dv], lse [B, Hq, Tq])`,
/// matching `torch.nn.attention.flex_attention.flex_attention(..., return_lse=True)`.
#[allow(clippy::too_many_arguments)]
pub fn flex_attention_with_lse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    score_mod: Option<&FlexScoreMod>,
    block_mask: Option<&FlexBlockMask>,
    scale: Option<f32>,
    enable_gqa: bool,
) -> FireResult<(Tensor, Tensor)> {
    validate_same_device("flex_attention", q, k)?;
    validate_same_device("flex_attention", q, v)?;
    let q = autocast_low_precision(q)?;
    let k = autocast_low_precision(k)?;
    let v = autocast_low_precision(v)?;
    validate_same_dtype("flex_attention", &q, &k)?;
    validate_same_dtype("flex_attention", &q, &v)?;
    validate_float_dtype("flex_attention", &q)?;

    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention expects 4D [B, H, T, D] tensors, got {}, {}, {}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
    let (batch, hq, tq, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (kb, hkv, tk, kd_dim) = (kd[0], kd[1], kd[2], kd[3]);
    let (vb, vhkv, vtk, dv) = (vd[0], vd[1], vd[2], vd[3]);
    if batch != kb || batch != vb || hkv != vhkv || tk != vtk || d != kd_dim {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention incompatible q/k/v shapes: {}, {}, {}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    if enable_gqa {
        if hkv == 0 || !hq.is_multiple_of(hkv) {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention GQA requires Hkv > 0 and Hq ({hq}) divisible by Hkv ({hkv})"
            )));
        }
    } else if hq != hkv {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention head mismatch without enable_gqa: Hq={hq} vs Hkv={hkv}"
        )));
    }
    if d == 0 {
        return Err(FireError::InvalidArgument(
            "flex_attention head dimension D cannot be 0".into(),
        ));
    }

    let scale_val = scale.unwrap_or_else(|| 1.0f32 / (d as f32).sqrt());
    let mut kind = FlexScoreModKind::Noop;
    let mut softcap_val = 0.0f32;
    let mut window_val = 0i32;
    let mut bias_owned: Option<Tensor> = None;
    let mut doc_ids_owned: Option<Tensor> = None;
    let mut slopes_owned: Option<Tensor> = None;

    if let Some(sm) = score_mod {
        match sm {
            FlexScoreMod::Noop => {
                kind = FlexScoreModKind::Noop;
            }
            FlexScoreMod::Causal => {
                kind = FlexScoreModKind::Causal;
            }
            FlexScoreMod::SlidingWindow { window } => {
                if *window == 0 || *window > i32::MAX as usize {
                    return Err(FireError::InvalidArgument(format!(
                        "flex_attention: SlidingWindow requires 1 <= window <= i32::MAX, got {window}"
                    )));
                }
                kind = FlexScoreModKind::SlidingWindow;
                window_val = *window as i32;
            }
            FlexScoreMod::Alibi { slopes } => {
                kind = FlexScoreModKind::Alibi;
                slopes_owned = match slopes {
                    Some(s) => {
                        validate_same_device("flex_attention", &q, s)?;
                        Some(s.clone())
                    }
                    None => Some(no_grad(|| {
                        default_alibi_slopes_tensor(hq, q.dtype(), q.device())
                    })?),
                };
            }
            FlexScoreMod::Softcap { cap } => {
                kind = FlexScoreModKind::Softcap;
                softcap_val = *cap;
            }
            FlexScoreMod::SoftcapCausal { cap } => {
                kind = FlexScoreModKind::SoftcapCausal;
                softcap_val = *cap;
            }
            FlexScoreMod::DocumentMask { doc_ids } => {
                validate_same_device("flex_attention", &q, doc_ids)?;
                kind = FlexScoreModKind::DocumentMask;
                doc_ids_owned = Some(doc_ids.clone());
            }
            FlexScoreMod::BiasTensor { bias } => {
                validate_same_device("flex_attention", &q, bias)?;
                let b_cast = autocast_low_precision(bias)?;
                validate_same_dtype("flex_attention", &q, &b_cast)?;
                kind = FlexScoreModKind::BiasTensor;
                bias_owned = Some(b_cast);
            }
        }
    }

    // Materialize exact dense mask for portable CPU/iGPU/CUDA/ROCm kernel parity (including partial blocks).
    let mask_owned = match block_mask {
        Some(bm) => {
            let [bm_b, bm_h, bm_q, bm_kv] = bm.shape();
            if !((bm_b == 1 || bm_b == batch)
                && (bm_h == 1 || bm_h == hq)
                && bm_q == tq
                && bm_kv == tk)
            {
                return Err(FireError::ShapeMismatch(format!(
                    "flex_attention: block_mask shape [{bm_b}, {bm_h}, {bm_q}, {bm_kv}] incompatible with Q/K shape [B={batch}, Hq={hq}, Tq={tq}, Tk={tk}]"
                )));
            }
            let m = no_grad(|| bm.to_dense())?;
            validate_same_device("flex_attention", &q, &m)?;
            Some(m)
        }
        None => None,
    };

    let mut tensors: Vec<&Tensor> = vec![&q, &k, &v];
    let bias_idx = bias_owned.as_ref().map(|t| {
        let i = tensors.len();
        tensors.push(t);
        i
    });
    let mask_idx = mask_owned.as_ref().map(|t| {
        let i = tensors.len();
        tensors.push(t);
        i
    });
    let doc_idx = doc_ids_owned.as_ref().map(|t| {
        let i = tensors.len();
        tensors.push(t);
        i
    });
    let slopes_idx = slopes_owned.as_ref().map(|t| {
        let i = tensors.len();
        tensors.push(t);
        i
    });

    let (out_buf, lse_buf) = Tensor::with_views(&tensors, |views| {
        dispatch_flex_sparse::run_flex_attention_fwd(
            views[0],
            views[1],
            views[2],
            bias_idx.map(|i| views[i]),
            mask_idx.map(|i| views[i]),
            doc_idx.map(|i| views[i]),
            slopes_idx.map(|i| views[i]),
            kind,
            scale_val,
            softcap_val,
            window_val,
        )
    })?;

    let out_shape = Shape::new(&[batch, hq, tq, dv]);
    let lse_shape = Shape::new(&[batch, hq, tq]);
    let lse_dtype = if q.dtype() == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, q.dtype());
    let lse = Tensor::from_storage_buffer(lse_buf, lse_shape, lse_dtype);

    let need_grad = is_grad_enabled()
        && (q.requires_grad()
            || k.requires_grad()
            || v.requires_grad()
            || bias_owned.as_ref().is_some_and(Tensor::requires_grad));
    if !need_grad {
        return Ok((raw_out, lse));
    }

    let saved_q = SavedTensor::save(&q)?;
    let saved_k = SavedTensor::save(&k)?;
    let saved_v = SavedTensor::save(&v)?;
    let saved_out = SavedTensor::save(&raw_out)?;
    let saved_lse = SavedTensor::save(&lse)?;
    let saved_bias = bias_owned.as_ref().map(SavedTensor::save).transpose()?;
    let saved_mask = mask_owned.as_ref().map(SavedTensor::save).transpose()?;
    let saved_doc_ids = doc_ids_owned.as_ref().map(SavedTensor::save).transpose()?;
    let saved_slopes = slopes_owned.as_ref().map(SavedTensor::save).transpose()?;

    let node = FlexAttentionBackward {
        state: SavedSlot::new((
            (q, k, v, bias_owned, saved_q, saved_k, saved_v),
            (
                saved_out,
                saved_lse,
                saved_bias,
                saved_mask,
                saved_doc_ids,
                saved_slopes,
            ),
        )),
        score_mod: kind,
        scale: scale_val,
        softcap: softcap_val,
        window: window_val,
    };
    Ok((raw_out.attach_grad_fn(Arc::new(node)), lse))
}

/// Differentiable `FlexAttention` matching `torch.nn.attention.flex_attention.flex_attention`.
#[allow(clippy::too_many_arguments)]
pub fn flex_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    score_mod: Option<&FlexScoreMod>,
    block_mask: Option<&FlexBlockMask>,
    scale: Option<f32>,
    enable_gqa: bool,
) -> FireResult<Tensor> {
    let (out, _lse) = flex_attention_with_lse(q, k, v, score_mod, block_mask, scale, enable_gqa)?;
    Ok(out)
}
